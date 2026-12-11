const MAX_LOCAL_TURNS = 35;
const API_BASE = (window.RAG_API_BASE || "").replace(/\/+$/, "");

const state = {
  isLocal: false,
  topKText: 3,
  imageCandidates: 5,
  site: localStorage.getItem("rag_active_site_v4") || "",
  kbs: [],          // list of local KB summaries + in-memory cache
  kbMap: new Map(), // site -> full { site, chunks, images }
  threads: [],
  activeThreadId: "",
  turns: [],
  sessionTokens: 0,
  ingestMode: "existing",
  busy: false,
};

const el = (id) => document.getElementById(id);

function isClientLocalhost() {
  return ["localhost", "127.0.0.1", "::1", "[::1]"].includes(window.location.hostname);
}

function makeThreadId() {
  if (window.crypto && typeof window.crypto.randomUUID === "function") {
    return "chat_" + window.crypto.randomUUID().slice(0, 12);
  }
  return "chat_" + Math.random().toString(36).slice(2, 12);
}

function getCurrentThread() {
  if (!state.site) return null;
  return state.threads.find((t) => t.id === state.activeThreadId) || state.threads[0] || null;
}

async function ensureCurrentThread() {
  if (!state.site) return null;
  let current = getCurrentThread();
  if (!current) {
    current = {
      id: makeThreadId(),
      title: "New Chat",
      updatedAt: Date.now(),
      turns: [],
    };
    state.threads.unshift(current);
  }
  state.activeThreadId = current.id;
  await LocalStore.saveHistory(state.site, state.activeThreadId, state.threads);
  return current;
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str ?? "";
  return div.innerHTML;
}

function formatInline(escaped) {
  return escaped
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

function renderMarkdown(text) {
  const lines = escapeHtml(text || "").split(/\r?\n/);
  const out = [];
  let listType = null;

  const closeList = () => {
    if (listType) {
      out.push(`</${listType}>`);
      listType = null;
    }
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      closeList();
      continue;
    }
    const ulMatch = line.match(/^[-*•]\s+(.+)$/);
    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    if (ulMatch) {
      if (listType !== "ul") {
        closeList();
        listType = "ul";
        out.push("<ul>");
      }
      out.push(`<li>${formatInline(ulMatch[1])}</li>`);
    } else if (olMatch) {
      if (listType !== "ol") {
        closeList();
        listType = "ol";
        out.push("<ol>");
      }
      out.push(`<li>${formatInline(olMatch[1])}</li>`);
    } else {
      closeList();
      out.push(`<p>${formatInline(line)}</p>`);
    }
  }
  closeList();
  return out.join("");
}

function formatSourceLabel(src) {
  if (!src) return "";
  if (/^https?:\/\//i.test(src)) {
    return src.replace(/^https?:\/\/(www\.)?/, "");
  }
  if (src.startsWith("file://")) {
    return src.slice(7).replace("#page=", " (p. ").replace(/&img=\d+/, "") +
      (src.includes("#page=") ? ")" : "");
  }
  if (src.startsWith("note://")) {
    return `Note: ${src.slice(7)}`;
  }
  return src;
}

async function apiJson(url, options = {}) {
  const fullUrl = /^https?:\/\//i.test(url) ? url : `${API_BASE}${url}`;
  const headers = { ...(options.headers || {}) };
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const res = await fetch(fullUrl, { ...options, headers });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function applyLocalVisibility() {
  const show = state.isLocal;
  el("apiStatusBanner").classList.toggle("hidden", !show);
  el("tokenEfficiencyPanel").classList.toggle("hidden", !show);
}

async function refreshStorageBanner() {
  const status = await LocalStore.getStorageStatus();
  const hasFolderApi = LocalStore.supportsFolderPicker();
  const badge = el("storageBadge");
  const desc = el("storageDesc");
  const allowBtn = el("allowBrowserBtn");
  const folderBtn = el("chooseFolderBtn");
  const reconnectBtn = el("reconnectFolderBtn");

  folderBtn.classList.toggle("hidden", !hasFolderApi);
  reconnectBtn.classList.add("hidden");

  if (status.mode === "folder") {
    badge.textContent = "Folder Synced";
    desc.textContent = `Storing data, embeddings & history in your local folder: ${status.folderName}`;
    allowBtn.classList.add("hidden");
    folderBtn.textContent = "Change Folder";
  } else if (status.mode === "folder_reconnect") {
    badge.textContent = "Reconnect";
    desc.textContent = `Grant permission to sync with your local folder: ${status.folderName}`;
    allowBtn.classList.add("hidden");
    folderBtn.textContent = "Choose New Folder";
    reconnectBtn.classList.remove("hidden");
  } else if (status.mode === "browser") {
    badge.textContent = "Allowed";
    desc.textContent = "Data, embeddings & chat history are saved locally in this browser.";
    allowBtn.classList.add("hidden");
    folderBtn.textContent = "Also Sync to Folder";
  } else {
    badge.textContent = "Ask Permission";
    desc.textContent = "Allow Rag Chat to store your data, embeddings, images, and history privately on your local system.";
    allowBtn.classList.remove("hidden");
    folderBtn.textContent = "Choose Local Folder";
  }
}

function updateStatsUi() {
  const kb = state.kbMap.get(state.site);
  const chunksCount = kb ? (kb.chunks || []).length : 0;
  const imagesCount = kb ? (kb.images || []).length : 0;

  el("siteStats").innerHTML = `
    <span class="stat-chip">${chunksCount} chunks</span>
    <span class="stat-chip">${imagesCount} images</span>
  `;
  el("activeSiteTitle").textContent = state.site ? `Chatting about ${state.site}` : "Select, Index, or Load a Database";
  el("memoryBadge").textContent = state.turns.length
    ? `Full-chat memory active (${state.turns.length} turn${state.turns.length === 1 ? "" : "s"})`
    : "Full-chat follow-up memory ready";

  el("saveLocalFileBtn").disabled = !kb;
  el("deleteDbBtn").disabled = !kb;

  if (state.isLocal) {
    el("turnCount").textContent = String(state.turns.length);
    el("sessionTokens").textContent = state.sessionTokens.toLocaleString();
    if (state.turns.length) {
      const lastUsage = state.turns[state.turns.length - 1].output?.usage || {};
      el("lastTurnTokens").textContent = String(lastUsage.total_tokens || 0);
      el("lastContextChars").textContent = `${lastUsage.context_chars || 0} chars`;
    } else {
      el("lastTurnTokens").textContent = "0";
      el("lastContextChars").textContent = "0 chars";
    }
  }
}

function renderHistoryList() {
  const container = el("historyList");
  container.innerHTML = "";
  if (!state.site) {
    container.innerHTML = '<p class="helper-note">Select or load a database to view local chat history.</p>';
    return;
  }
  const nonEmpty = state.threads.filter((t) => t.turns && t.turns.length > 0);
  if (!nonEmpty.length) {
    container.innerHTML = '<p class="helper-note">No saved chats yet. Your chats stay private in your browser.</p>';
    return;
  }
  for (const thread of nonEmpty) {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "history-item" + (thread.id === state.activeThreadId ? " active" : "");
    item.innerHTML = `
      <span class="history-item-title">${escapeHtml(thread.title || "Chat")}</span>
      <span class="history-item-meta">${thread.turns.length} msg</span>
    `;
    item.addEventListener("click", async () => {
      state.activeThreadId = thread.id;
      await LocalStore.saveHistory(state.site, state.activeThreadId, state.threads);
      await loadActiveHistory();
    });
    container.appendChild(item);
  }
}

function renderMessages() {
  const container = el("chatMessages");
  const empty = el("emptyState");
  container.innerHTML = "";
  if (!state.turns.length) {
    container.appendChild(empty);
    empty.classList.remove("hidden");
    return;
  }

  for (const turn of state.turns) {
    const uRow = document.createElement("div");
    uRow.className = "msg-row";
    uRow.innerHTML = `<div class="msg-user">${escapeHtml(turn.question)}</div>`;
    container.appendChild(uRow);
    container.appendChild(buildAssistantCard(turn.output));
  }
  container.scrollTop = container.scrollHeight;
}

function buildAssistantCard(out) {
  const row = document.createElement("div");
  row.className = "msg-row";

  const card = document.createElement("article");
  card.className = "msg-assistant";

  const badgeClass = out.answer_found ? "badge-found" : "badge-missing";
  const badgeLabel = out.answer_found ? "Grounded Answer" : "Not Found in Knowledge Base";

  const pointsHtml = (out.key_points && out.key_points.length)
    ? `<ul class="msg-points">${out.key_points.map((p) => `<li>${escapeHtml(p)}</li>`).join("")}</ul>`
    : "";

  const kb = state.kbMap.get(state.site);
  const imgById = new Map((kb?.images || []).map((im) => [im.id, im]));

  const imagesHtml = (out.images && out.images.length)
    ? `<div class="images-grid">${out.images.map((im) => {
        const localImg = imgById.get(im.id);
        const imgSrc = im.src || localImg?.data_url || "";
        const isWeb = /^https?:\/\//i.test(im.page || "");
        const pageLink = isWeb
          ? `<a href="${escapeHtml(im.page)}" target="_blank" rel="noopener noreferrer">Source page &rarr;</a>`
          : `<span>${escapeHtml(formatSourceLabel(im.page || ""))}</span>`;
        return `
          <div class="image-card">
            <img src="${escapeHtml(imgSrc)}" alt="${escapeHtml(im.caption)}" loading="lazy"
                 data-full-src="${escapeHtml(imgSrc)}"
                 data-caption="${escapeHtml(im.caption)}"
                 data-page="${escapeHtml(im.page || "")}" />
            <div class="image-cap">
              <span>${escapeHtml((im.caption || "").slice(0, 120))}</span>
              ${pageLink}
            </div>
          </div>
        `;
      }).join("")}</div>`
    : "";

  const sourcesHtml = (out.sources && out.sources.length)
    ? `<div class="sources-row"><span>Sources:</span>${out.sources.map((u) => {
        const label = formatSourceLabel(u);
        if (/^https?:\/\//i.test(u)) {
          return `<a class="source-link" href="${escapeHtml(u)}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(u)}">${escapeHtml(label)}</a>`;
        }
        return `<span class="source-link source-file" title="${escapeHtml(u)}">${escapeHtml(label)}</span>`;
      }).join("")}</div>`
    : "";

  card.innerHTML = `
    <div class="msg-head">
      <h3 class="msg-title">${escapeHtml(out.title || "Response")}</h3>
      <span class="${badgeClass}">${badgeLabel}</span>
    </div>
    <div class="msg-answer">${renderMarkdown(out.answer || "")}</div>
    ${pointsHtml}
    ${imagesHtml}
    ${sourcesHtml}
  `;

  card.querySelectorAll(".image-card img").forEach((imgEl) => {
    imgEl.addEventListener("click", () => {
      openLightbox(imgEl.dataset.fullSrc, imgEl.dataset.caption, imgEl.dataset.page);
    });
  });

  row.appendChild(card);
  return row;
}

function openLightbox(src, caption, page) {
  el("lightboxImg").src = src;
  el("lightboxCaption").textContent = caption || "";
  const link = el("lightboxLink");
  if (/^https?:\/\//i.test(page || "")) {
    link.href = page;
    link.classList.remove("hidden");
  } else {
    link.href = "#";
    link.classList.add("hidden");
  }
  el("lightbox").classList.remove("hidden");
}

function closeLightbox() {
  el("lightbox").classList.add("hidden");
  el("lightboxImg").src = "";
}

async function loadActiveHistory() {
  if (!state.site) {
    state.threads = [];
    state.activeThreadId = "";
    state.turns = [];
    state.sessionTokens = 0;
    updateStatsUi();
    renderHistoryList();
    renderMessages();
    return;
  }
  const hist = await LocalStore.getHistory(state.site);
  state.threads = hist.threads || [];
  state.activeThreadId = hist.activeThreadId || (state.threads[0]?.id || "");
  const current = getCurrentThread();
  state.turns = current ? (current.turns || []) : [];
  state.sessionTokens = state.isLocal
    ? state.turns.reduce((acc, t) => acc + (t.output?.usage?.total_tokens || 0), 0)
    : 0;
  updateStatsUi();
  renderHistoryList();
  renderMessages();
}

function syncSiteSelectors(preferredSite = "") {
  const select = el("siteSelect");
  const targetSelect = el("ingestTargetSelect");
  select.innerHTML = "";
  targetSelect.innerHTML = "";

  const sites = state.kbs.map((k) => k.site);
  if (!sites.length) {
    select.innerHTML = '<option value="">No databases loaded yet</option>';
    targetSelect.innerHTML = '<option value="">No existing databases (use New Vector DB)</option>';
    state.site = "";
    return;
  }

  for (const s of sites) {
    const opt1 = document.createElement("option");
    opt1.value = s;
    opt1.textContent = s;
    select.appendChild(opt1);

    const opt2 = document.createElement("option");
    opt2.value = s;
    opt2.textContent = s;
    targetSelect.appendChild(opt2);
  }

  if (preferredSite && sites.includes(preferredSite)) {
    state.site = preferredSite;
  } else if (!sites.includes(state.site)) {
    state.site = sites[0];
  }
  select.value = state.site;
  targetSelect.value = state.site;
  localStorage.setItem("rag_active_site_v4", state.site);
}

async function refreshLocalKbs(preferredSite = "") {
  const all = await LocalStore.listKbs();
  state.kbs = all;
  state.kbMap = new Map(all.map((k) => [k.site, k]));
  syncSiteSelectors(preferredSite);
  setIngestMode(all.length ? state.ingestMode : "new");
  await refreshStorageBanner();
  await loadActiveHistory();
}

async function loadHealth() {
  const data = await apiJson("/api/health");
  state.isLocal = Boolean(data.is_local) && isClientLocalhost();
  state.topKText = data.top_k_text || 3;
  state.imageCandidates = data.image_candidates || 5;
  applyLocalVisibility();

  if (state.isLocal) {
    const banner = el("apiStatusBanner");
    if (data.api_key_set) {
      banner.textContent = "Groq API Ready";
      banner.className = "status-pill status-ok";
    } else {
      banner.textContent = "Missing GROQ_API_KEY in .env";
      banner.className = "status-pill status-err";
    }
  }

  el("maxPagesInput").value = data.default_max_pages || 80;
  await refreshLocalKbs();
}

function setIngestMode(mode) {
  state.ingestMode = mode;
  el("modeExistingBtn").classList.toggle("active", mode === "existing");
  el("modeNewBtn").classList.toggle("active", mode === "new");
  el("newDbField").classList.toggle("hidden", mode !== "new");
  el("existingDbHint").classList.toggle("hidden", mode !== "existing");
}

function showSavePrompt(site, detailText) {
  el("savePromptText").textContent = detailText || `"${site}" is ready! Ask questions below or save to a local file for future sessions.`;
  el("savePromptBanner").classList.remove("hidden");
}

async function ensureStoragePermissionOnSave() {
  const st = await LocalStore.getStorageStatus();
  if (st.mode === "unset") {
    await LocalStore.requestBrowserPermission();
    await refreshStorageBanner();
  }
}

async function sendQuestion(text) {
  const question = text.trim();
  if (!question || state.busy) return;
  if (/^https?:\/\/\S+$/i.test(question)) {
    el("urlInput").value = question;
    el("indexForm").dispatchEvent(new Event("submit"));
    return;
  }
  const kb = state.kbMap.get(state.site);
  if (!kb) {
    alert("Please index a website, upload documents, or load a saved database first.");
    return;
  }

  state.busy = true;
  el("sendBtn").disabled = true;
  const container = el("chatMessages");
  const empty = el("emptyState");
  if (empty) empty.classList.add("hidden");

  const uRow = document.createElement("div");
  uRow.className = "msg-row";
  uRow.innerHTML = `<div class="msg-user">${escapeHtml(question)}</div>`;
  container.appendChild(uRow);

  const thinkingRow = document.createElement("div");
  thinkingRow.className = "msg-row";
  thinkingRow.innerHTML = `
    <div class="msg-assistant thinking-card">
      <span class="spinner"></span>
      <span>Searching local embeddings and generating answer...</span>
    </div>
  `;
  container.appendChild(thinkingRow);
  container.scrollTop = container.scrollHeight;

  try {
    const compactHistory = state.turns.slice(-25).map((t) => ({
      question: t.question,
      output: {
        title: t.output?.title || "",
        answer: t.output?.answer || "",
        key_points: t.output?.key_points || [],
        images: (t.output?.images || []).map((im) => ({ caption: im.caption || "" })),
      },
      memory: t.memory || {},
    }));

    // Step 1: Plan & embed query on stateless server
    const planned = await apiJson("/api/chat/plan", {
      method: "POST",
      body: JSON.stringify({ question, history: compactHistory }),
    });

    const plan = planned.plan;
    const textK = plan.wants_images ? 2 : state.topKText;

    // Step 2: Retrieve locally from user's own stored vectors
    let chunks = LocalStore.searchText(kb, planned.query, planned.text_vec, textK);
    if (plan.is_follow_up && planned.related_chunk_ids?.length) {
      const known = new Set(chunks.map((c) => c.id));
      const chunkById = new Map((kb.chunks || []).map((c) => [c.id, c]));
      const prevChunks = planned.related_chunk_ids
        .filter((id) => !known.has(id) && chunkById.has(id))
        .map((id) => {
          const c = chunkById.get(id);
          return { id: c.id, text: c.text, url: c.url, title: c.title };
        });
      chunks = planned.related_strong
        ? [...chunks.slice(0, 2), ...prevChunks, ...chunks.slice(2)]
        : [...chunks, ...prevChunks];
    }

    let imageCandidates = [];
    if (plan.wants_images) {
      const shownIds = new Set(
        state.turns.flatMap((t) => t.memory?.image_ids || [])
      );
      const exclude = plan.wants_more_images ? shownIds : new Set();
      imageCandidates = LocalStore.searchImages(
        kb,
        plan.image_query || planned.query,
        planned.clip_vec,
        planned.caption_vec,
        state.imageCandidates,
        exclude
      ).map((im) => ({
        id: im.id,
        url: im.url,
        caption: im.caption,
        page: im.page,
        page_title: im.page_title,
      }));
    }

    // Step 3: Generate grounded answer using only top local chunks & image captions
    const res = await apiJson("/api/chat/answer", {
      method: "POST",
      body: JSON.stringify({
        question,
        plan,
        chunks,
        image_candidates: imageCandidates,
        history: compactHistory,
        router_usage: planned.router_usage || {},
      }),
    });

    thinkingRow.remove();

    const output = { ...res.output };
    if (!state.isLocal) {
      delete output.usage;
    }

    const thread = await ensureCurrentThread();
    if (thread.turns.length === 0) {
      thread.title = question.slice(0, 42);
    }
    thread.turns.push({
      question: res.question,
      output,
      memory: res.memory || {},
    });
    if (thread.turns.length > MAX_LOCAL_TURNS) {
      thread.turns = thread.turns.slice(-MAX_LOCAL_TURNS);
    }
    thread.updatedAt = Date.now();
    state.turns = thread.turns;
    await LocalStore.saveHistory(state.site, state.activeThreadId, state.threads);

    if (state.isLocal) {
      state.sessionTokens = state.turns.reduce((acc, t) => acc + (t.output?.usage?.total_tokens || 0), 0);
    }

    container.appendChild(buildAssistantCard(output));
    updateStatsUi();
    renderHistoryList();
    container.scrollTop = container.scrollHeight;
  } catch (err) {
    thinkingRow.innerHTML = `<div class="error-card">Error: ${escapeHtml(err.message)}</div>`;
  } finally {
    state.busy = false;
    el("sendBtn").disabled = false;
    el("questionInput").focus();
  }
}

async function pollJob(jobId, statusLabelEl, logsEl) {
  while (true) {
    await new Promise((r) => setTimeout(r, 600));
    const job = await apiJson(`/api/index/${jobId}`);
    logsEl.textContent = (job.logs || []).join("\n");
    logsEl.scrollTop = logsEl.scrollHeight;

    if (job.status === "done") {
      return job.result;
    }
    if (job.status === "error") {
      throw new Error(job.error || "Job failed");
    }
    statusLabelEl.textContent = `Processing (${(job.logs || []).length} steps)...`;
  }
}

async function startIndexing(e) {
  e.preventDefault();
  const url = el("urlInput").value.trim();
  const maxPages = parseInt(el("maxPagesInput").value, 10) || 80;
  const useBrowser = el("useBrowserInput").checked;
  if (!url) return;

  el("indexBtn").disabled = true;
  el("indexProgressWrap").classList.remove("hidden");
  el("indexStatusLabel").textContent = "Starting crawl...";
  el("indexLogs").textContent = "";

  try {
    const { job_id } = await apiJson("/api/index", {
      method: "POST",
      body: JSON.stringify({ url, max_pages: maxPages, use_browser: useBrowser }),
    });
    const bundle = await pollJob(job_id, el("indexStatusLabel"), el("indexLogs"));
    await ensureStoragePermissionOnSave();
    const saved = await LocalStore.mergeWebsiteBundle(bundle);
    el("indexStatusLabel").textContent = `Ready: ${bundle.pages} pages, ${saved.chunks.length} chunks, ${saved.images.length} images (saved locally)`;
    setIngestMode("existing");
    await refreshLocalKbs(saved.site);
    showSavePrompt(saved.site, `"${saved.site}" indexed and stored locally! Ask questions below or save a .ragchat.json backup file.`);
  } catch (err) {
    el("indexStatusLabel").textContent = `Failed: ${err.message}`;
  } finally {
    el("indexBtn").disabled = false;
  }
}

async function startIngest(e) {
  e.preventDefault();
  const filesInput = el("docFilesInput");
  const extraText = el("extraTextInput").value.trim();
  const extraTitle = el("extraTitleInput").value.trim();
  const extraUrl = el("extraUrlInput").value.trim();
  const newDbName = state.ingestMode === "new" ? el("newDbNameInput").value.trim() : "";
  const targetKb = state.ingestMode === "existing" ? (el("ingestTargetSelect").value || state.site) : "";

  if (state.ingestMode === "existing" && !targetKb) {
    alert("No existing database selected. Switch to 'New Vector DB' to create one.");
    return;
  }
  if (!filesInput.files.length && !extraText && !extraUrl) {
    alert("Select PDF/Word/text files, paste extra text, or enter an extra URL.");
    return;
  }
  if (state.ingestMode === "new" && !newDbName && !filesInput.files.length) {
    alert("Enter a name for the New Vector DB (or upload a file to auto-name it).");
    return;
  }

  const formData = new FormData();
  formData.append("target_kb", targetKb);
  formData.append("new_db_name", newDbName);
  formData.append("extra_text", extraText);
  formData.append("extra_title", extraTitle);
  formData.append("extra_url", extraUrl);
  formData.append("use_browser", el("useBrowserInput").checked ? "true" : "false");
  for (const file of filesInput.files) {
    formData.append("files", file);
  }

  el("ingestBtn").disabled = true;
  el("ingestProgressWrap").classList.remove("hidden");
  el("ingestStatusLabel").textContent = "Uploading and creating embeddings...";
  el("ingestLogs").textContent = "";

  try {
    const { job_id } = await apiJson("/api/ingest", {
      method: "POST",
      body: formData,
    });
    const bundle = await pollJob(job_id, el("ingestStatusLabel"), el("ingestLogs"));
    await ensureStoragePermissionOnSave();
    const saved = await LocalStore.mergeExtraBundle(bundle);
    el("ingestStatusLabel").textContent = `Added ${bundle.chunks.length} chunks, ${bundle.images.length} images to ${saved.site}`;
    filesInput.value = "";
    el("extraTextInput").value = "";
    el("extraTitleInput").value = "";
    el("extraUrlInput").value = "";
    el("newDbNameInput").value = "";
    setIngestMode("existing");
    await refreshLocalKbs(saved.site);
    showSavePrompt(saved.site, `Updated "${saved.site}" locally (${saved.chunks.length} chunks, ${saved.images.length} images). You can save an updated .ragchat.json file.`);
  } catch (err) {
    el("ingestStatusLabel").textContent = `Failed: ${err.message}`;
  } finally {
    el("ingestBtn").disabled = false;
  }
}

async function handleImportFile(file) {
  if (!file) return;
  try {
    await ensureStoragePermissionOnSave();
    const saved = await LocalStore.importBundleFile(file);
    setIngestMode("existing");
    await refreshLocalKbs(saved.site);
    el("savePromptBanner").classList.add("hidden");
  } catch (err) {
    alert(`Could not load file: ${err.message}`);
  }
}

async function handleSaveToFile() {
  if (!state.site) return;
  try {
    const savedName = await LocalStore.exportBundleFile(state.site);
    if (savedName) {
      el("savePromptBanner").classList.add("hidden");
    }
  } catch (err) {
    alert(`Could not save file: ${err.message}`);
  }
}

// Local storage permission events
el("allowBrowserBtn").addEventListener("click", async () => {
  await LocalStore.requestBrowserPermission();
  await refreshStorageBanner();
});

el("chooseFolderBtn").addEventListener("click", async () => {
  try {
    await LocalStore.requestFolderPermission();
    await refreshLocalKbs(state.site);
  } catch (err) {
    if (err?.name !== "AbortError") {
      alert(`Folder access error: ${err.message}`);
    }
  }
});

el("reconnectFolderBtn").addEventListener("click", async () => {
  try {
    await LocalStore.reconnectFolderPermission();
    await refreshLocalKbs(state.site);
  } catch (err) {
    alert(`Could not reconnect folder: ${err.message}`);
  }
});

// Load & Save bundle events
el("loadBundleBtn").addEventListener("click", () => el("loadBundleInput").click());
el("emptyLoadBtn").addEventListener("click", () => el("loadBundleInput").click());
el("loadBundleInput").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  await handleImportFile(file);
});

el("saveLocalFileBtn").addEventListener("click", handleSaveToFile);
el("bannerSaveFileBtn").addEventListener("click", handleSaveToFile);
el("bannerDismissBtn").addEventListener("click", () => el("savePromptBanner").classList.add("hidden"));

// DB & Chat bindings
el("indexForm").addEventListener("submit", startIndexing);
el("ingestForm").addEventListener("submit", startIngest);
el("modeExistingBtn").addEventListener("click", () => setIngestMode("existing"));
el("modeNewBtn").addEventListener("click", () => setIngestMode("new"));

el("siteSelect").addEventListener("change", async (e) => {
  state.site = e.target.value;
  localStorage.setItem("rag_active_site_v4", state.site);
  if (state.site && Array.from(el("ingestTargetSelect").options).some((o) => o.value === state.site)) {
    el("ingestTargetSelect").value = state.site;
  }
  await loadActiveHistory();
});

el("ingestTargetSelect").addEventListener("change", async (e) => {
  const chosen = e.target.value;
  if (chosen && state.kbMap.has(chosen) && chosen !== state.site) {
    state.site = chosen;
    el("siteSelect").value = chosen;
    localStorage.setItem("rag_active_site_v4", state.site);
    await loadActiveHistory();
  }
});

el("newChatBtn").addEventListener("click", async () => {
  if (!state.site) return;
  const current = getCurrentThread();
  if (current && (!current.turns || current.turns.length === 0)) {
    await loadActiveHistory();
    return;
  }
  const fresh = {
    id: makeThreadId(),
    title: "New Chat",
    updatedAt: Date.now(),
    turns: [],
  };
  state.threads.unshift(fresh);
  state.threads = state.threads.slice(0, 20);
  state.activeThreadId = fresh.id;
  await LocalStore.saveHistory(state.site, state.activeThreadId, state.threads);
  await loadActiveHistory();
});

el("clearChatBtn").addEventListener("click", async () => {
  if (!state.site) return;
  state.threads = state.threads.filter((t) => t.id !== state.activeThreadId);
  state.activeThreadId = state.threads[0]?.id || "";
  await LocalStore.saveHistory(state.site, state.activeThreadId, state.threads);
  await loadActiveHistory();
});

el("deleteDbBtn").addEventListener("click", async () => {
  if (!state.site) return;
  if (!confirm(`Delete "${state.site}" and its chat history from your local storage?`)) return;
  await LocalStore.deleteKb(state.site);
  await refreshLocalKbs();
});

el("chatForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const input = el("questionInput");
  const text = input.value;
  if (!text.trim() || state.busy) return;
  input.value = "";
  input.style.height = "auto";
  sendQuestion(text);
});

el("questionInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    el("chatForm").dispatchEvent(new Event("submit"));
  }
});

el("questionInput").addEventListener("input", (e) => {
  e.target.style.height = "auto";
  e.target.style.height = Math.min(e.target.scrollHeight, 140) + "px";
});

document.querySelectorAll(".prompt-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    sendQuestion(btn.dataset.q);
  });
});

el("lightboxClose").addEventListener("click", closeLightbox);
el("lightboxBackdrop").addEventListener("click", closeLightbox);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeLightbox();
});

el("openSidebarBtn").addEventListener("click", () => el("sidebar").classList.add("open"));
el("closeSidebarBtn").addEventListener("click", () => el("sidebar").classList.remove("open"));

loadHealth().catch((err) => {
  if (isClientLocalhost()) {
    el("apiStatusBanner").classList.remove("hidden");
    el("apiStatusBanner").textContent = `Server error: ${err.message}`;
    el("apiStatusBanner").className = "status-pill status-err";
  }
});
