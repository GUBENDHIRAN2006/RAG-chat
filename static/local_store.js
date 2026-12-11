/**
 * Browser & local-folder storage + local vector/hybrid retrieval for Rag Chat.
 * All chunks, embeddings, images, and chat history live strictly on the user's device.
 */
const DB_NAME = "ragchat_local_v1";
const DB_VERSION = 1;
const PERM_KEY = "ragchat_storage_permission_v1";

const STOPWORDS = new Set([
  "a", "an", "and", "are", "about", "all", "any", "as", "at", "be", "by", "can",
  "do", "does", "for", "from", "give", "have", "how", "i", "in", "is", "it",
  "its", "me", "more", "my", "of", "on", "or", "other", "show", "some", "tell",
  "that", "the", "their", "them", "they", "this", "to", "us", "was", "we",
  "what", "when", "where", "which", "who", "with", "you", "your",
  "image", "images", "photo", "photos", "picture", "pictures", "pic", "pics",
]);

const SYNONYMS = {
  phone: ["call", "contact", "mobile"],
  number: ["call", "contact"],
  numbers: ["call", "contact"],
  address: ["location"],
  price: ["pricing", "cost", "rs"],
  prices: ["pricing", "cost", "rs"],
  cost: ["price", "pricing", "rs"],
};

function tokenize(text) {
  return new Set((String(text || "").toLowerCase().match(/[a-z0-9]+/g)) || []);
}

function keywords(text) {
  const out = new Set();
  for (const t of tokenize(text)) {
    if (!STOPWORDS.has(t)) out.add(t);
  }
  return out;
}

function expandedKeywords(text) {
  const kw = keywords(text);
  const extra = new Set(kw);
  for (const w of kw) {
    for (const s of SYNONYMS[w] || []) extra.add(s);
  }
  return extra;
}

function dot(a, b) {
  if (!a || !b || a.length !== b.length) return 0;
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

function overlapCount(a, b) {
  let c = 0;
  for (const x of a) if (b.has(x)) c++;
  return c;
}

function jaccard(a, b) {
  if (!a.size && !b.size) return 0;
  const inter = overlapCount(a, b);
  const union = a.size + b.size - inter;
  return union ? inter / union : 0;
}

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains("kbs")) {
        db.createObjectStore("kbs", { keyPath: "site" });
      }
      if (!db.objectStoreNames.contains("history")) {
        db.createObjectStore("history", { keyPath: "site" });
      }
      if (!db.objectStoreNames.contains("meta")) {
        db.createObjectStore("meta", { keyPath: "key" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function idbGet(storeName, key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, "readonly");
    const req = tx.objectStore(storeName).get(key);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

async function idbGetAll(storeName) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, "readonly");
    const req = tx.objectStore(storeName).getAll();
    req.onsuccess = () => resolve(req.result || []);
    req.onerror = () => reject(req.error);
  });
}

async function idbPut(storeName, value) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, "readwrite");
    const req = tx.objectStore(storeName).put(value);
    req.onsuccess = () => resolve(true);
    req.onerror = () => reject(req.error);
  });
}

async function idbDelete(storeName, key) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, "readwrite");
    const req = tx.objectStore(storeName).delete(key);
    req.onsuccess = () => resolve(true);
    req.onerror = () => reject(req.error);
  });
}

function safeFileSlug(site) {
  return String(site || "kb").replace(/[^a-zA-Z0-9._-]+/g, "_");
}

async function getSavedFolderHandle() {
  try {
    const rec = await idbGet("meta", "dir_handle");
    return rec ? rec.handle : null;
  } catch {
    return null;
  }
}

async function writeKbToFolder(handle, kb) {
  if (!handle) return;
  try {
    const perm = await handle.queryPermission({ mode: "readwrite" });
    if (perm !== "granted") return;
    const fname = `ragchat_kb_${safeFileSlug(kb.site)}.json`;
    const fileHandle = await handle.getFileHandle(fname, { create: true });
    const writable = await fileHandle.createWritable();
    await writable.write(JSON.stringify(kb));
    await writable.close();
  } catch {
    // Non-fatal if folder disconnected
  }
}

async function writeHistoryToFolder(handle, histEntry) {
  if (!handle) return;
  try {
    const perm = await handle.queryPermission({ mode: "readwrite" });
    if (perm !== "granted") return;
    const fname = `ragchat_history_${safeFileSlug(histEntry.site)}.json`;
    const fileHandle = await handle.getFileHandle(fname, { create: true });
    const writable = await fileHandle.createWritable();
    await writable.write(JSON.stringify(histEntry));
    await writable.close();
  } catch {
    // Non-fatal
  }
}

async function deleteFromFolder(handle, site) {
  if (!handle) return;
  try {
    const perm = await handle.queryPermission({ mode: "readwrite" });
    if (perm !== "granted") return;
    await handle.removeEntry(`ragchat_kb_${safeFileSlug(site)}.json`).catch(() => {});
    await handle.removeEntry(`ragchat_history_${safeFileSlug(site)}.json`).catch(() => {});
  } catch {
    // Non-fatal
  }
}

async function syncFromFolder(handle) {
  if (!handle) return 0;
  let loaded = 0;
  for await (const entry of handle.values()) {
    if (entry.kind !== "file" || !entry.name.endsWith(".json")) continue;
    try {
      const file = await entry.getFile();
      const parsed = JSON.parse(await file.text());
      if (entry.name.startsWith("ragchat_kb_") && parsed?.site && Array.isArray(parsed.chunks)) {
        await idbPut("kbs", parsed);
        loaded++;
      } else if (entry.name.startsWith("ragchat_history_") && parsed?.site && Array.isArray(parsed.threads)) {
        await idbPut("history", parsed);
      }
    } catch {
      // Skip unrelated/corrupt json
    }
  }
  return loaded;
}

window.LocalStore = {
  supportsFolderPicker() {
    return typeof window.showDirectoryPicker === "function";
  },

  async getStorageStatus() {
    const permChoice = localStorage.getItem(PERM_KEY) || "unset";
    const handle = await getSavedFolderHandle();
    if (handle) {
      try {
        const perm = await handle.queryPermission({ mode: "readwrite" });
        if (perm === "granted") {
          return { mode: "folder", folderName: handle.name, granted: true };
        }
        return { mode: "folder_reconnect", folderName: handle.name, granted: false };
      } catch {
        // Fallback to browser storage
      }
    }
    if (permChoice === "browser") {
      return { mode: "browser", folderName: "", granted: true };
    }
    return { mode: "unset", folderName: "", granted: false };
  },

  async requestBrowserPermission() {
    if (navigator.storage && typeof navigator.storage.persist === "function") {
      await navigator.storage.persist().catch(() => false);
    }
    localStorage.setItem(PERM_KEY, "browser");
    return this.getStorageStatus();
  },

  async requestFolderPermission() {
    if (!this.supportsFolderPicker()) {
      return this.requestBrowserPermission();
    }
    const handle = await window.showDirectoryPicker({ mode: "readwrite" });
    await idbPut("meta", { key: "dir_handle", handle });
    localStorage.setItem(PERM_KEY, "folder");
    await syncFromFolder(handle);
    // Also mirror existing IndexedDB KBs & history into the newly chosen folder
    for (const kb of await idbGetAll("kbs")) await writeKbToFolder(handle, kb);
    for (const h of await idbGetAll("history")) await writeHistoryToFolder(handle, h);
    return this.getStorageStatus();
  },

  async reconnectFolderPermission() {
    const handle = await getSavedFolderHandle();
    if (!handle) return this.requestFolderPermission();
    const perm = await handle.requestPermission({ mode: "readwrite" });
    if (perm === "granted") {
      await syncFromFolder(handle);
      for (const kb of await idbGetAll("kbs")) await writeKbToFolder(handle, kb);
      for (const h of await idbGetAll("history")) await writeHistoryToFolder(handle, h);
    }
    return this.getStorageStatus();
  },

  async listKbs() {
    const all = await idbGetAll("kbs");
    return all.sort((a, b) => a.site.localeCompare(b.site));
  },

  async getKb(site) {
    if (!site) return null;
    return idbGet("kbs", site);
  },

  async saveKb(kb) {
    const record = {
      format: "ragchat-kb-v1",
      site: kb.site,
      updatedAt: Date.now(),
      chunks: kb.chunks || [],
      images: kb.images || [],
    };
    await idbPut("kbs", record);
    const handle = await getSavedFolderHandle();
    await writeKbToFolder(handle, record);
    return record;
  },

  async mergeWebsiteBundle(bundle) {
    const existing = await this.getKb(bundle.site);
    if (!existing) {
      return this.saveKb(bundle);
    }
    // Replace previously crawled 'web' items while preserving added PDF/Word/text items
    const keptChunks = (existing.chunks || []).filter((c) => (c.source_type || "web") !== "web");
    const keptImages = (existing.images || []).filter((im) => (im.source_type || "web") !== "web");
    const chunkMap = new Map();
    for (const c of keptChunks) chunkMap.set(c.id, c);
    for (const c of bundle.chunks || []) chunkMap.set(c.id, c);

    const imgMap = new Map();
    for (const im of keptImages) imgMap.set(im.id, im);
    for (const im of bundle.images || []) imgMap.set(im.id, im);

    return this.saveKb({
      site: bundle.site,
      chunks: Array.from(chunkMap.values()),
      images: Array.from(imgMap.values()),
    });
  },

  async mergeExtraBundle(bundle) {
    const existing = await this.getKb(bundle.site);
    if (!existing) {
      return this.saveKb(bundle);
    }
    const chunkMap = new Map((existing.chunks || []).map((c) => [c.id, c]));
    for (const c of bundle.chunks || []) chunkMap.set(c.id, c);

    const imgMap = new Map((existing.images || []).map((im) => [im.id, im]));
    for (const im of bundle.images || []) imgMap.set(im.id, im);

    return this.saveKb({
      site: bundle.site,
      chunks: Array.from(chunkMap.values()),
      images: Array.from(imgMap.values()),
    });
  },

  async deleteKb(site) {
    await idbDelete("kbs", site);
    await idbDelete("history", site);
    const handle = await getSavedFolderHandle();
    await deleteFromFolder(handle, site);
  },

  async getHistory(site) {
    if (!site) return { site: "", activeThreadId: "", threads: [] };
    const rec = await idbGet("history", site);
    return rec || { site, activeThreadId: "", threads: [] };
  },

  async saveHistory(site, activeThreadId, threads) {
    if (!site) return;
    const entry = { site, activeThreadId: activeThreadId || "", threads: threads || [] };
    await idbPut("history", entry);
    const handle = await getSavedFolderHandle();
    await writeHistoryToFolder(handle, entry);
  },

  async exportBundleFile(site) {
    const kb = await this.getKb(site);
    if (!kb) throw new Error("No local knowledge base selected to save.");
    const hist = await this.getHistory(site);
    const payload = JSON.stringify({
      format: "ragchat-kb-v1",
      exportedAt: new Date().toISOString(),
      site: kb.site,
      chunks: kb.chunks || [],
      images: kb.images || [],
      history: hist,
    });
    const filename = `${safeFileSlug(kb.site)}.ragchat.json`;

    if (typeof window.showSaveFilePicker === "function") {
      try {
        const fh = await window.showSaveFilePicker({
          suggestedName: filename,
          types: [{ description: "Rag Chat Vector DB", accept: { "application/json": [".ragchat.json", ".json"] } }],
        });
        const w = await fh.createWritable();
        await w.write(payload);
        await w.close();
        return filename;
      } catch (err) {
        if (err && err.name === "AbortError") return null;
      }
    }

    const blob = new Blob([payload], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    return filename;
  },

  async importBundleFile(file) {
    const raw = await file.text();
    const parsed = JSON.parse(raw);
    if (!parsed || !parsed.site || !Array.isArray(parsed.chunks)) {
      throw new Error("Invalid Rag Chat saved file. Expected a .ragchat.json bundle.");
    }
    const saved = await this.saveKb({
      site: parsed.site,
      chunks: parsed.chunks,
      images: Array.isArray(parsed.images) ? parsed.images : [],
    });
    if (parsed.history && Array.isArray(parsed.history.threads)) {
      await this.saveHistory(
        parsed.site,
        parsed.history.activeThreadId || "",
        parsed.history.threads
      );
    }
    return saved;
  },

  searchText(kb, query, queryVec, k = 3) {
    const chunks = kb?.chunks || [];
    if (!chunks.length) return [];

    const qKw = expandedKeywords(query);
    const candidates = [];

    for (const c of chunks) {
      const sim = dot(queryVec, c.embedding);
      const dist = 1.0 - sim;
      const headKw = tokenize(`${c.title || ""} ${c.url || ""}`);
      const docKw = tokenize(c.text || "");
      let textOverlap = 0;
      let headOverlap = 0;
      if (qKw.size) {
        textOverlap = overlapCount(qKw, docKw) / qKw.size;
        headOverlap = overlapCount(qKw, headKw) / qKw.size;
      }
      const score = sim + 0.45 * textOverlap + 0.30 * headOverlap;
      candidates.push({
        score,
        dist,
        row: { id: c.id, text: c.text, url: c.url, title: c.title },
      });
    }

    candidates.sort((a, b) => b.score - a.score);
    if (candidates.length) {
      const topUrl = candidates[0].row.url;
      for (let i = 1; i < candidates.length; i++) {
        if (candidates[i].row.url === topUrl && (!qKw.size || overlapCount(qKw, tokenize(candidates[i].row.text)) > 0)) {
          candidates[i].score += 0.04;
        }
      }
      candidates.sort((a, b) => b.score - a.score);
    }

    const selected = [];
    const selectedTokens = [];
    const perUrl = {};
    const coveredKw = new Set();
    const remaining = candidates.slice(0, 60);

    while (remaining.length && selected.length < k) {
      if (coveredKw.size && qKw.size > coveredKw.size) {
        const uncovered = new Set([...qKw].filter((w) => !coveredKw.has(w)));
        remaining.sort((a, b) => {
          const aCov = overlapCount(uncovered, tokenize(`${a.row.title} ${a.row.text}`)) / uncovered.size;
          const bCov = overlapCount(uncovered, tokenize(`${b.row.title} ${b.row.text}`)) / uncovered.size;
          return (b.score + 0.18 * bCov) - (a.score + 0.18 * aCov);
        });
      }
      const item = remaining.shift();
      if (selected.length >= 2 && item.dist > 0.78) continue;
      const maxPerUrl = (item.row.url || "").startsWith("file://") || (item.row.url || "").startsWith("note://") ? 3 : 2;
      if ((perUrl[item.row.url] || 0) >= maxPerUrl) continue;

      const words = tokenize(item.row.text);
      let isDup = false;
      for (const prev of selectedTokens) {
        if (jaccard(words, prev) > 0.65) {
          isDup = true;
          break;
        }
      }
      if (isDup) continue;

      selected.push(item.row);
      selectedTokens.push(words);
      for (const w of qKw) {
        if (tokenize(`${item.row.title} ${item.row.url} ${item.row.text}`).has(w)) {
          coveredKw.add(w);
        }
      }
      perUrl[item.row.url] = (perUrl[item.row.url] || 0) + 1;
    }
    return selected;
  },

  searchImages(kb, query, clipVec, captionVec, k = 5, excludeIds = new Set()) {
    const imgs = (kb?.images || []).filter((im) => !excludeIds.has(im.id));
    if (!imgs.length) return [];

    const qWords = keywords(query);
    const wantsClients = ["client", "clients", "partner", "partners", "logo", "logos"].some((w) => qWords.has(w));
    const scores = new Map();
    const byId = new Map();

    const rankBy = (vec, field, weight) => {
      if (!vec || !vec.length) return;
      const ranked = imgs
        .map((im) => ({ im, sim: dot(vec, im[field]) }))
        .sort((a, b) => b.sim - a.sim);
      ranked.forEach(({ im }, rank) => {
        scores.set(im.id, (scores.get(im.id) || 0) + weight / (45 + rank));
        byId.set(im.id, im);
      });
    };

    rankBy(clipVec, "clip", 0.85);
    rankBy(captionVec, "caption_vec", 1.25);

    for (const [id, im] of byId.entries()) {
      const ownCap = (im.caption || "").toLowerCase();
      if (qWords.size) {
        const capWords = tokenize(ownCap);
        scores.set(id, scores.get(id) + 0.06 * (overlapCount(qWords, capWords) / qWords.size));
      }
      if (!wantsClients && ownCap.includes("cogito clients")) {
        scores.set(id, scores.get(id) - 0.06);
      }
    }

    return Array.from(scores.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, k)
      .map(([id]) => byId.get(id));
  },
};
