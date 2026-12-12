# Rag Chat — Privacy-First Multimodal Website & Document Q&A

**Rag Chat** is a full-stack, multimodal Retrieval-Augmented Generation (RAG) web application that lets users index entire websites or upload documents (PDF, Word, Text, CSV, JSON, HTML/PHP) and ask grounded questions with matching images and full-conversation follow-up memory.

Designed with a **stateless backend + 100% client-side local storage architecture**: the server processes crawls, embeddings, and LLM calls without storing user databases or chat histories, while every user's vectors, images, and conversations remain privately on their own device.

---

## Key Features

### 1. Full-Page & Multi-Format Website Crawler
- **Comprehensive Section Extraction:** Captures `<header>`, `<nav>`, `<main>`, non-`<main>` sections, `<aside>`, `<footer>`, `<meta>` descriptions/keywords, JSON-LD (`application/ld+json` including `FAQPage` and business contacts), `tel:` / `mailto:` links, `<picture>` sources, and CSS `background-image` banners.
- **PHP & Dynamic Web Formats:** Supports `.php`, `.phtml`, `.asp`, `.aspx`, `.jsp`, `.html`, `.htm`, `.xhtml`, extensionless routes, and query-string URLs (e.g., `services.php?cat=...`) with automatic `<meta charset>` and HTML content sniffing.
- **Sitemap & Link Discovery:** Reads `robots.txt` `Sitemap:` directives, `/sitemap.xml`, `/sitemap_index.xml`, `<a>`, `<area>`, `<iframe>`, `data-href`, and `onclick` routes.
- **JS Render Mode (Optional):** Uses Playwright Chromium with automatic step-by-step page scrolling and `<details>` expansion to capture lazy-loaded content and images.
- **Smart Deduplication:** Deduplicates repeated sitewide header/footer/sidebar blocks across pages and downloads/validates images concurrently.

### 2. Multi-Format Document & Extra Data Ingestion
- **Supported Files:** `.pdf` (text, tables, and embedded images), `.docx` / `.doc` (paragraphs, tables, headers/footers, and embedded images), `.txt`, `.md`, `.csv`, `.tsv`, `.json`, `.html`, `.htm`, `.php`, and `.xml`.
- **Append or Create New:** Add uploaded files, pasted custom notes, or an extra page URL into an **Existing DB** or create a **New Vector DB**.
- **Non-Destructive Re-Crawls:** Re-indexing an existing website refreshes crawled web chunks while preserving manually added PDF, Word, and text notes.

### 3. 100% Private Local Storage & Portable `.ragchat.json` Bundles
- **Permission-Based Device Storage:** Requests browser storage permission (`navigator.storage.persist()` + IndexedDB) or direct local folder access (File System Access API on supported browsers) so all chunks, embeddings, images, and chat history stay on the user's own system.
- **Save & Reload Anytime:** Export any knowledge base (text chunks, 384-dim text vectors, 512-dim CLIP image vectors, JPEG images, and chat threads) as a portable `.ragchat.json` file, and restore it instantly on any visit via **Load Saved Data & Start Chat**.
- **Zero Cross-User Data Exposure:** Even when hosted publicly online, one user can never see another user's indexed websites, uploaded documents, images, or chat history.

### 4. Multimodal RAG & Full-Chat Memory
- **Hybrid Local Vector Retrieval:** Runs cosine similarity + keyword/synonym expansion + sibling-URL boosting + Jaccard deduplication directly in the browser over locally stored embeddings.
- **On-Demand Image Search:** Uses dual-vector ranking (`CLIP` visual embeddings + caption semantic embeddings) and displays matching images only when the user asks for visuals.
- **Structured Grounded Answers:** Uses Groq structured JSON outputs for query rewriting (`ROUTER_MODEL`) and grounded answering (`ANSWER_MODEL`) with clickable source references and image lightbox preview.
- **Localhost-Only Diagnostics:** API status and Token Efficiency metrics are shown only when running on `localhost` / `127.0.0.1` and stay hidden when hosted publicly.

---

## Architecture

```text
User Browser (Local System)                     Stateless FastAPI Server
───────────────────────────                     ────────────────────────
IndexedDB / Local Folder (.ragchat.json)
  ├── Text Chunks + 384-dim Embeddings   ◀────  /api/index  (Crawl + Embed)
  ├── Images (JPEG) + 512-dim CLIP Vecs  ◀────  /api/ingest (PDF/Word/Notes + Embed)
  └── Private Chat History Threads

Chat Query
  1. POST /api/chat/plan                 ────▶  Router LLM + Query Embeddings
  2. Local Vector + Hybrid Search (JS)
  3. POST /api/chat/answer               ────▶  Answer LLM (Top Chunks + Captions)
```

---

## Tech Stack

- **Backend:** FastAPI, Uvicorn, Groq SDK, Sentence-Transformers (`all-MiniLM-L6-v2`, `clip-ViT-B-32`), BeautifulSoup4, `lxml`, `requests`, `pdfplumber`, `PyPDF2`, `python-docx`, Pillow, Playwright (optional)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (`IndexedDB`, File System Access API)
- **LLMs:** Configurable via `.env` (`ROUTER_MODEL`, `ANSWER_MODEL`, Groq API)

---

## Project Structure

```text
website-rag/
├── app.py                # Stateless FastAPI server & CORS setup
├── config.py             # Model names, crawling, chunking & retrieval settings
├── scraper.py            # Full-page HTML/PHP crawler, sitemap & image extractor
├── documents.py          # PDF, Word (.docx/.doc), CSV, JSON & text parser
├── indexer.py            # Chunking, embedding & portable bundle builder
├── embeddings.py         # Local SentenceTransformer (text + CLIP) loaders
├── rag.py                # Query planning, memory compression & answer generation
├── llm.py                # Groq structured JSON schema client with retry handling
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
├── static/
│   ├── index.html        # Rag Chat UI
│   ├── styles.css        # Responsive styling & lightbox
│   ├── config.js         # API base URL configuration (local vs Vercel/Render)
│   ├── local_store.js    # IndexedDB, folder sync, .ragchat.json & JS vector search
│   └── app.js            # UI state, indexing, document upload & chat workflow
└── tests/
    └── test_offline.py   # Offline end-to-end test suite (no API key required)
```

---

## Local Setup & Running

### Prerequisites
- Python 3.10+
- A free Groq API key from [console.groq.com/keys](https://console.groq.com/keys)

### 1. Install Dependencies
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

*(Optional, for JavaScript-rendered websites)*:
```bash
playwright install chromium
```

### 2. Configure Environment Variables
```bash
# Windows:
copy .env.example .env
# macOS/Linux:
cp .env.example .env
```
Edit `.env` and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```

### 3. Run the App
```bash
python app.py
```
Open **`http://127.0.0.1:8000`** in your browser.
*(The first run downloads the local `all-MiniLM-L6-v2` and `clip-ViT-B-32` embedding models.)*

---

## Running Offline Tests

The offline test suite verifies crawling (including `.php` routes, headers, footers, JSON-LD), `.docx`/`.pdf`/text bundling, stateless API endpoints, and localhost vs. hosted visibility without requiring internet access or a Groq API key:

```bash
python tests/test_offline.py
```

---

## Deployment Guide (Render Backend + Vercel Frontend)

### 1. Deploy Backend on Render
1. Create a new **Web Service** on [Render](https://dashboard.render.com) connected to your GitHub repo.
2. Configure:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** Recommended **2 GB RAM+** (for loading `sentence-transformers` + `clip-ViT-B-32` in memory).
3. Add **Environment Variables**:
   - `GROQ_API_KEY` = your Groq API key
   - `CORS_ORIGINS` = `*` (or your Vercel domain, e.g., `https://your-app.vercel.app`)
4. Copy your live Render URL (e.g., `https://your-backend.onrender.com`).

### 2. Point Frontend to Render
Update `static/config.js` with your Render backend URL (no trailing slash):
```js
window.RAG_API_BASE = "https://your-backend.onrender.com";
```
*(Important: leaving `RAG_API_BASE` empty `""` on Vercel will send `/api/...` requests to Vercel instead of Render and return `404`.)*

### 3. Deploy Frontend on Vercel
1. Import the same GitHub repository in [Vercel](https://vercel.com/new).
2. Set:
   - **Framework Preset:** `Other`
   - **Root Directory:** `static`
   - **Build Command:** *(leave empty)*
3. Deploy and open your live Vercel URL!

---

## Environment Variables Reference

| Variable | Required | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | Yes | Groq API key for Router & Answer LLM calls |
| `ROUTER_MODEL` | No | Override router model (default: `openai/gpt-oss-20b`) |
| `ANSWER_MODEL` | No | Override answer model (default: `openai/gpt-oss-120b`) |
| `CORS_ORIGINS` | No | Comma-separated allowed origins for split hosting (default: `*`) |

---

## License

MIT License — feel free to use, modify, and build upon this project.
