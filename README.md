# Website RAG Chatbot

Give it a website link. It scrapes the text and images, then answers questions about the site.
Images are shown only when you ask for them, and follow-up questions use earlier answers.

## Setup (Python 3.10 or newer)

    python -m venv venv
    venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env         # Mac/Linux: cp .env.example .env

Put your free Groq key (https://console.groq.com/keys) in `.env`, then run:

    python app.py

Open `http://127.0.0.1:8000` in your browser.

The first run downloads the two embedding models, so it needs internet and takes a while.
For JavaScript-heavy sites also run `playwright install chromium` and tick the box in the sidebar.

Create an account with a Gmail address and verify its emailed code. To test without SMTP locally,
the app displays the development code in the UI. Online, login codes are sent to the registered Gmail.

## Host online (Render example)

This app keeps accounts, vector indexes, uploaded images, and chat history in local files. The hosted
service therefore needs a persistent disk and must run as a single instance; do not scale it horizontally.

1. Push this project to a GitHub repository and create a **Web Service** on Render from that repository.
2. Set the build command to `pip install -r requirements.txt` and the start command to `python app.py`.
   The app binds to `0.0.0.0` and uses Render's `PORT` environment variable.
3. Add a persistent disk to the service, mounted at `/var/data`, and set `RAG_DATA_DIR=/var/data`.
   This is required to keep user accounts, uploaded images, chat history, and both vector stores after deploys.
4. Add these environment variables in the service settings:
   - `GROQ_API_KEY`: your Groq API key.
   - `SMTP_EMAIL`: the Gmail account used to send codes.
   - `SMTP_APP_PASSWORD`: a Google App Password for that account (enable 2-Step Verification first).
   - `SMTP_HOST=smtp.gmail.com` and `SMTP_PORT=587`.
5. Deploy, open the HTTPS URL Render provides, register with a Gmail address, and check that inbox for the
   verification code. Then log out and test signing back in with a new emailed code.
6. Create two separate test accounts and verify that each only sees its own knowledge bases and chat history.
   Keep API keys and app passwords only in the host's secret environment settings, never in source control.

The free hosting tier may not provide durable persistent storage or enough memory for the embedding models.
Use a plan with persistent-disk support and enough RAM. Back up the mounted data directory regularly; if the
disk is lost, account databases and indexed data cannot be recovered from the source repository alone.

## How it works

    link -> scraper -> text chunks -> MiniLM -> Chroma
                    -> images      -> CLIP + caption embedding -> Qdrant (files in data/images)

    question + chat memory -> LLM 1: rewrite follow-up, decide if images are wanted
                           -> search Chroma (and Qdrant only if images were asked for)
                           -> LLM 2: raw text + image captions -> strict JSON answer

**Why Qdrant for images:** it runs locally without a server and stores two vectors per image,
one for how the picture looks (CLIP) and one for its caption. The picture files stay on disk;
the database keeps their vectors, paths and source pages.

## Output structure

    {
      "answer_found": true,
      "title": "...",
      "answer": "...",
      "key_points": ["..."],
      "images": [{"path": "...", "url": "...", "caption": "...", "page": "..."}],
      "sources": ["https://..."]
    }

## Try these

    What does this company do?
    Explain the second point more.
    Show me a picture of it.
    Show another one.

## Files

| File | Job |
| --- | --- |
| app.py | FastAPI server & API endpoints |
| static/ | Native HTML, CSS, and JS chat UI |
| scraper.py | crawling, text and image extraction |
| indexer.py | chunking and storing |
| embeddings.py | local embedding models |
| stores.py | Chroma and Qdrant |
| rag.py | follow-ups, retrieval, answer |
| llm.py | Groq structured output |
| config.py | settings |
| tests/test_offline.py | `python tests/test_offline.py` (no key needed) |

## Limits

- Groq's free plan has per-minute and daily token limits. A "429" error means wait a minute.
- The answering model reads captions, not pixels, so sites with poor alt text give weaker image picks.
- SVG images, PDFs and pages behind a login are not read.
- Run only one copy of the app at a time (local Qdrant locks its folder).
- Chat memory lasts until the browser tab is refreshed; indexed websites stay saved.
- Scrape only sites you are allowed to. robots.txt is respected.
