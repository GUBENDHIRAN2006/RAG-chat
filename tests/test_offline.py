"""End-to-end offline check for stateless Rag Chat + client-side local storage architecture.

Covers:
1. Full-page crawling (header, nav, main, hero outside main, aside, footer, JSON-LD, tel/mailto, PHP URLs).
2. Stateless bundle generation (chunks + embeddings + JPEG data_url images) for websites, Word (.docx), PDF, and extra notes.
3. FastAPI stateless endpoints (/api/health, /api/index, /api/ingest, /api/chat/plan, /api/chat/answer).
4. Localhost vs hosted telemetry hiding (API status, token efficiency, model names).
5. Zero login wall and zero server-side user data storage.

Run from the project folder:  python tests/test_offline.py
"""
import functools
import hashlib
import io
import os
import sys
import tempfile
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient
from PIL import Image

work = Path(tempfile.mkdtemp())
os.environ["RAG_DATA_DIR"] = str(work / "data")
os.environ["GROQ_API_KEY"] = "test-key"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app as web_app  # noqa: E402
import config, embeddings, indexer, llm  # noqa: E402


def fake_vector(text, size):
    vector = [0.0] * size
    for word in text.lower().split():
        vector[int(hashlib.md5(word.strip(".,?|").encode()).hexdigest(), 16) % size] += 1
    vector[0] += 0.01
    norm = sum(x * x for x in vector) ** 0.5
    return [x / norm for x in vector]


embeddings.embed_texts = lambda texts: [fake_vector(t, config.TEXT_DIM) for t in texts]
embeddings.embed_images = lambda paths: [fake_vector(p, config.CLIP_DIM) for p in paths]
embeddings.embed_image_query = lambda text: fake_vector(text, config.CLIP_DIM)

site_dir = work / "site"
site_dir.mkdir()
for name, colour in (("bike", "red"), ("helmet", "blue")):
    Image.new("RGB", (400, 300), colour).save(site_dir / f"{name}.png")
Image.new("RGB", (20, 20)).save(site_dir / "tiny.png")

(site_dir / "index.html").write_text(
    '<html><head><title>Shop</title>'
    '<script type="application/ld+json">{"@type":"Store","telephone":"+1-555-0199"}</script></head>'
    '<body>'
    '<header><a href="tel:+15550100">Call Header</a><nav><a href="/services.php?cat=helmets">Helmets</a></nav></header>'
    '<section class="hero">Top Hero Banner Offer</section>'
    '<main><h1>Red Bike</h1><div>The red bike costs 200 dollars.</div>'
    '<img src="bike.png" alt="red bike"><img src="tiny.png"></main>'
    '<aside>Sidebar Warranty Info: 2 years warranty</aside>'
    '<footer>Footer Address: 42 Cycle Lane</footer>'
    '</body></html>',
    encoding="utf-8",
)


class CustomHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/services.php"):
            body = (
                b'<html><head><title>Helmet PHP</title></head><body>'
                b'<header><a href="tel:+15550100">Call Header</a></header>'
                b'<main><h1>Blue Helmet</h1><p>The blue helmet costs 30 dollars.</p>'
                b'<img src="helmet.png" alt="blue helmet"></main>'
                b'<footer>Footer Address: 42 Cycle Lane</footer>'
                b'</body></html>'
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(CustomHandler, directory=str(site_dir)))
threading.Thread(target=server.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{server.server_port}/index.html"

plan_stub = {}


def fake_llm(model, system, user, schema, max_tokens=2000):
    if schema is llm.ROUTER_SCHEMA:
        return dict(plan_stub)
    return {
        "answer_found": True,
        "title": "Bike",
        "answer": "It costs 200 dollars.",
        "key_points": ["Price: 200"],
        "source_numbers": [1, 99],
        "image_numbers": [1],
    }


llm.ask_json = fake_llm

# 1. Direct bundle build checks
bundle = indexer.build_website_bundle(url, progress=lambda m: None)
assert bundle["format"] == "ragchat-kb-v1"
assert bundle["pages"] == 2
assert len(bundle["images"]) == 2
assert all(im["data_url"].startswith("data:image/jpeg;base64,") for im in bundle["images"])
assert all(len(c["embedding"]) == config.TEXT_DIM for c in bundle["chunks"])

all_text = "\n".join(c["text"] for c in bundle["chunks"])
for expected in (
    "Top Hero Banner Offer", "Sidebar Warranty Info", "Footer Address: 42 Cycle Lane",
    "Call Header", "+15550100", "+1-555-0199", "blue helmet costs 30 dollars",
):
    assert expected in all_text, f"Missing scraped content: {expected}"

docx_buf = io.BytesIO()
doc = Document()
doc.add_paragraph("Special VIP Discount: 15 percent off for club members.")
tbl = doc.add_table(rows=1, cols=2)
tbl.rows[0].cells[0].text = "Plan"
tbl.rows[0].cells[1].text = "Gold"
doc.save(docx_buf)

pdf_buf = io.BytesIO()
Image.new("RGB", (200, 100), "white").save(pdf_buf, format="PDF")

extra_bundle = indexer.build_extra_bundle(
    target_kb=bundle["site"],
    files=[("vip.docx", docx_buf.getvalue()), ("blank.pdf", pdf_buf.getvalue())],
    extra_text="Store opens at 9 AM daily.",
    extra_title="Hours",
    progress=lambda m: None,
)
assert extra_bundle["site"] == bundle["site"]
extra_text_all = "\n".join(c["text"] for c in extra_bundle["chunks"])
assert "Special VIP Discount" in extra_text_all
assert "Store opens at 9 AM daily." in extra_text_all

# 2. FastAPI stateless endpoints + localhost vs hosted visibility
local_client = TestClient(web_app.app, client=("127.0.0.1", 50000))
remote_client = TestClient(web_app.app, client=("203.0.113.10", 50000))

local_health = local_client.get("/api/health", headers={"host": "127.0.0.1:8000"}).json()
assert local_health["is_local"] is True
assert "api_key_set" in local_health and "router_model" in local_health and "answer_model" in local_health
assert "sites" not in local_health

hosted_health = remote_client.get("/api/health", headers={"host": "ragchat.onrender.com"}).json()
assert hosted_health["is_local"] is False
assert "api_key_set" not in hosted_health
assert "router_model" not in hosted_health
assert "answer_model" not in hosted_health

# /api/index returns complete local bundle and cleans up job state
idx_resp = remote_client.post("/api/index", headers={"host": "ragchat.onrender.com"}, json={"url": url, "max_pages": 10})
assert idx_resp.status_code == 200
job_id = idx_resp.json()["job_id"]
for _ in range(40):
    job = remote_client.get(f"/api/index/{job_id}", headers={"host": "ragchat.onrender.com"}).json()
    if job["status"] != "running":
        break
    time.sleep(0.1)
assert job["status"] == "done" and job["result"]["format"] == "ragchat-kb-v1"
assert remote_client.get(f"/api/index/{job_id}", headers={"host": "ragchat.onrender.com"}).status_code == 404

# /api/ingest works for New Vector DB and Existing DB without login
ing_resp = remote_client.post(
    "/api/ingest",
    headers={"host": "ragchat.onrender.com"},
    data={"new_db_name": "My Docs", "extra_text": "Custom FAQ entry", "extra_title": "FAQ"},
    files={"files": ("test.docx", docx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
)
assert ing_resp.status_code == 200
ing_job_id = ing_resp.json()["job_id"]
for _ in range(40):
    ing_job = remote_client.get(f"/api/index/{ing_job_id}", headers={"host": "ragchat.onrender.com"}).json()
    if ing_job["status"] != "running":
        break
    time.sleep(0.1)
assert ing_job["status"] == "done" and ing_job["result"]["site"] == "my-docs"

# /api/chat/plan and /api/chat/answer (localhost vs hosted)
plan_stub.update(
    standalone_question="red bike price",
    is_follow_up=False,
    wants_images=True,
    wants_more_images=False,
    image_query="red bike",
)
local_plan = local_client.post(
    "/api/chat/plan",
    headers={"host": "127.0.0.1:8000"},
    json={"question": "red bike price", "history": []},
).json()
assert len(local_plan["text_vec"]) == config.TEXT_DIM
assert len(local_plan["clip_vec"]) == config.CLIP_DIM
assert "router_usage" in local_plan

hosted_plan = remote_client.post(
    "/api/chat/plan",
    headers={"host": "ragchat.onrender.com"},
    json={"question": "red bike price", "history": []},
).json()
assert "router_usage" not in hosted_plan

top_chunks = [{"id": c["id"], "text": c["text"], "url": c["url"], "title": c["title"]} for c in bundle["chunks"][:2]]
img_cands = [
    {"id": im["id"], "url": im["url"], "caption": im["caption"], "page": im["page"], "page_title": im["page_title"]}
    for im in bundle["images"][:2]
]

local_ans = local_client.post(
    "/api/chat/answer",
    headers={"host": "127.0.0.1:8000"},
    json={"question": "red bike price", "plan": local_plan["plan"], "chunks": top_chunks, "image_candidates": img_cands, "history": []},
).json()
assert "usage" in local_ans["output"]
assert len(local_ans["output"]["images"]) == 1

hosted_ans = remote_client.post(
    "/api/chat/answer",
    headers={"host": "ragchat.onrender.com"},
    json={"question": "red bike price", "plan": hosted_plan["plan"], "chunks": top_chunks, "image_candidates": img_cands, "history": []},
).json()
assert "usage" not in hosted_ans["output"]
assert "memory" in hosted_ans

home_html = remote_client.get("/").text
assert "<title>Rag Chat</title>" in home_html
assert "Load Saved Data &amp; Start Chat" in home_html
assert "loginForm" not in home_html

server.shutdown()
print("All checks passed.")
