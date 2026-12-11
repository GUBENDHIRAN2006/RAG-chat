"""URL / Documents / Extra Text -> chunk -> embed -> portable local-storage bundle."""
import base64
import hashlib
from pathlib import Path
import re
import tempfile

import config
import documents
import embeddings
import scraper


def chunk_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):   # prefer to cut at a line or sentence end
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + size // 2:
                end = cut + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def sanitize_kb_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", (name or "").strip()).strip("-.").lower()
    return cleaned[:64]


def _round_vec(vec):
    return [round(float(x), 6) for x in vec]


def _encode_bundle(site, raw_chunks, raw_images, progress=print, pages_count=0):
    """Deduplicate, compute text & CLIP embeddings, and encode images as JPEG data URLs."""
    unique = {}
    for c in raw_chunks:
        cid = hashlib.sha1(f"{site}|{c['text']}".encode("utf-8")).hexdigest()
        unique[cid] = c
    chunk_ids = list(unique)

    progress(f"Creating embeddings for {len(chunk_ids)} text chunks and {len(raw_images)} images...")
    embedded_chunks = []
    for i in range(0, len(chunk_ids), 64):
        batch_ids = chunk_ids[i:i + 64]
        vecs = embeddings.embed_texts(
            [f"{unique[k]['title']}\n{unique[k]['text']}" for k in batch_ids]
        )
        for cid, vec in zip(batch_ids, vecs):
            c = unique[cid]
            embedded_chunks.append({
                "id": cid,
                "text": c["text"],
                "url": c["url"],
                "title": c["title"],
                "source_type": c.get("source_type", "web"),
                "embedding": _round_vec(vec),
            })

    dedup_images = {}
    for im in raw_images:
        img_id = hashlib.sha1(f"{site}|{im['hash']}".encode("utf-8")).hexdigest()
        if img_id not in dedup_images:
            dedup_images[img_id] = im
    img_list = list(dedup_images.items())

    embedded_images = []
    for i in range(0, len(img_list), 16):
        batch = img_list[i:i + 16]
        paths = [im["path"] for _, im in batch]
        clip_vecs = embeddings.embed_images(paths)
        cap_vecs = embeddings.embed_texts(
            [f"{im['caption']} | {im['page_title']}" for _, im in batch]
        )
        for (img_id, im), cvec, tvec in zip(batch, clip_vecs, cap_vecs):
            b64 = base64.b64encode(Path(im["path"]).read_bytes()).decode("ascii")
            embedded_images.append({
                "id": img_id,
                "hash": im["hash"],
                "url": im["url"],
                "caption": im["caption"],
                "page": im["page"],
                "page_title": im["page_title"],
                "source_type": im.get("source_type", "web"),
                "data_url": f"data:image/jpeg;base64,{b64}",
                "clip": _round_vec(cvec),
                "caption_vec": _round_vec(tvec),
            })

    return {
        "format": "ragchat-kb-v1",
        "site": site,
        "pages": pages_count,
        "chunks": embedded_chunks,
        "images": embedded_images,
    }


def build_website_bundle(url, max_pages=config.MAX_PAGES, use_browser=False, progress=print):
    """Crawl a website into a temporary folder and return a self-contained embedded KB bundle."""
    with tempfile.TemporaryDirectory() as tmpdir:
        pages, images = scraper.crawl(url, max_pages, use_browser, progress, image_dir=tmpdir)
        chunks = [
            {"text": c, "url": p["url"], "title": p["title"], "source_type": "web"}
            for p in pages for c in chunk_text(p["text"])
        ]
        if not chunks and not images:
            raise ValueError(
                "Nothing could be read from this site. Check the link, or turn on the JavaScript option."
            )
        site = scraper.site_key(pages[0]["url"])
        return _encode_bundle(site, chunks, images, progress=progress, pages_count=len(pages))


def build_extra_bundle(target_kb="", new_db_name="", files=None,
                       extra_text="", extra_title="", extra_url="",
                       use_browser=False, progress=print):
    """Extract PDF, Word, text files, notes, or an extra page into an embedded KB bundle."""
    files = files or []
    if new_db_name.strip():
        kb = sanitize_kb_name(new_db_name)
        if not kb:
            raise ValueError("Please enter a valid name for the new vector database.")
    elif target_kb.strip():
        kb = target_kb.strip()
    elif files:
        kb = sanitize_kb_name(Path(files[0][0]).stem) or "documents-kb"
    else:
        raise ValueError("Select an existing knowledge base or provide a new database name.")

    all_sections, all_images = [], []
    with tempfile.TemporaryDirectory() as tmpdir:
        for filename, raw_bytes in files:
            progress(f"Extracting {filename}...")
            secs, imgs = documents.extract_document(filename, raw_bytes, image_dir=tmpdir)
            all_sections.extend(secs)
            all_images.extend(imgs)

        if extra_text and extra_text.strip():
            label = (extra_title or "").strip() or "Additional Notes"
            slug = sanitize_kb_name(label) or "notes"
            all_sections.append({
                "title": label,
                "url": f"note://{slug}",
                "text": extra_text.strip(),
                "source_type": "text",
            })

        if extra_url and extra_url.strip():
            progress(f"Fetching extra page {extra_url.strip()}...")
            page, page_imgs = scraper.crawl_single_page(
                extra_url.strip(), use_browser=use_browser, image_dir=tmpdir
            )
            if page["text"]:
                all_sections.append({
                    "title": page["title"],
                    "url": page["url"],
                    "text": page["text"],
                    "source_type": "web",
                })
            all_images.extend(page_imgs)

        chunks = [
            {
                "text": c,
                "url": sec["url"],
                "title": sec["title"],
                "source_type": sec.get("source_type", "file"),
            }
            for sec in all_sections
            for c in chunk_text(sec["text"])
        ]

        if not chunks and not all_images:
            raise ValueError("No readable text or images found in the provided files/data.")

        return _encode_bundle(kb, chunks, all_images, progress=progress, pages_count=0)
