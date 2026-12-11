"""Chroma holds text vectors. Qdrant holds image vectors, strictly scoped per user."""
import hashlib
import re
import uuid
from pathlib import Path

import chromadb
from qdrant_client import QdrantClient, models

import config
import embeddings

IMAGES = "images"
STOPWORDS = {
    "a", "an", "and", "are", "about", "all", "any", "as", "at", "be", "by", "can",
    "do", "does", "for", "from", "give", "have", "how", "i", "in", "is", "it",
    "its", "me", "more", "my", "of", "on", "or", "other", "show", "some", "tell",
    "that", "the", "their", "them", "they", "this", "to", "us", "was", "we",
    "what", "when", "where", "which", "who", "with", "you", "your",
    "image", "images", "photo", "photos", "picture", "pictures", "pic", "pics",
}


SYNONYMS = {
    "phone": {"call", "contact", "mobile"},
    "number": {"call", "contact"},
    "numbers": {"call", "contact"},
    "address": {"location"},
    "price": {"pricing", "cost", "rs"},
    "prices": {"pricing", "cost", "rs"},
    "cost": {"price", "pricing", "rs"},
}


def make_namespace(owner_id: str | None, kb_name: str) -> str:
    return f"{owner_id}::{kb_name}" if owner_id else kb_name


def split_namespace(ns: str):
    if "::" in ns:
        owner, name = ns.split("::", 1)
        return owner, name
    return "", ns


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _keywords(text):
    return _tokens(text) - STOPWORDS


def _expanded_keywords(text):
    kw = _keywords(text)
    extra = set()
    for w in kw:
        extra.update(SYNONYMS.get(w, ()))
    return kw | extra


class Store:
    def __init__(self):
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        chroma = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.text = chroma.get_or_create_collection("text", metadata={"hnsw:space": "cosine"})
        self.qdrant = QdrantClient(path=str(config.QDRANT_DIR))
        if not self.qdrant.collection_exists(IMAGES):
            cosine = models.Distance.COSINE
            self.qdrant.create_collection(IMAGES, vectors_config={
                "clip": models.VectorParams(size=config.CLIP_DIM, distance=cosine),
                "caption": models.VectorParams(size=config.TEXT_DIM, distance=cosine),
            })

    @staticmethod
    def _site_filter(ns):
        return models.Filter(must=[models.FieldCondition(
            key="site", match=models.MatchValue(value=ns))])

    def clear_site(self, site, owner_id=None):
        ns = make_namespace(owner_id, site)
        self.text.delete(where={"site": ns})
        self.qdrant.delete(IMAGES, points_selector=models.FilterSelector(
            filter=self._site_filter(ns)))

    def clear_web_site(self, site, owner_id=None):
        """Remove previously crawled web data for `site` while preserving added docs/notes."""
        ns = make_namespace(owner_id, site)
        res = self.text.get(where={"site": ns}, include=["metadatas"])
        web_ids = [
            cid for cid, meta in zip(res.get("ids", []), res.get("metadatas", []))
            if (meta or {}).get("source_type", "web") == "web"
        ]
        if web_ids:
            for i in range(0, len(web_ids), 256):
                self.text.delete(ids=web_ids[i:i + 256])

        web_img_ids = []
        offset = None
        while True:
            points, offset = self.qdrant.scroll(
                IMAGES, scroll_filter=self._site_filter(ns), limit=256, offset=offset)
            for p in points:
                if (p.payload or {}).get("source_type", "web") == "web":
                    web_img_ids.append(p.id)
            if offset is None:
                break
        if web_img_ids:
            self.qdrant.delete(IMAGES, points_selector=models.PointIdsList(points=web_img_ids))

    def add_chunks(self, site, chunks, owner_id=None):
        ns = make_namespace(owner_id, site)
        unique = {hashlib.sha1(f"{ns}|{c['text']}".encode()).hexdigest(): c for c in chunks}
        ids = list(unique)
        for i in range(0, len(ids), 64):
            batch = ids[i:i + 64]
            texts = [unique[k]["text"] for k in batch]
            self.text.upsert(
                ids=batch, documents=texts,
                embeddings=embeddings.embed_texts(
                    [f"{unique[k]['title']}\n{unique[k]['text']}" for k in batch]),
                metadatas=[{
                    "site": ns,
                    "owner_id": owner_id or "",
                    "kb_name": site,
                    "url": unique[k]["url"],
                    "title": unique[k]["title"],
                    "source_type": unique[k].get("source_type", "web"),
                } for k in batch])
        return len(ids)

    def add_images(self, site, images, owner_id=None):
        ns = make_namespace(owner_id, site)
        for i in range(0, len(images), 16):
            batch = images[i:i + 16]
            clip = embeddings.embed_images([im["path"] for im in batch])
            captions = embeddings.embed_texts(
                [f"{im['caption']} | {im['page_title']}" for im in batch])
            self.qdrant.upsert(IMAGES, points=[
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ns}|{im['hash']}")),
                    vector={"clip": c, "caption": t},
                    payload={
                        "site": ns,
                        "owner_id": owner_id or "",
                        "kb_name": site,
                        "path": im["path"],
                        "url": im["url"],
                        "caption": im["caption"],
                        "page": im["page"],
                        "page_title": im["page_title"],
                        "source_type": im.get("source_type", "web"),
                    })
                for im, c, t in zip(batch, clip, captions)])

    @staticmethod
    def _rows(ids, documents, metadatas):
        return [{"id": i, "text": d, "url": m["url"], "title": m["title"]}
                for i, d, m in zip(ids, documents, metadatas)]

    def search_text(self, site, query, k=config.TOP_K_TEXT, owner_id=None):
        ns = make_namespace(owner_id, site)
        fetch_n = max(k * 5, 20)
        r = self.text.query(
            query_embeddings=embeddings.embed_texts([query]),
            n_results=fetch_n,
            where={"site": ns},
            include=["documents", "metadatas", "distances"],
        )
        ids = r["ids"][0]
        docs = r["documents"][0]
        metas = r["metadatas"][0]
        dists = r.get("distances", [[]])[0] or [0.5] * len(ids)

        q_kw = _expanded_keywords(query)
        by_id = {}
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            by_id[cid] = (cid, doc, meta, dist)

        if q_kw:
            all_site = self.text.get(where={"site": ns}, include=["documents", "metadatas"])
            lexical_hits = []
            for cid, doc, meta in zip(all_site["ids"], all_site["documents"], all_site["metadatas"]):
                if cid in by_id:
                    continue
                combined_kw = _tokens(f"{meta.get('title', '')} {meta.get('url', '')} {doc}")
                hits = len(q_kw & combined_kw)
                if hits >= min(2, len(q_kw)):
                    lexical_hits.append((hits / len(q_kw), cid, doc, meta))
            lexical_hits.sort(key=lambda x: x[0], reverse=True)
            for _, cid, doc, meta in lexical_hits[:8]:
                by_id[cid] = (cid, doc, meta, 0.55)

        candidates = []
        for cid, doc, meta, dist in by_id.values():
            title_url_kw = _tokens(f"{meta.get('title', '')} {meta.get('url', '')}")
            doc_kw = _tokens(doc)
            if q_kw:
                text_overlap = len(q_kw & doc_kw) / len(q_kw)
                head_overlap = len(q_kw & title_url_kw) / len(q_kw)
            else:
                text_overlap = head_overlap = 0.0
            score = (1.0 - dist) + 0.45 * text_overlap + 0.30 * head_overlap
            candidates.append([score, dist, {"id": cid, "text": doc, "url": meta["url"], "title": meta["title"]}])

        candidates.sort(key=lambda x: x[0], reverse=True)
        if candidates:
            top_url = candidates[0][2]["url"]
            for item in candidates[1:]:
                if item[2]["url"] == top_url and (not q_kw or (_tokens(item[2]["text"]) & q_kw)):
                    item[0] += 0.04
            candidates.sort(key=lambda x: x[0], reverse=True)

        selected, selected_tokens, per_url, covered_kw = [], [], {}, set()
        remaining = list(candidates)
        while remaining and len(selected) < k:
            if covered_kw and q_kw - covered_kw:
                uncovered = q_kw - covered_kw
                remaining.sort(
                    key=lambda x: x[0] + 0.18 * (len(uncovered & _tokens(f"{x[2]['title']} {x[2]['text']}")) / len(uncovered)),
                    reverse=True,
                )
            score, dist, row = remaining.pop(0)
            if len(selected) >= 2 and dist > 0.78:
                continue
            max_per_url = 3 if row["url"].startswith(("file://", "note://")) else 2
            if per_url.get(row["url"], 0) >= max_per_url:
                continue
            words = _tokens(row["text"])
            is_dup = False
            for prev in selected_tokens:
                union = len(words | prev)
                if union and (len(words & prev) / union) > 0.65:
                    is_dup = True
                    break
            if is_dup:
                continue
            selected.append(row)
            selected_tokens.append(words)
            covered_kw.update(q_kw & _tokens(f"{row['title']} {row['url']} {row['text']}"))
            per_url[row["url"]] = per_url.get(row["url"], 0) + 1
        return selected

    def get_chunks(self, ids):
        if not ids:
            return []
        r = self.text.get(ids=ids)
        return self._rows(r["ids"], r["documents"], r["metadatas"])

    def search_images(self, site, query, k=config.IMAGE_CANDIDATES, exclude=(), owner_id=None):
        """Merge visual (CLIP), caption semantic, and own-caption keyword rankings."""
        ns = make_namespace(owner_id, site)
        scores, payloads = {}, {}
        q_words = _keywords(query)
        wants_clients = bool(q_words & {"client", "clients", "partner", "partners", "logo", "logos"})

        for using, vector, weight in (
            ("clip", embeddings.embed_image_query(query), 0.85),
            ("caption", embeddings.embed_texts([query])[0], 1.25),
        ):
            points = self.qdrant.query_points(
                IMAGES, query=vector, using=using, limit=max(k * 5, 20) + len(exclude),
                query_filter=self._site_filter(ns)).points
            for rank, point in enumerate(points):
                pid = str(point.id)
                if pid in exclude:
                    continue
                payload = point.payload
                if not Path(payload.get("path", "")).exists():
                    continue
                scores[pid] = scores.get(pid, 0.0) + weight / (45 + rank)
                payloads[pid] = payload

        for pid, payload in payloads.items():
            own_cap = payload.get("caption", "").lower()
            cap_words = _tokens(own_cap)
            if q_words:
                overlap = len(q_words & cap_words) / len(q_words)
                scores[pid] += 0.06 * overlap
            if not wants_clients and "cogito clients" in own_cap:
                scores[pid] -= 0.06

        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [{"id": i, **payloads[i]} for i in best]

    def get_images(self, ids):
        if not ids:
            return []
        return [{"id": str(p.id), **p.payload}
                for p in self.qdrant.retrieve(IMAGES, ids=list(ids))]

    def site_stats(self, site, owner_id=None):
        ns = make_namespace(owner_id, site)
        text_count = len(self.text.get(where={"site": ns}, include=[])["ids"])
        image_count = self.qdrant.count(IMAGES, count_filter=self._site_filter(ns)).count
        return {"chunks": text_count, "images": image_count}

    def sites(self, owner_id=None):
        found = set()
        for m in self.text.get(include=["metadatas"])["metadatas"]:
            site_ns = m.get("site", "")
            row_owner, kb_name = split_namespace(site_ns)
            if owner_id is not None:
                if row_owner == owner_id:
                    found.add(kb_name)
            elif not row_owner:
                found.add(kb_name)

        offset = None
        while True:
            points, offset = self.qdrant.scroll(IMAGES, limit=256, offset=offset)
            for p in points:
                site_ns = (p.payload or {}).get("site", "")
                row_owner, kb_name = split_namespace(site_ns)
                if owner_id is not None:
                    if row_owner == owner_id:
                        found.add(kb_name)
                elif not row_owner:
                    found.add(kb_name)
            if offset is None:
                return sorted(found)

    def user_owns_image_filename(self, owner_id: str, filename: str) -> bool:
        """Verify that an image file belongs to at least one of the user's indexed KBs."""
        offset = None
        prefix = f"{owner_id}::"
        while True:
            points, offset = self.qdrant.scroll(IMAGES, limit=256, offset=offset)
            for p in points:
                payload = p.payload or {}
                if payload.get("site", "").startswith(prefix) and Path(payload.get("path", "")).name == filename:
                    return True
            if offset is None:
                return False
