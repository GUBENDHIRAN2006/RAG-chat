"""Crawl one website and collect clean text from every important section plus images."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time
from collections import deque
from urllib.parse import parse_qsl, urlencode, urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from PIL import Image

import config

SKIP_EXTENSIONS = (
    ".pdf", ".zip", ".rar", ".7z", ".tar", ".gz",
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".bmp", ".tiff",
    ".mp4", ".mp3", ".wav", ".avi", ".mov", ".webm",
    ".css", ".js", ".mjs", ".map", ".xml", ".json",
    ".woff", ".woff2", ".ttf", ".eot", ".otf",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
)
INDEX_FILES = (
    "/index.html", "/index.htm", "/index.php", "/index.phtml",
    "/index.jsp", "/index.asp", "/index.aspx", "/default.aspx", "/default.asp",
)
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "mc_cid", "mc_eid",
}
SKIP_IMAGE_WORDS = ("logo", "icon", "sprite", "favicon", "spinner", "loader")
FORM_NOISE_PATTERNS = (
    "Leave this field empty",
    "Your message has been sent. Thank you!",
    "Your subscription request has been sent. Thank you!",
)
BUTTON_NOISE = {"loading", "previous", "next", "submit", "send message", "close", "×"}
BLOCK_TAGS = (
    "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br",
    "section", "article", "header", "footer", "aside", "nav",
    "dt", "dd", "address", "blockquote", "figcaption", "summary", "details",
)
_BS_PARSER = "lxml"
try:
    import lxml  # noqa: F401
except ImportError:
    _BS_PARSER = "html.parser"


def _soup(html):
    return BeautifulSoup(html, _BS_PARSER)


def normalize_url(url):
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    url = urldefrag(url)[0]
    parsed = urlparse(url)
    path = parsed.path or "/"
    filtered_q = [
        (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in TRACKING_PARAMS
    ]
    query = f"?{urlencode(filtered_q)}" if filtered_q else ""
    if not query:
        lower_path = path.lower()
        for suffix in INDEX_FILES:
            if lower_path.endswith(suffix):
                path = path[:-len(suffix)] or "/"
                break
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}{query}"


def site_key(url):
    """example.com and www.example.com count as the same site."""
    return urlparse(url).netloc.lower().removeprefix("www.")


def _robots(session, start_url):
    parser = RobotFileParser()
    lines = []
    try:
        r = session.get(urljoin(start_url, "/robots.txt"), timeout=10)
        if r.status_code == 200:
            lines = r.text.splitlines()
        parser.parse(lines)
    except requests.RequestException:
        parser.parse([])
    return parser, lines


def _discover_sitemap_urls(session, start_url, site, robots_lines, limit=250):
    """Collect candidate page URLs from robots.txt Sitemap directives and /sitemap.xml."""
    sitemaps = []
    for line in robots_lines:
        if line.lower().startswith("sitemap:"):
            sm = line.split(":", 1)[1].strip()
            if sm:
                sitemaps.append(sm)
    for default_sm in ("/sitemap.xml", "/sitemap_index.xml"):
        cand = urljoin(start_url, default_sm)
        if cand not in sitemaps:
            sitemaps.append(cand)

    discovered, seen_sm = [], set()
    sm_queue = deque(sitemaps[:5])
    while sm_queue and len(discovered) < limit and len(seen_sm) < 8:
        sm_url = sm_queue.popleft()
        if sm_url in seen_sm:
            continue
        seen_sm.add(sm_url)
        try:
            r = session.get(sm_url, timeout=10)
            if r.status_code != 200 or "<loc" not in r.text.lower():
                continue
            locs = re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", r.text, flags=re.I)
            is_index = "<sitemapindex" in r.text.lower()
            for loc in locs:
                loc = loc.strip()
                if is_index and loc.lower().endswith(".xml"):
                    if loc not in seen_sm:
                        sm_queue.append(loc)
                else:
                    norm = normalize_url(loc)
                    parsed = urlparse(norm)
                    if (parsed.scheme in ("http", "https")
                            and site_key(norm) == site
                            and not parsed.path.lower().endswith(SKIP_EXTENSIONS)):
                        discovered.append(norm)
                        if len(discovered) >= limit:
                            break
        except requests.RequestException:
            continue
    return list(dict.fromkeys(discovered))


def _decode_html(response):
    """Decode HTML/PHP responses accurately, avoiding ISO-8859-1 mojibake."""
    raw = response.content
    head = raw[:4096].decode("ascii", errors="ignore")
    m = re.search(r'<meta[^>]+charset=["\']?([a-zA-Z0-9_-]+)', head, re.I)
    if m:
        try:
            return raw.decode(m.group(1), errors="replace")
        except LookupError:
            pass
    if response.encoding and response.encoding.lower() not in ("iso-8859-1", "latin-1"):
        return response.text
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode(response.apparent_encoding or "utf-8", errors="replace")


def _is_html_response(response):
    """Accept HTML, XHTML, PHP-generated HTML, and HTML snippets served without strict MIME."""
    ct = (response.headers.get("content-type") or "").lower()
    if "text/html" in ct or "application/xhtml" in ct:
        return True
    if not ct or "text/plain" in ct or "application/x-httpd-php" in ct:
        sample = response.content[:2048].decode("ascii", errors="ignore").lower()
        return any(tok in sample for tok in ("<!doctype", "<html", "<head", "<body", "<main", "<section", "<div", "<p>"))
    return False


class _Browser:
    """Optional headless browser for JS-heavy and scroll-triggered websites."""

    def __init__(self):
        from playwright.sync_api import sync_playwright
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch()
        self._page = self._browser.new_page(user_agent=config.USER_AGENT)

    def _auto_scroll_and_expand(self):
        try:
            self._page.evaluate("""async () => {
                document.querySelectorAll('details').forEach(d => { d.open = true; });
                const step = Math.max(window.innerHeight || 800, 500);
                let y = 0;
                for (let i = 0; i < 20; i++) {
                    const maxScroll = Math.max(
                        document.body ? document.body.scrollHeight : 0,
                        document.documentElement ? document.documentElement.scrollHeight : 0
                    );
                    if (y >= maxScroll) break;
                    y += step;
                    window.scrollTo(0, y);
                    await new Promise(r => setTimeout(r, 200));
                }
                window.scrollTo(0, 0);
            }""")
            self._page.wait_for_load_state("networkidle", timeout=3000)
        except Exception:
            pass

    def get(self, url):
        response = self._page.goto(url, timeout=30000, wait_until="domcontentloaded")
        if response is None or response.status >= 400:
            return None, url
        try:
            self._page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:
            pass
        self._auto_scroll_and_expand()
        return self._page.content(), normalize_url(self._page.url)

    def close(self):
        self._browser.close()
        self._pw.stop()


def _best_src(img):
    srcset = img.get("srcset") or img.get("data-srcset")
    if not srcset:
        pic = img.find_parent("picture")
        if pic:
            source = pic.find("source", srcset=True)
            if source:
                srcset = source.get("srcset")
    if srcset:
        options = []
        for part in srcset.split(","):
            bits = part.strip().split()
            if bits:
                raw_size = bits[1][:-1] if len(bits) > 1 else "1"
                try:
                    options.append((float(raw_size), bits[0]))
                except ValueError:
                    options.append((1.0, bits[0]))
        if options and not max(options)[1].startswith("data:"):
            return max(options)[1]
    for attr in ("data-src", "data-lazy-src", "data-original", "data-url", "src"):
        value = img.get(attr)
        if value and not value.startswith("data:"):
            return value
    return None


def _filename_hint(url):
    name = urlparse(url).path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if re.match(r"^(thumb|main|img|image|photo|pic|maxresdefault)[_-]?\d*", name.lower()):
        return ""
    words = re.sub(r"[-_]+", " ", name).strip()
    words = re.sub(r"\b\d+\b", "", words).strip()
    return words if len(words) >= 4 else ""


def _image_caption(img, img_url, page_title):
    parts = [img.get("alt", ""), img.get("title", "")]
    figure = img.find_parent("figure")
    if figure:
        fc = figure.find("figcaption")
        if fc:
            parts.append(fc.get_text(" ", strip=True))
    card = img.find_parent(class_=re.compile(r"portfolio-item|card|service|project|gallery|product|team", re.I))
    if card:
        for attr in ("data-service", "data-category", "data-title"):
            if card.get(attr):
                parts.append(card.get(attr))
        card_heading = card.find(["h1", "h2", "h3", "h4", "h5", "h6"])
        if card_heading:
            parts.append(card_heading.get_text(" ", strip=True))
        card_txt = " ".join(card.get_text(" ", strip=True).split())
        if card_txt and len(card_txt) <= 120:
            parts.append(card_txt)
    heading = img.find_previous(["h1", "h2", "h3", "h4"])
    if heading:
        parts.append(heading.get_text(" ", strip=True))
    hint = _filename_hint(img_url)
    if hint:
        parts.append(hint)
    deduped = list(dict.fromkeys(p.strip() for p in parts if p and p.strip()))
    return " | ".join(deduped)[:240] or page_title


def _extract_images(root, base_url, page_title):
    images, seen_urls = [], set()
    for img in root.find_all("img"):
        src = _best_src(img)
        if not src:
            continue
        img_url = urljoin(base_url, src)
        if img_url in seen_urls or img_url.startswith("data:"):
            continue
        seen_urls.add(img_url)
        images.append({"url": img_url, "caption": _image_caption(img, img_url, page_title)})

    # Also capture CSS background-image banners/cards
    for el in root.find_all(style=True):
        style = el.get("style", "")
        for match in re.findall(r'background-image\s*:\s*url\((["\']?)([^)"\']+)\1\)', style, re.I):
            src = match[1].strip()
            if not src or src.startswith("data:"):
                continue
            img_url = urljoin(base_url, src)
            if img_url in seen_urls:
                continue
            seen_urls.add(img_url)
            hint = _filename_hint(img_url)
            txt = " ".join(el.get_text(" ", strip=True).split())[:120]
            caption = " | ".join(p for p in (txt, hint, page_title) if p)[:240]
            images.append({"url": img_url, "caption": caption})
    return images


def _extract_links(soup, base_url):
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("http://", "https://", "/", ".", "?")):
            links.append(normalize_url(urljoin(base_url, href)))
    for area in soup.find_all("area", href=True):
        links.append(normalize_url(urljoin(base_url, area["href"].strip())))
    for frame in soup.find_all(["iframe", "frame"], src=True):
        src = frame["src"].strip()
        if src and not src.startswith("javascript:"):
            links.append(normalize_url(urljoin(base_url, src)))
    for attr in ("data-href", "data-url"):
        for tag in soup.find_all(attrs={attr: True}):
            val = tag.get(attr, "").strip()
            if val and not val.startswith(("javascript:", "mailto:", "tel:", "#")):
                links.append(normalize_url(urljoin(base_url, val)))
    for tag in soup.find_all(onclick=True):
        m = re.search(r"(?:location\.href|window\.location|window\.open)\s*=?\s*\(?\s*['\"]([^'\"]+)['\"]", tag["onclick"])
        if m:
            links.append(normalize_url(urljoin(base_url, m.group(1))))
    for meta in soup.find_all("meta", attrs={"http-equiv": re.compile(r"^refresh$", re.I)}):
        content = meta.get("content", "")
        m = re.search(r"url\s*=\s*['\"]?([^'\"\s;]+)", content, re.I)
        if m:
            links.append(normalize_url(urljoin(base_url, m.group(1))))
    return list(dict.fromkeys(links))


def _extract_contacts(root):
    """Capture explicit phone numbers & emails hidden inside tel:/mailto: links."""
    contacts = []
    for a in root.find_all("a", href=True):
        href = a["href"].strip()
        txt = " ".join(a.get_text(" ", strip=True).split())
        if href.lower().startswith("tel:"):
            phone = href[4:].strip()
            if phone and phone not in txt:
                contacts.append(f"Phone: {phone}" + (f" ({txt})" if txt else ""))
        elif href.lower().startswith("mailto:"):
            email = href[7:].split("?", 1)[0].strip()
            if email and email not in txt:
                contacts.append(f"Email: {email}" + (f" ({txt})" if txt else ""))
    return list(dict.fromkeys(contacts))


def _flatten_jsonld(obj, out):
    if isinstance(obj, list):
        for item in obj:
            _flatten_jsonld(item, out)
        return
    if not isinstance(obj, dict):
        return
    # FAQPage support
    if obj.get("@type") == "Question" and obj.get("name"):
        ans = obj.get("acceptedAnswer")
        ans_txt = ans.get("text", "") if isinstance(ans, dict) else ""
        if ans_txt:
            out.append(f"FAQ: {obj['name']} — {ans_txt}")
    for key in ("name", "description", "telephone", "email", "priceRange", "openingHours"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            out.append(f"{key}: {' '.join(val.split())}")
        elif isinstance(val, list):
            joined = ", ".join(str(v).strip() for v in val if v)
            if joined:
                out.append(f"{key}: {joined}")
    addr = obj.get("address")
    if isinstance(addr, dict):
        parts = [addr.get(k, "") for k in ("streetAddress", "addressLocality", "addressRegion", "postalCode", "addressCountry")]
        joined = ", ".join(str(p).strip() for p in parts if p)
        if joined:
            out.append(f"address: {joined}")
    elif isinstance(addr, str) and addr.strip():
        out.append(f"address: {addr.strip()}")
    for k, v in obj.items():
        if k not in ("address", "acceptedAnswer") and isinstance(v, (dict, list)):
            _flatten_jsonld(v, out)


def _extract_jsonld_and_meta(soup):
    lines = []
    for name in ("description", "keywords"):
        tag = soup.find("meta", attrs={"name": re.compile(f"^{name}$", re.I)})
        if tag and tag.get("content"):
            lines.append(" ".join(tag["content"].split()))
    for prop in ("og:description",):
        tag = soup.find("meta", attrs={"property": prop})
        if tag and tag.get("content"):
            val = " ".join(tag["content"].split())
            if val not in lines:
                lines.append(val)
    for script in soup.find_all("script", attrs={"type": re.compile(r"ld\+json", re.I)}):
        raw = (script.string or script.get_text() or "").strip()
        if not raw:
            continue
        try:
            _flatten_jsonld(json.loads(raw), lines)
        except Exception:
            continue
    return "\n".join(dict.fromkeys(line for line in lines if line))


def _clean_text(root):
    if root is None:
        return ""
    for table in root.find_all("table"):
        for tr in table.find_all("tr"):
            cells = [" ".join(c.get_text(" ", strip=True).split())
                     for c in tr.find_all(["th", "td"])]
            cells = [c for c in cells if c]
            if cells:
                tr.replace_with(f"\n{' | '.join(cells)}\n")

    for tag in root.find_all(list(BLOCK_TAGS)):
        tag.insert_before("\n")
        tag.insert_after("\n")

    lines = [" ".join(line.split()) for line in root.get_text(" ").split("\n")]
    cleaned = []
    seen_recent = set()
    for line in lines:
        if not line:
            continue
        if any(pat in line for pat in FORM_NOISE_PATTERNS):
            continue
        if line.lower() in BUTTON_NOISE:
            continue
        if line in seen_recent and len(line) > 30:
            continue
        seen_recent.add(line)
        cleaned.append(line)
    return "\n".join(cleaned)


def parse_page_sections(html, url):
    """Extract all important regions of a page: main, header/nav, aside, footer, metadata."""
    soup = _soup(html)
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    links = _extract_links(soup, url)
    meta_text = _extract_jsonld_and_meta(soup)

    for noscript in soup.find_all("noscript"):
        noscript.unwrap()
    for tag in soup(["script", "style", "svg", "template", "iframe", "frame",
                     "input", "select", "textarea"]):
        tag.decompose()

    # Extract all images across the entire body (header, main, sections, aside, footer)
    search_root = soup.body or soup
    images = _extract_images(search_root, url, title)
    contacts = _extract_contacts(search_root)

    header_parts, aside_parts, footer_parts = [], [], []
    # Extract header & top-level nav blocks before pulling main body content
    for hdr in list(search_root.find_all("header")):
        txt = _clean_text(hdr)
        if txt:
            header_parts.append(txt)
        hdr.decompose()
    for nav in list(search_root.find_all("nav")):
        txt = _clean_text(nav)
        if txt:
            header_parts.append(txt)
        nav.decompose()
    for aside in list(search_root.find_all("aside")):
        txt = _clean_text(aside)
        if txt:
            aside_parts.append(txt)
        aside.decompose()
    for footer in list(search_root.find_all("footer")):
        txt = _clean_text(footer)
        if txt:
            footer_parts.append(txt)
        footer.decompose()

    main_text = _clean_text(search_root)
    if contacts:
        contact_block = "\n".join(contacts)
        main_text = f"{main_text}\n{contact_block}".strip() if main_text else contact_block

    return {
        "title": title,
        "links": links,
        "images": images,
        "main": main_text,
        "header": "\n".join(dict.fromkeys(header_parts)),
        "aside": "\n".join(dict.fromkeys(aside_parts)),
        "footer": "\n".join(dict.fromkeys(footer_parts)),
        "meta": meta_text,
    }


def _assemble_page_text(sections, include_header=True, include_aside=True,
                        include_footer=True, include_meta=True):
    blocks = []
    if sections["main"]:
        blocks.append(sections["main"])
    if include_header and sections["header"]:
        blocks.append(f"[Header & Navigation]\n{sections['header']}")
    if include_aside and sections["aside"]:
        blocks.append(f"[Sidebar]\n{sections['aside']}")
    if include_footer and sections["footer"]:
        blocks.append(f"[Footer]\n{sections['footer']}")
    if include_meta and sections["meta"]:
        blocks.append(f"[Page Summary]\n{sections['meta']}")
    return "\n\n".join(blocks)


def parse_page(html, url, include_footer=True, include_header=True):
    """Return (title, text, links, image_infos) for one HTML/PHP page."""
    sections = parse_page_sections(html, url)
    text = _assemble_page_text(
        sections,
        include_header=include_header,
        include_aside=True,
        include_footer=include_footer,
        include_meta=True,
    )
    return sections["title"], text, sections["links"], sections["images"]


def save_image_bytes(data, image_dir=None):
    """Validate, convert to JPEG, thumbnail, and save image bytes. Returns (path, hash) or None."""
    if not data or len(data) > config.MAX_IMAGE_BYTES:
        return None
    target_dir = Path(image_dir) if image_dir else config.IMAGE_DIR
    try:
        image = Image.open(io.BytesIO(data))
        if min(image.size) < config.MIN_IMAGE_SIDE:
            return None
        if image.mode in ("RGBA", "LA", "P"):
            rgba = image.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            image = bg
        else:
            image = image.convert("RGB")
        image.thumbnail((800, 800))
        digest = hashlib.sha1(data).hexdigest()
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"{digest}.jpg"
        image.save(path, "JPEG", quality=82)
        return str(path), digest
    except Exception:
        return None


def download_image(session, url, image_dir=None):
    """Download, validate and save an image. Returns (path, content_hash) or None."""
    try:
        with session.get(url, timeout=15, stream=True) as r:
            r.raise_for_status()
            data = r.raw.read(config.MAX_IMAGE_BYTES + 1, decode_content=True)
        return save_image_bytes(data, image_dir=image_dir)
    except Exception:
        return None


def _make_session(start_url):
    session = requests.Session()
    session.headers["User-Agent"] = config.USER_AGENT
    if urlparse(start_url).hostname in ("127.0.0.1", "localhost"):
        session.trust_env = False
    return session


def crawl(start_url, max_pages=config.MAX_PAGES, use_browser=False, progress=print, image_dir=None):
    """Breadth-first + sitemap crawl across HTML/PHP/dynamic pages. Returns (pages, images)."""
    start_url = normalize_url(start_url)
    site = site_key(start_url)
    session = _make_session(start_url)
    robots, robots_lines = _robots(session, start_url)
    browser = _Browser() if use_browser else None

    queue, seen = deque([start_url]), {start_url}
    for sm_url in _discover_sitemap_urls(session, start_url, site, robots_lines, limit=max_pages * 3):
        if sm_url not in seen:
            seen.add(sm_url)
            queue.append(sm_url)

    pages, images, tried_images, saved_by_hash = [], [], set(), {}
    seen_chrome = set()  # deduplicates repeated identical header/footer/aside/meta blocks

    def _keep_once(label, block):
        if not block:
            return False
        sig = hashlib.sha1(f"{label}|{block}".encode("utf-8")).hexdigest()
        if sig in seen_chrome:
            return False
        seen_chrome.add(sig)
        return True

    def _download_worker(img_url):
        local_sess = _make_session(start_url)
        try:
            return download_image(local_sess, img_url, image_dir=image_dir)
        finally:
            local_sess.close()

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            while queue and len(pages) < max_pages:
                url = queue.popleft()
                if not robots.can_fetch(config.USER_AGENT, url):
                    progress(f"Blocked by robots.txt: {url}")
                    continue
                try:
                    if browser:
                        html, final_url = browser.get(url)
                    else:
                        r = session.get(url, timeout=15)
                        r.raise_for_status()
                        html = _decode_html(r) if _is_html_response(r) else None
                        final_url = normalize_url(r.url)
                except Exception as error:
                    progress(f"Skipped {url}: {error}")
                    continue
                if html is None:
                    continue
                if not pages:
                    site = site_key(final_url)
                elif site_key(final_url) != site:
                    continue

                sections = parse_page_sections(html, final_url)
                text = _assemble_page_text(
                    sections,
                    include_header=_keep_once("header", sections["header"]),
                    include_aside=_keep_once("aside", sections["aside"]),
                    include_footer=_keep_once("footer", sections["footer"]),
                    include_meta=_keep_once("meta", sections["meta"]),
                )
                if not text and sections["title"]:
                    text = sections["title"]
                pages.append({"url": final_url, "title": sections["title"], "text": text})
                progress(f"[{len(pages)}/{max_pages}] {final_url}")

                candidates = []
                for info in sections["images"]:
                    name = urlparse(info["url"]).path.lower().rsplit("/", 1)[-1]
                    if info["url"] in tried_images or any(w in name for w in SKIP_IMAGE_WORDS):
                        continue
                    tried_images.add(info["url"])
                    candidates.append(info)

                if candidates:
                    results = list(pool.map(_download_worker, [c["url"] for c in candidates]))
                    for info, result in zip(candidates, results):
                        if not result:
                            continue
                        path, digest = result
                        if digest not in saved_by_hash:
                            entry = {**info, "path": path, "hash": digest,
                                     "page": final_url, "page_title": sections["title"]}
                            saved_by_hash[digest] = entry
                            images.append(entry)
                        elif len(info["caption"]) > len(saved_by_hash[digest]["caption"]):
                            saved_by_hash[digest]["caption"] = info["caption"]

                for link in sections["links"]:
                    parsed = urlparse(link)
                    if (link not in seen and parsed.scheme in ("http", "https")
                            and site_key(link) == site
                            and not parsed.path.lower().endswith(SKIP_EXTENSIONS)):
                        seen.add(link)
                        queue.append(link)
                time.sleep(config.REQUEST_DELAY)
    finally:
        session.close()
        if browser:
            browser.close()
    return pages, images


def crawl_single_page(url, use_browser=False, image_dir=None):
    """Fetch and parse a single URL/PHP/HTML page for appending to an existing knowledge base."""
    url = normalize_url(url)
    session = _make_session(url)
    browser = _Browser() if use_browser else None
    try:
        if browser:
            html, final_url = browser.get(url)
        else:
            r = session.get(url, timeout=15)
            r.raise_for_status()
            if not _is_html_response(r):
                raise ValueError("URL did not return an HTML/PHP web page.")
            html = _decode_html(r)
            final_url = normalize_url(r.url)
        if not html:
            raise ValueError("Could not read content from URL.")
        sections = parse_page_sections(html, final_url)
        text = _assemble_page_text(sections, True, True, True, True)
        images = []
        for info in sections["images"]:
            name = urlparse(info["url"]).path.lower().rsplit("/", 1)[-1]
            if any(w in name for w in SKIP_IMAGE_WORDS):
                continue
            res = download_image(session, info["url"], image_dir=image_dir)
            if res:
                path, digest = res
                images.append({**info, "path": path, "hash": digest,
                               "page": final_url, "page_title": sections["title"]})
        return {"url": final_url, "title": sections["title"], "text": text}, images
    finally:
        session.close()
        if browser:
            browser.close()
