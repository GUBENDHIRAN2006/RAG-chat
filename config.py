"""All settings in one place."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = Path(os.getenv("RAG_DATA_DIR", BASE_DIR / "data"))
IMAGE_DIR = DATA_DIR / "images"
CHROMA_DIR = DATA_DIR / "chroma"   # text vectors
QDRANT_DIR = DATA_DIR / "qdrant"   # image vectors

# Embedding models (run locally, downloaded on first use)
TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # 384 dimensions
CLIP_MODEL = "sentence-transformers/clip-ViT-B-32"      # 512 dimensions
TEXT_DIM = 384
CLIP_DIM = 512

# Free Groq models
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "openai/gpt-oss-20b")   # understands the question
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "openai/gpt-oss-120b")  # writes the answer

# Scraping
MAX_PAGES = 80
REQUEST_DELAY = 0.1          # seconds between pages, polite yet responsive
MIN_IMAGE_SIDE = 100         # skip icons and tracking pixels
MAX_IMAGE_BYTES = 8_000_000
USER_AGENT = "WebsiteRAGBot/1.0 (educational project)"

# Retrieval & Token Optimization
CHUNK_SIZE = 950             # keeps full tables and sections intact
CHUNK_OVERLAP = 120
TOP_K_TEXT = 3
MAX_CONTEXT_CHARS = 2600     # source character budget sent to Answer LLM
IMAGE_CANDIDATES = 5
HISTORY_TURNS = 25           # compact memory across the entire chat
RECENT_FULL_TURNS = 2        # detailed recent turns for immediate follow-ups
