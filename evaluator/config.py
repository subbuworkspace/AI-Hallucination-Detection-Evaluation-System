from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "20000"))
    max_answer_chars: int = int(os.getenv("MAX_ANSWER_CHARS", "8000"))

settings = Settings()

if not 0.0 <= settings.similarity_threshold <= 1.0:
    raise ValueError("SIMILARITY_THRESHOLD must be between 0 and 1.")
