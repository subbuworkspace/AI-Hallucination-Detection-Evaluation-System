import re

def split_sentences(text: str) -> list[str]:
    """Small dependency-free sentence splitter; suitable for a starter baseline."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]
