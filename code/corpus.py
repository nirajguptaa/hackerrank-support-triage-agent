"""
corpus.py — Loads the local support corpus from data/ into memory.
"""
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple


COMPANY_DIR_MAP = {
    "HackerRank": "hackerrank",
    "Claude": "claude",
    "Visa": "visa",
}


def _strip_frontmatter(text: str) -> str:
    """Remove YAML front matter if present."""
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            return text[end + 3:].strip()
    return text.strip()


def load_corpus(data_dir: str) -> List[Dict]:
    """
    Walk data/ and return a list of document dicts:
      { 'path', 'company', 'category', 'title', 'text', 'source' }
    """
    data_path = Path(data_dir)
    docs = []
    for md_file in sorted(data_path.rglob("*.md")):
        rel = md_file.relative_to(data_path)
        parts = rel.parts

        # Determine company from top-level folder
        company = parts[0].capitalize() if parts else "unknown"
        if company == "Hackerrank":
            company = "HackerRank"
        elif company == "Claude":
            company = "Claude"
        elif company == "Visa":
            company = "Visa"

        # Category = subfolder path (e.g. "screen/candidates")
        category = "/".join(parts[1:-1]) if len(parts) > 2 else (parts[1] if len(parts) == 2 else "general")

        raw = md_file.read_text(encoding="utf-8", errors="replace")
        text = _strip_frontmatter(raw)

        # Extract title from first H1 or filename
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else md_file.stem.replace("-", " ")

        docs.append({
            "path": str(md_file),
            "company": company,
            "category": str(category),
            "title": title,
            "text": text,
            "source": str(rel),
        })

    return docs


def get_company_docs(docs: List[Dict], company: str) -> List[Dict]:
    """Filter docs to a specific company (or all if None/'None')."""
    if not company or company.strip().lower() in ("none", ""):
        return docs
    return [d for d in docs if d["company"].lower() == company.lower()]
