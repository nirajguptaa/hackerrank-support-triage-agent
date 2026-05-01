"""
responder.py — Generates grounded responses from retrieved corpus chunks.
No LLM needed; extracts and synthesises relevant paragraphs from docs.
"""
import re
from typing import List, Dict, Tuple


MAX_DOC_CHARS = 800    # chars considered per doc during extraction
MAX_RESPONSE_WORDS = 300   # hard word cap on final response


def _extract_best_paragraph(text: str, query_terms: List[str],
                             max_chars: int = MAX_DOC_CHARS) -> str:
    """
    Return the single highest-scoring substantive paragraph from text.
    Skips heading-only lines (start with #) and paragraphs under 20 words.
    Falls back to the first substantive paragraph if nothing scores.
    """
    query_terms_lower = [t.lower() for t in query_terms if len(t) > 2]
    raw_paragraphs = re.split(r"\n{2,}", text)

    # Filter to substantive paragraphs only (not headings, not stubs)
    paragraphs = []
    for p in raw_paragraphs:
        p = p.strip()
        # Skip pure markdown headings or very short blurbs
        if not p or p.startswith("#") or len(p.split()) < 20:
            continue
        paragraphs.append(p)

    if not paragraphs:
        # Last resort: first non-empty block regardless of length
        for p in raw_paragraphs:
            p = p.strip()
            if p and not p.startswith("#"):
                return p[:max_chars]
        return text[:max_chars].strip()

    best_score, best_para = -1, paragraphs[0]
    for para in paragraphs:
        para_lower = para.lower()
        hits = sum(1 for t in query_terms_lower if t in para_lower)
        # require at least one keyword match to be considered relevant
        if hits > best_score and hits > 0:
            best_score, best_para = hits, para

    # If no meaningful match found, return empty so caller can escalate
    if best_score <= 0:
        return ""

    return best_para[:max_chars].strip()


def _query_terms(issue: str, subject: str) -> List[str]:
    """Simple tokenisation for keyword matching."""
    combined = (issue + " " + subject).lower()
    tokens = re.findall(r"\b\w{3,}\b", combined)
    # Remove very common stop words
    stops = {"the", "and", "for", "with", "that", "this", "from", "are",
              "can", "you", "our", "have", "not", "but", "all", "your",
              "has", "was", "been", "will", "how", "please", "help", "need",
              "want", "get", "use", "used", "about", "what", "when", "where"}
    return [t for t in tokens if t not in stops]


def build_response(
    issue: str,
    subject: str,
    top_results: List[Tuple[Dict, float]],
    request_type: str,
    is_invalid: bool = False,
) -> str:
    """
    Synthesise a corpus-grounded response from the top-1 retrieved document.
    Strictly word-capped at MAX_RESPONSE_WORDS.
    """
    if is_invalid:
        return (
            "I'm sorry, but this request is outside the scope of what I can assist with. "
            "I'm a support agent for HackerRank, Claude, and Visa. "
            "Please reach out to the appropriate service for help with your query."
        )

    if not top_results:
        return (
            "I was unable to find relevant information in the support corpus for your query. "
            "Please contact the support team directly for further assistance."
        )

    # Use only the top-1 document to keep the response focused
    doc, score = top_results[0]
    terms = _query_terms(issue, subject)
    section = _extract_best_paragraph(doc["text"], terms)

    # Filter out useless metadata paragraphs (e.g., "Last updated")
    if section and "last updated" in section.lower():
        return (
            "Based on the available support documentation, I was unable to find "
            "a precise answer for your query. Please contact our support team directly."
        )

    if not section:
        return (
            "Based on the available support documentation, I was unable to find "
            "a precise answer for your query. Please contact our support team directly."
        )

    # Clean section (remove newlines and extra spaces)
    section = " ".join(section.replace("\n", " ").split())

    # Additional guard: if cleaned section still looks non-informative, avoid replying
    if len(section.split()) < 15:
        return (
            "Based on the available support documentation, I was unable to find "
            "a precise answer for your query. Please contact our support team directly."
        )

    # Focused grounded response (no title noise)
    response = f"Based on support documentation: {section}"

    # Enforce word cap
    words = response.split()
    if len(words) > MAX_RESPONSE_WORDS:
        response = " ".join(words[:MAX_RESPONSE_WORDS])

    return response


def build_justification(
    issue: str,
    company: str,
    product_area: str,
    request_type: str,
    top_results: List[Tuple[Dict, float]],
    escalated: bool,
    escalation_reason: str,
) -> str:
    """Build a specific, data-driven justification."""
    top_score = top_results[0][1] if top_results else 0.0
    top_source = top_results[0][0]["source"] if top_results else "N/A"
    top_title = top_results[0][0]["title"] if top_results else "N/A"

    if escalated:
        return (
            f"[{request_type}] {escalation_reason} "
            f"| retrieval_score={top_score:.3f} | best_doc='{top_title}' "
            f"| company={company} | product_area={product_area}"
        )

    return (
        f"[{request_type}] Replied based on corpus match. "
        f"retrieval_score={top_score:.3f} | doc='{top_title}' "
        f"| company={company} | product_area={product_area} "
        f"| no escalation triggers detected"
    )