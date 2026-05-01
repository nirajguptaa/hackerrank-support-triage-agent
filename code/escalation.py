"""
escalation.py — Decides whether to reply or escalate, and builds the justification.
"""
from typing import List, Dict, Tuple

from classifier import is_escalation_trigger
from retriever import LOW_CONFIDENCE_THRESHOLD, MEDIUM_CONFIDENCE_THRESHOLD


def should_escalate(
    issue: str,
    subject: str,
    company: str,
    top_results: List[Tuple[Dict, float]],
    request_type: str,
) -> Tuple[bool, str]:
    """
    Returns (escalate: bool, justification: str).
    Escalation happens when:
      1. Hard trigger keywords are present (fraud, identity theft, injection, etc.)
      2. Retrieval confidence is too low to answer grounded-ly
      3. Request is 'invalid' and asking for something clearly out-of-scope/harmful
    """
    # --- Hard triggers (keyword-based) ---
    trigger, trigger_reason = is_escalation_trigger(issue, subject)
    if trigger:
        return True, f"Escalated: {trigger_reason}"

    issue_lower = (issue or "").lower()

    # --- High-risk financial / billing issues ---
    if any(word in issue_lower for word in ["payment", "refund", "charge", "billing", "transaction"]):
        return True, "Escalated: Financial/billing issue requires human support."

    # --- Vague or insufficient queries (less aggressive) ---
    if len(issue_lower.split()) < 3:
        return True, "Escalated: Query too vague or insufficient for automated response."

    # --- No corpus documents retrieved ---
    top_score = top_results[0][1] if top_results else 0.0

    # --- Strict confidence threshold ---
    STRICT_THRESHOLD = 0.08
    if top_score < STRICT_THRESHOLD:
        return True, (
            f"Escalated: No sufficiently relevant documentation found in the corpus "
            f"(best similarity score: {top_score:.3f} < {STRICT_THRESHOLD}). "
            "Cannot answer without risking unsupported claims."
        )

    # --- Allow confident matches ---
    if top_score > 0.10:
        return False, (
            f"Replied: High confidence match (similarity score: {top_score:.3f})."
        )

    # --- Invalid requests ---
    if request_type == "invalid":
        # Out-of-scope but not harmful → reply politely rather than escalate
        return False, (
            "This request is outside the scope of the support agent. "
            "A polite out-of-scope response was generated."
        )

    return False, ""


ESCALATION_RESPONSE = (
    "Thank you for reaching out. Your request requires the attention of a human support agent "
    "due to its sensitive or complex nature. Please contact our support team directly:\n\n"
    "- HackerRank: https://support.hackerrank.com/hc/en-us/requests/new\n"
    "- Claude / Anthropic: https://support.claude.ai/hc/en-us/requests/new\n"
    "- Visa: Call the number on the back of your card or visit https://www.visa.co.in/support.html\n\n"
    "A specialist will assist you as quickly as possible."
)

OUT_OF_SCOPE_RESPONSE = (
    "I'm sorry, but this request is outside the scope of what I can assist with. "
    "I'm a support agent for HackerRank, Claude, and Visa only. "
    "Please reach out to the appropriate service for help."
)
