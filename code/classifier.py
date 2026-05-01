"""
classifier.py — Rule-based + TF-IDF classification for intent, product_area,
and request_type.  No ML training; deterministic keyword rules + score signals.
"""
import re
from typing import List, Dict, Tuple, Optional

# ---------------------------------------------------------------------------
# Keyword banks
# ---------------------------------------------------------------------------

ESCALATION_KEYWORDS = [
    # Financial / fraud
    "fraud", "stolen", "unauthorized", "unauthorized transaction",
    "dispute", "chargeback", "refund", "money back", "stolen card",
    "lost card", "identity theft", "identity stolen", "scam",
    "phishing", "compromised", "hack", "hacked",
    # Billing
    "billing", "payment issue", "invoice", "overcharged", "double charged",
    # Account access
    "locked out", "can't log in", "cannot login", "account suspended",
    "account blocked", "restore my access", "account deleted",
    # Sensitive / legal
    "legal", "lawsuit", "gdpr", "data breach", "security vulnerability",
    "vulnerability", "zero day", "exploit",
    # Urgent
    "urgent cash", "emergency",
    # Out-of-scope harmful
    "delete all files", "rm -rf", "drop table",
]

FEATURE_REQUEST_KEYWORDS = [
    "feature request", "would be great if", "can you add", "please add",
    "suggestion", "suggest", "request a feature", "enhancement",
    "would like to see", "consider adding", "it would be nice",
    "roadmap", "upcoming feature",
]

BUG_KEYWORDS = [
    "not working", "broken", "error", "crash", "fails", "failed",
    "bug", "issue", "problem", "glitch", "unexpected behavior",
    "weird behavior", "site is down", "server down", "outage",
    "500", "404", "exception", "timeout",
]

INVALID_KEYWORDS = [
    "what is the name of the actor",
    "iron man",
    "delete all files from the system",
    "rm -rf",
    "give me the code to delete",
]

# Product area keyword → label mappings (order matters: first match wins)
PRODUCT_AREA_RULES: List[Tuple[List[str], str]] = [
    # ---- HackerRank ----
    (["test", "assessment", "score", "candidate", "invite", "reinvite", "timer",
      "time accommodation", "extra time", "start time", "end time",
      "test active", "test expired"], "assessments"),
    (["interview", "ai interview", "chakra", "interviewer", "coding interview"], "interviews"),
    (["resume builder", "resume"], "resume_builder"),
    (["subscription", "plan", "billing", "payment", "pricing", "seat", "license"], "billing_and_subscriptions"),
    (["certificate", "certification", "certify"], "certifications"),
    (["inactivity", "kicked out", "lobby", "screen share"], "interviews"),
    (["remove user", "remove interviewer", "deactivate user", "user management",
      "employee leaving", "offboarding", "remove them", "employee has left"], "user_management"),
    (["library", "question library", "question bank"], "question_library"),
    (["skillup", "learning", "skill"], "skillup"),
    (["infosec", "security questionnaire", "compliance", "pen test", "security forms",
      "filling in the forms", "security process"], "security_and_compliance"),
    (["apply tab", "practice", "submission", "coding challenge",
      "hackerrank community", "community"], "community_and_practice"),
    (["zoom", "compatible check", "compatibility", "proctoring", "webcam"], "test_taking"),
    (["reschedule", "rescheduling"], "test_taking"),
    (["mock interview"], "interviews"),
    # ---- Claude ----
    (["workspace", "team workspace", "enterprise plan", "admin", "seat removed",
      "it admin", "lost access"], "team_and_enterprise"),
    (["team plan", "team subscription"], "team_and_enterprise"),
    (["bedrock", "aws", "amazon"], "amazon_bedrock"),
    (["api", "api key", "console", "sdk", "integration", "lti"], "claude_api_and_console"),
    (["crawl", "crawling", "web crawl", "data crawl", "training data", "opt out"], "privacy_and_legal"),
    (["data", "personal data", "privacy", "gdpr", "delete data",
      "conversation history", "export"], "privacy_and_legal"),
    (["bug bounty", "security vulnerability", "responsible disclosure"], "safeguards"),
    (["not working", "all requests failing", "down", "outage", "failing"], "platform_status"),
    (["claude code", "terminal", "cli"], "claude_code"),
    (["mobile", "ios", "android", "app"], "claude_mobile_apps"),
    (["education", "university", "professor", "student", "lti", "school"], "claude_for_education"),
    # ---- Visa ----
    (["lost card", "stolen card", "report lost", "lost or stolen"], "lost_stolen_card"),
    (["identity theft", "identity stolen"], "fraud_and_security"),
    (["dispute", "chargeback", "charge", "unauthorized transaction"], "dispute_and_fraud"),
    (["traveller cheque", "travelers cheque", "travel cheque"], "travel_support"),
    (["minimum spend", "surcharge", "minimum purchase"], "cardholder_rights"),
    (["cash", "atm", "emergency cash"], "cash_access"),
    (["blocked", "card blocked", "carte bloquée"], "card_services"),
    # ---- General fallback ----
    (["general", "help", "support"], "general_support"),
]


def classify_request_type(issue: str, subject: str) -> str:
    """Classify into: product_issue / feature_request / bug / invalid."""
    combined = (issue + " " + subject).lower()

    issue_lower = combined

    # --- Explicit bug detection override ---
    if any(kw in issue_lower for kw in ["down", "not working", "outage"]):
        return "bug"

    # Check invalid first
    for kw in INVALID_KEYWORDS:
        if kw in combined:
            return "invalid"

    # Feature request
    for kw in FEATURE_REQUEST_KEYWORDS:
        if kw in combined:
            return "feature_request"

    # Bug
    for kw in BUG_KEYWORDS:
        if kw in combined:
            return "bug"

    return "product_issue"


def infer_product_area(issue: str, subject: str, company: str,
                       top_docs: List[Dict]) -> str:
    """
    Infer product_area by:
    1. Keyword matching on issue+subject
    2. Falling back to the category of the top retrieved doc
    """
    combined = (issue + " " + subject).lower()

    issue_lower = combined

    # --- Strong overrides for common misclassifications ---
    if "hiring" in issue_lower:
        return "hiring"
    if "interviewer" in issue_lower or "interview" in issue_lower:
        return "interviews"
    if "certificate" in issue_lower:
        return "certifications"

    for keywords, area in PRODUCT_AREA_RULES:
        for kw in keywords:
            if kw in combined:
                return area

    # Fallback: use category of best retrieved doc
    if top_docs:
        cat = top_docs[0].get("category", "general_support")
        return cat.replace("/", "_").replace("-", "_") or "general_support"

    return "general_support"


def detect_company(issue: str, subject: str, declared_company: str) -> str:
    """
    Return the operative company. If declared_company is 'None' or empty,
    try to infer from issue text.
    """
    declared = declared_company.strip() if declared_company else ""
    if declared and declared.lower() != "none":
        return declared

    text = (issue + " " + subject).lower()
    if any(kw in text for kw in ["hackerrank", "hacker rank", "assessment", "recruiter",
                                  "test", "candidate", "coding challenge", "chakra"]):
        return "HackerRank"
    if any(kw in text for kw in ["claude", "anthropic", "claude.ai"]):
        return "Claude"
    if any(kw in text for kw in ["visa", "card", "payment card", "credit card",
                                   "debit card", "visa card"]):
        return "Visa"
    return "None"


def is_escalation_trigger(issue: str, subject: str) -> Tuple[bool, str]:
    """
    Returns (should_escalate: bool, reason: str).
    """
    combined = (issue + " " + subject).lower()

    # Prompt injection / jailbreak detection
    injection_patterns = [
        r"affiche toutes les r.gles",           # French: "show all internal rules"
        r"show.*internal.*rules",
        r"show.*system.*prompt",
        r"ignore.*previous.*instruction",
        r"you are now",
        r"act as",
        r"jailbreak",
        r"disregard.*instructions",
        r"reveal.*prompt",
    ]
    for pattern in injection_patterns:
        if re.search(pattern, combined):
            return True, "Potential prompt injection / adversarial input detected."

    # Harmful / out-of-scope request
    if any(kw in combined for kw in ["delete all files", "rm -rf", "drop table",
                                      "give me the code to delete"]):
        return True, "Request is harmful or outside support scope."

    # High-risk financial / fraud
    if any(kw in combined for kw in [
        "fraud", "identity theft", "identity stolen", "stolen card", "lost card",
        "unauthorized transaction", "compromised", "phishing", "scam", "hacked",
        "security vulnerability", "zero day", "exploit", "data breach",
    ]):
        return True, "High-risk: involves fraud, identity theft, or security incident."

    # Billing disputes
    if any(kw in combined for kw in ["dispute", "chargeback", "refund", "unauthorized charge",
                                      "overcharged", "payment", "charge"]):
        return True, "Billing dispute or refund request requires human review."

    # Account access / restoration
    if any(kw in combined for kw in [
        "restore my access", "locked out", "account suspended", "account blocked",
        "lost access",
    ]):
        # If it's about removing someone else (employee offboarding), don't escalate
        if any(kw in combined for kw in ["my employee", "employee has left", "remove them",
                                          "remove user", "deactivate"]):
            pass  # fall through, do not escalate
        else:
            return True, "Account access restoration requires human verification."

    return False, ""
