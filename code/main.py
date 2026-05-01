#!/usr/bin/env python3
"""
main.py — HackerRank Orchestrate: Support Triage Agent
Terminal-based agent that processes support_issues/support_tickets.csv
and writes predictions to support_issues/output.csv.

Usage:
    python main.py [--data DATA_DIR] [--tickets TICKETS_CSV] [--output OUTPUT_CSV]
"""
import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Dict

# Local modules
from corpus import load_corpus, get_company_docs
from retriever import Retriever
from classifier import classify_request_type, infer_product_area, detect_company
from escalation import should_escalate, ESCALATION_RESPONSE, OUT_OF_SCOPE_RESPONSE
from responder import build_response, build_justification


# ---------------------------------------------------------------------------
# Defaults (relative to this script's location)
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).parent.resolve()
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_DIR = str(REPO_ROOT / "data")
DEFAULT_TICKETS = str(REPO_ROOT / "support_tickets" / "support_tickets.csv")
DEFAULT_OUTPUT = str(REPO_ROOT / "support_tickets" / "output.csv")

OUTPUT_COLUMNS = ["Issue", "Subject", "Company", "status", "product_area",
                  "response", "justification", "request_type"]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_retrievers(docs: List[Dict]):
    """Build one Retriever per company + one global fallback."""
    global_retriever = Retriever(docs)
    company_retrievers = {}
    for company in ("HackerRank", "Claude", "Visa"):
        company_docs = get_company_docs(docs, company)
        company_retrievers[company] = Retriever(company_docs)
    return global_retriever, company_retrievers


def process_ticket(
    issue: str,
    subject: str,
    declared_company: str,
    global_retriever: Retriever,
    company_retrievers: Dict[str, Retriever],
) -> Dict:
    """Full pipeline for a single ticket."""

    # 1. Company detection
    company = detect_company(issue, subject, declared_company)

    # 2. Request type classification
    request_type = classify_request_type(issue, subject)

    # 3. Retrieval — strictly company-scoped; no cross-company fallback
    query = issue + " " + subject
    retriever = company_retrievers.get(company, global_retriever)
    top_results = retriever.search(query, top_k=2)

    # 4. Product area inference
    product_area = infer_product_area(
        issue, subject, company,
        [r[0] for r in top_results],
    )

    # 5. Escalation decision
    escalate, esc_reason = should_escalate(
        issue, subject, company, top_results, request_type
    )

    # 6. Response generation
    is_invalid = (request_type == "invalid")
    if escalate:
        response = ESCALATION_RESPONSE
    elif is_invalid:
        response = OUT_OF_SCOPE_RESPONSE
    else:
        response = build_response(issue, subject, top_results, request_type, is_invalid=False)

    # 7. Justification
    justification = build_justification(
        issue, company, product_area, request_type,
        top_results, escalate, esc_reason,
    )

    status = "escalated" if escalate else "replied"

    return {
        "status": status,
        "product_area": product_area,
        "response": response,
        "justification": justification,
        "request_type": request_type,
    }


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_tickets(path: str) -> List[Dict]:
    tickets = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tickets.append(row)
    return tickets


def write_output(tickets: List[Dict], results: List[Dict], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["Issue", "Subject", "Company",
                      "status", "product_area", "response", "justification", "request_type"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for ticket, result in zip(tickets, results):
            row = {
                "Issue": ticket.get("Issue", ""),
                "Subject": ticket.get("Subject", ""),
                "Company": ticket.get("Company", ""),
                **result,
            }
            writer.writerow(row)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="HackerRank Orchestrate — Support Triage Agent"
    )
    parser.add_argument("--data", default=DEFAULT_DATA_DIR, help="Path to data/ corpus")
    parser.add_argument("--tickets", default=DEFAULT_TICKETS, help="Path to support_tickets.csv")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Path to output.csv")
    parser.add_argument("--verbose", action="store_true", help="Print per-ticket details")
    args = parser.parse_args()

    print("=" * 60)
    print("HackerRank Orchestrate — Support Triage Agent")
    print("=" * 60)

    # Load corpus
    print(f"\n[1/4] Loading corpus from: {args.data}")
    docs = load_corpus(args.data)
    print(f"      Loaded {len(docs)} documents.")

    # Build retrievers
    print("[2/4] Building TF-IDF retrievers...")
    global_retriever, company_retrievers = build_retrievers(docs)
    print("      Retrievers ready.")

    # Load tickets
    print(f"[3/4] Loading tickets from: {args.tickets}")
    tickets = load_tickets(args.tickets)
    print(f"      Found {len(tickets)} tickets.\n")

    # Process
    print("[4/4] Processing tickets...")
    results = []
    for i, ticket in enumerate(tickets, 1):
        issue = ticket.get("Issue", "")
        subject = ticket.get("Subject", "")
        company = ticket.get("Company", "")

        result = process_ticket(
            issue, subject, company,
            global_retriever, company_retrievers,
        )
        results.append(result)

        if args.verbose:
            print(f"  [{i:02d}] {issue[:60]!r:<62} → {result['status']:10s} | {result['product_area']}")
        else:
            print(f"  [{i:02d}/{len(tickets)}] {result['status']:10s} | {result['product_area']}")

    # Write output
    write_output(tickets, results, args.output)
    print(f"\nDone! Output written to: {args.output}")
    print("=" * 60)

    # Summary stats
    n_replied = sum(1 for r in results if r["status"] == "replied")
    n_escalated = sum(1 for r in results if r["status"] == "escalated")
    print(f"Summary: {n_replied} replied, {n_escalated} escalated out of {len(results)} tickets.")


if __name__ == "__main__":
    main()