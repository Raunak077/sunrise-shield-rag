"""Evaluation harness for the RAG pipeline.

Usage:
    python eval.py --retrieval-only    # retrieval metrics only, no LLM calls
    python eval.py                     # retrieval metrics + full end-to-end run
"""
import argparse
import json
import os
import re
import sys
import time
from collections import Counter

from config import CANDIDATES, K, USE_RERANKER
from rag import guarded_answer, vectorstore
from reranker import rerank

HERE = os.path.dirname(os.path.abspath(__file__))

# The helpline number appears on two pages, so either page is a valid answer.
PAGE_OVERRIDES = {"What is the helpline phone number?": [1, 10]}

# Each answer must satisfy EVERY group; within a group, ANY one alternative is enough.
EXPECTED = {
    "What is the grace period for annual premium payment?": [["30 day"]],
    "What is the free-look period for a new policy?": [["15 day"]],
    "What is the helpline phone number?": [["1-800-555-0199", "800-555-0199"]],
    "What discount is given for paying the premium annually?": [["5 percent"]],
    "How many dependent children can a family floater health plan cover?": [["three", "3"]],
    "What is the waiting period for pre-existing medical conditions?": [["24 month"]],
    "What is the co-payment for customers aged 61 and above?": [["10 percent"]],
    "What is the standard deductible for private cars in motor claims?": [["$250"]],
    "What are the room rent limits for standard rooms and ICU?": [["1 percent"], ["2 percent"]],
    "What is the maximum no-claim discount at renewal?": [["20 percent"]],
    "What is the multi-policy discount?": [["10 percent"]],
    "What minimum percentage of premium is retained when I cancel?": [["10 percent"]],
    "Within how many hours must I notify the insurer after an incident?": [["48 hour"]],
    "How long does reimbursement take after a claim is approved?": [["5 working day", "five working day", "5 business day"]],
    "How can I revive a lapsed policy?": [["6 month", "six month"]],
    "How do I update my nominee details?": [["portal", "mobile app", "branch"]],
    "Are pre and post hospitalization costs covered, and for how many days?": [["60"], ["90"]],
    # Weaker yes/no checks: read these answers by eye as well
    "Is damage while driving without a valid licence covered under motor insurance?":
        [["not covered", "not cover", "excluded", "does not", "is not", "isn't", "no coverage"]],
    "Is dental treatment covered?": [["add-on", "add on"]],
    "Is pandemic-related hospitalization covered?": [["yes", "covered"]],
}


def norm(t):
    t = t.lower()
    t = re.sub(r"[\u2010\u2011\u2012\u2013\u2014]", "-", t)   # fancy hyphens -> "-"
    t = re.sub(r"(\d)-(?=[a-z])", r"\1 ", t)                  # "30-day" -> "30 day"
    t = t.replace("%", " percent").replace("\u2019", "'")
    return re.sub(r"\s+", " ", t)


def is_refusal(ans):
    return "enough information" in norm(ans)


def has_facts(ans, groups):
    a = norm(ans)
    return all(any(alt in a for alt in group) for group in groups)


def valid_pages(item):
    if item["q"] in PAGE_OVERRIDES:
        return PAGE_OVERRIDES[item["q"]]
    p = item["page"]
    return p if isinstance(p, list) else [p]


def eval_retrieval(items):
    """Hit rate @K, hit rate @1 and MRR on the in-scope questions. No LLM calls."""
    rows = []
    for it in items:
        if it["page"] is None:
            continue
        docs = vectorstore.similarity_search(it["q"], k=CANDIDATES if USE_RERANKER else K)
        if USE_RERANKER:
            docs = rerank(it["q"], docs, K)
        pages = [d.metadata.get("page") for d in docs]
        ranks = [i + 1 for i, p in enumerate(pages) if p in valid_pages(it)]
        rows.append({"q": it["q"], "expected": valid_pages(it), "retrieved": pages,
                     "rank": min(ranks) if ranks else None})

    n = len(rows)
    hit_k = sum(r["rank"] is not None for r in rows)
    hit_1 = sum(r["rank"] == 1 for r in rows)
    mrr = sum((1 / r["rank"]) if r["rank"] else 0 for r in rows) / n

    print("=" * 70)
    print(f"RETRIEVAL ({n} in-scope questions, k={K}, reranker={'on' if USE_RERANKER else 'off'})")
    print(f"  Hit rate @ {K}: {hit_k}/{n} = {hit_k / n:.0%}")
    print(f"  Hit rate @ 1: {hit_1}/{n} = {hit_1 / n:.0%}")
    print(f"  MRR:          {mrr:.2f}")
    for r in rows:
        if r["rank"] != 1:
            print(f"  not ranked first: {r['q']}")
            print(f"    expected {r['expected']}, retrieved {r['retrieved']}, rank {r['rank']}")
    return {"hit_at_k": hit_k / n, "hit_at_1": hit_1 / n, "mrr": mrr, "n": n}


def ask(q, tries=4):
    """Call the pipeline, retrying when the free tier rate-limits us."""
    for attempt in range(tries):
        try:
            return guarded_answer(q)
        except Exception as e:
            wait = 15 * (attempt + 1)
            print(f"  retrying in {wait}s ({type(e).__name__})")
            time.sleep(wait)
    return "ERROR", [], "error"


def eval_end_to_end(items):
    """Runs every question through guarded_answer and checks answers and refusals."""
    results, statuses = [], Counter()
    for it in items:
        ans, _, status = ask(it["q"])
        statuses[status] += 1
        refused = is_refusal(ans)
        if it["page"] is None:                       # out of scope: should be refused
            ok = refused
        else:                                        # in scope: must answer with the key facts
            ok = (not refused) and has_facts(ans, EXPECTED[it["q"]])
        results.append({"q": it["q"], "type": it["type"], "ok": ok,
                        "refused": refused, "status": status, "answer": ans})
        print(("PASS " if ok else "FAIL ") + f"[{status}] " + it["q"])
        if status not in ("blocked_by_threshold", "blocked_by_injection_filter"):
            time.sleep(3)                            # stay under rate limits

    inscope = [r for r in results if r["type"] != "out_of_scope"]
    oos = [r for r in results if r["type"] == "out_of_scope"]
    print("=" * 70)
    print("END TO END")
    print(f"  In-scope answers correct:  {sum(r['ok'] for r in inscope)} / {len(inscope)}")
    print(f"  False refusals (in-scope): {sum(r['refused'] for r in inscope)} / {len(inscope)}")
    print(f"  Out-of-scope refused:      {sum(r['ok'] for r in oos)} / {len(oos)}")
    print(f"  Status counts: {dict(statuses)}")
    for r in results:
        if not r["ok"]:
            print(f"\n  FAILED [{r['status']}] {r['q']}\n    ANSWER: {r['answer']}")

    with open(os.path.join(HERE, "eval_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true",
                        help="skip the LLM calls and only measure retrieval")
    args = parser.parse_args()

    with open(os.path.join(HERE, "golden_set.json"), encoding="utf-8") as f:
        items = json.load(f)

    eval_retrieval(items)
    if args.retrieval_only:
        return 0
    results = eval_end_to_end(items)
    return 1 if any(not r["ok"] for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
