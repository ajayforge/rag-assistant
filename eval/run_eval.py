"""Step 7: retrieval evaluation.

Compares 4 retrieval methods on a test set:
  vector | bm25 | hybrid (vector + BM25 with RRF) | hybrid + reranker

A question is a HIT if one of the top-k chunks contains the expected keyword.
Metrics: Hit@1, Hit@k, MRR.

Run:  python -m eval.run_eval
Saves: eval/results.md
"""
import json
import re
from pathlib import Path

from app import config
from app.retriever import Retriever

EVAL_DIR = Path(__file__).resolve().parent
K = config.TOP_K
MODES = ["vector", "bm25", "hybrid", "hybrid+rerank"]


def norm(text):
    return re.sub(r"\s+", " ", text.lower())


def rankings_for(r, question):
    n = config.CANDIDATES
    vec = r._vector_ranking(question, n)
    bm = r._bm25_ranking(question, n)
    hybrid = r._rrf([vec, bm])[:n]
    scores = r.reranker.predict([(question, r.docs[i]) for i in hybrid])
    reranked = [i for _, i in sorted(zip(scores, hybrid), reverse=True)]
    return {
        "vector": vec[:K],
        "bm25": bm[:K],
        "hybrid": hybrid[:K],
        "hybrid+rerank": reranked[:K],
    }


def main():
    items = json.loads((EVAL_DIR / "test_set.json").read_text(encoding="utf-8"))
    r = Retriever(use_reranker=True)
    ndocs = [norm(d) for d in r.docs]

    stats = {m: {"hit1": 0, "hitk": 0, "rr": 0.0, "misses": []} for m in MODES}
    used, skipped = 0, []

    for item in items:
        kw = norm(item["keyword"])
        if not any(kw in d for d in ndocs):
            skipped.append(item)
            continue
        used += 1
        for mode, idxs in rankings_for(r, item["question"]).items():
            rank = next((pos for pos, i in enumerate(idxs, 1) if kw in ndocs[i]), None)
            if rank:
                stats[mode]["hitk"] += 1
                stats[mode]["rr"] += 1.0 / rank
                if rank == 1:
                    stats[mode]["hit1"] += 1
            else:
                stats[mode]["misses"].append(item["question"])

    if skipped:
        print(f"\nWARNING: {len(skipped)} test item(s) skipped because the keyword was not found in any chunk:")
        for it in skipped:
            print(f"  - '{it['keyword']}'  ({it['question']})")
        print("Fix the keyword in eval/test_set.json to match the real PDF text.\n")

    if used == 0:
        print("No valid test items. Check eval/test_set.json")
        return

    lines = [
        f"Questions evaluated: {used} | top-k = {K}",
        "",
        f"| Method | Hit@1 | Hit@{K} | MRR |",
        "|---|---|---|---|",
    ]
    for m in MODES:
        s = stats[m]
        lines.append(f"| {m} | {s['hit1']/used:.2f} | {s['hitk']/used:.2f} | {s['rr']/used:.2f} |")
    table = "\n".join(lines)
    print("\n" + table)

    print("\nMissed by hybrid+rerank:")
    for q in stats["hybrid+rerank"]["misses"] or ["(none)"]:
        print("  -", q)

    (EVAL_DIR / "results.md").write_text(table + "\n", encoding="utf-8")
    print("\nSaved eval/results.md")


if __name__ == "__main__":
    main()
