"""Audit literal reference-anchor visibility without retrieval or LLM inference."""

import argparse
import csv
import json
from pathlib import Path

from ..context_window import select_window


def audit(metadata, cases, budget=600):
    def normalize(value):
        return " ".join(value.split()).casefold()

    rows = []
    for case in cases:
        text = metadata[int(case["metadata_row"])]["text"]
        anchor = normalize(case["anchor"])
        if not anchor or anchor not in normalize(text):
            raise ValueError(f"Reference anchor absent from metadata: {case['id']}")
        rows.append({
            "id": case["id"],
            "prefix_visible": anchor in normalize(text[:budget]),
            "query_window_visible": anchor in normalize(
                select_window(text, case["question"], budget)
            ),
        })
    return {
        "n": len(rows),
        "char_budget": budget,
        "prefix_visible": sum(row["prefix_visible"] for row in rows),
        "query_window_visible": sum(row["query_window_visible"] for row in rows),
        "gained": [row["id"] for row in rows
                   if not row["prefix_visible"] and row["query_window_visible"]],
        "lost": [row["id"] for row in rows
                 if row["prefix_visible"] and not row["query_window_visible"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path,
                        default=Path("data/faiss_indexes/main_meta.json"))
    parser.add_argument("--cases", type=Path,
                        default=Path("data/evaluation/short_answers.csv"))
    parser.add_argument("--budget", type=int, default=600)
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    with args.cases.open(encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))
    print(json.dumps(audit(metadata, cases, args.budget), indent=2))


if __name__ == "__main__":
    main()
