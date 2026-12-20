"""Retrieval-quality benchmark: MRR, Top-k Accuracy, matching-chunk counts.

TeleQnA has no passage-level relevance labels, so these retrieval metrics are
measured on a test set built from the indexed specs themselves: for a sample of
real spec chunks, the LLM writes a question answerable from that chunk, and we
check whether the pipeline (BGE -> FAISS -> NN Router -> reranker) retrieves the
*source section* near the top.

Ground truth = the (doc, section_id) the question was generated from.

Caveat: questions are generated from the source text, so they share some wording
with it -> scores are mildly optimistic vs. organic user queries (standard
limitation of synthetic IR evaluation).

Usage:
    PYTHONPATH=src python -m teleagent_rag.evaluation.retrieval_benchmark --n 80
"""

import io
import re
import json
import random
import argparse
from pathlib import Path

from ..prompt_format import build_prompt
from ..ingestion.pdf_parser import is_boilerplate

SECTION_RE = re.compile(r"^\d+(\.\d+)+$")  # dotted numeric section ids only


def _sample_chunks(meta, n, seed):
    """Pick clean, content-bearing paragraph chunks with a real dotted section id."""
    cands = [m for m in meta
             if m.get("level") == "paragraph"
             and m.get("section_id") and SECTION_RE.match(str(m["section_id"]))
             and len(m.get("text", "")) > 300
             and m.get("text", "").count(".") >= 2          # has sentences
             and not is_boilerplate(m["text"])]
    random.seed(seed)
    random.shuffle(cands)
    return cands[:n]


def _valid_question(q):
    if not q or len(q) < 15 or len(q) > 240:
        return False
    low = q.lower()
    if "3gpp text" in low or low.startswith("answer"):
        return False
    return "?" in q


def _gen_question(rag, text, retries=2):
    """Use the generation LLM to write one question answerable from the text.

    Returns a validated question string, or "" if generation keeps failing.
    """
    import torch

    system = ("You are given an excerpt from a 3GPP technical specification. Write "
              "exactly ONE specific question that a telecom engineer would ask and "
              "that is directly and fully answered by this excerpt. Mention the "
              "concrete entity/procedure. Output only the question ending in '?'.")
    user = f"Excerpt:\n{text[:700]}\n\nOne question:"
    prompt = build_prompt(system, user)
    tok = rag.generation_agent.tokenizer
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(
        rag.generation_agent.model.device)
    for attempt in range(retries + 1):
        with torch.no_grad():
            out = rag.generation_agent.model.generate(
                **enc, max_new_tokens=48,
                do_sample=(attempt > 0), temperature=(0.7 if attempt > 0 else None),
                top_p=(0.9 if attempt > 0 else None),
                pad_token_id=tok.pad_token_id,
                eos_token_id=rag.generation_agent._eot_ids)
        q = tok.decode(out[0, enc["input_ids"].shape[1]:],
                       skip_special_tokens=True).strip().split("\n")[0].strip()
        # keep only up to the first question mark
        if "?" in q:
            q = q[:q.index("?") + 1]
        if _valid_question(q):
            return q
    return ""


def score_retrieval(question, gold, results):
    """Score section matches; the hit count is not standard passage recall."""
    rank = 0
    relevant_hits = 0
    for j, r in enumerate(results, 1):
        if (r.get("doc"), str(r.get("section_id"))) == gold:
            relevant_hits += 1
            if rank == 0:
                rank = j
    return {
        "gold_doc": gold[0], "gold_section": gold[1],
        "question": question,
        "rank": rank, "rr": 1.0 / rank if rank else 0.0,
        "hit_top1": rank == 1, "hit_topk": rank != 0,
        "relevant_hits_at_k": relevant_hits,
    }


def summarize_retrieval(rows, k):
    """Aggregate section-level retrieval metrics without loading models."""
    n = len(rows)
    if not n:
        raise ValueError("Cannot evaluate an empty question set")
    return {
        "n": n, "k": k,
        "MRR": round(sum(x["rr"] for x in rows) / n, 4),
        "top1_accuracy": round(sum(x["hit_top1"] for x in rows) / n, 4),
        "topk_accuracy": round(sum(x["hit_topk"] for x in rows) / n, 4),
        "avg_relevant_hits_at_k": round(sum(x["relevant_hits_at_k"] for x in rows) / n, 4),
    }


def generate_cases(metadata, n, seed, generate_question):
    """Construct a reusable set of full questions and source-section labels."""
    cases = []
    for src in _sample_chunks(metadata, n * 3, seed):
        q = generate_question(src["text"])
        if not _valid_question(q):
            continue
        cases.append({
            "id": f"Q{len(cases) + 1:04d}",
            "question": q,
            "gold_doc": src["doc"],
            "gold_section": str(src["section_id"]),
        })
        if len(cases) == n:
            break
    return cases


def validate_cases(cases):
    """Require nonempty, uniquely identified cases with complete gold labels."""
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty frozen question set")
    ids = set()
    for case in cases:
        if not isinstance(case, dict) or any(
            not isinstance(case.get(key), str) or not case[key].strip()
            for key in ("id", "question", "gold_doc", "gold_section")
        ):
            raise ValueError("Each case needs id, question, gold_doc and gold_section")
        if case["id"] in ids:
            raise ValueError(f"Duplicate question id: {case['id']}")
        ids.add(case["id"])
    return cases


def save_cases(path, cases):
    """Freeze cases before evaluating; never overwrite an existing dataset."""
    validate_cases(cases)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump({"schema_version": 1, "cases": cases}, f, ensure_ascii=False, indent=2)


def load_cases(path):
    with Path(path).open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Expected a version-1 frozen question set")
    return validate_cases(data.get("cases"))


def evaluate_cases(cases, retriever, k):
    """Run exactly the saved questions, without calling the question generator."""
    rows = []
    for case in validate_cases(cases):
        gold = (case["gold_doc"], case["gold_section"])
        results = retriever.retrieve(case["question"], top_k=k)
        row = score_retrieval(case["question"], gold, results)
        row["id"] = case["id"]
        rows.append(row)
        if len(rows) % 10 == 0:
            stats = summarize_retrieval(rows, k)
            print(f"  [{len(rows)}/{len(cases)}] MRR={stats['MRR']:.3f} Top{k}={stats['topk_accuracy']:.1%}")
    return rows


def run(n=80, seed=7, k=5, out="data/results/local/retrieval_benchmark.json",
        questions=None, save_questions=None):
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive")
    if questions and save_questions:
        raise ValueError("Choose either questions or save_questions")
    cases = load_cases(questions) if questions else None
    if save_questions and Path(save_questions).exists():
        raise FileExistsError(f"Frozen dataset already exists: {save_questions}")
    if questions and Path(questions).resolve() == Path(out).resolve():
        raise ValueError("Output must not overwrite the frozen question set")
    if save_questions and Path(save_questions).resolve() == Path(out).resolve():
        raise ValueError("Output must not overwrite the frozen question set")

    from ..orchestrator import TeleAgentRAG

    rag = TeleAgentRAG("configs/default.yaml")
    rag.load_index()
    meta = rag.vector_store.metadata
    if cases is None:
        cases = generate_cases(meta, n, seed, lambda text: _gen_question(rag, text))
        validate_cases(cases)
        if save_questions:
            save_cases(save_questions, cases)
            print(f"[*] Frozen {len(cases)} questions at {save_questions}")
    known_sections = {(m.get("doc"), str(m.get("section_id"))) for m in meta}
    if any((case["gold_doc"], case["gold_section"]) not in known_sections for case in cases):
        raise ValueError("A frozen gold section is absent from the loaded index")

    print("=" * 64)
    print(f"  Retrieval Benchmark — {len(cases)} queries (top_k={k})")
    print("=" * 64)
    rows = evaluate_cases(cases, rag.retrieval_agent, k)

    n_eval = len(rows)
    summary = summarize_retrieval(rows, k)
    print("\n" + "=" * 64)
    print(f"  RESULTS ({n_eval} queries)")
    print("=" * 64)
    print(f"  MRR:             {summary['MRR']:.3f}")
    print(f"  Top-1 Accuracy:  {summary['top1_accuracy']:.1%}")
    print(f"  Top-{k} Accuracy:  {summary['topk_accuracy']:.1%}")
    print(f"  Average section-matching hits@{k}: {summary['avg_relevant_hits_at_k']:.2f}")
    print("=" * 64)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": rows}, f,
                  ensure_ascii=False, indent=2)
    print(f"[*] Saved to {out}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Retrieval MRR/Top-k/matching-hit benchmark")
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="data/results/local/retrieval_benchmark.json")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--questions", help="Evaluate a frozen version-1 question set (uses every case)")
    group.add_argument("--save-questions", help="Generate and save a new frozen question set")
    args = ap.parse_args()
    run(n=args.n, seed=args.seed, k=args.k, out=args.out,
        questions=args.questions, save_questions=args.save_questions)


if __name__ == "__main__":
    main()
