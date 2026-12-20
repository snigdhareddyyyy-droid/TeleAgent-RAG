"""Run controlled retrieval ablations on an unchanged frozen question set."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

from .retrieval_benchmark import load_cases, score_retrieval, summarize_retrieval, validate_cases
from ..ingestion.keyword_index import chunk_id


# Each comparison controls one component except dense/keyword versus hybrid,
# which compares the combined retrieval strategy, not fusion formulas.
VARIANTS = {
    "dense": dict(mode="dense", routing="off", rerank=False),
    "keyword": dict(mode="keyword", routing="off", rerank=False),
    "hybrid": dict(mode="hybrid", routing="off", rerank=False),
    "hybrid_router": dict(mode="hybrid", routing="shortlist", rerank=False),
    "hybrid_reranker": dict(mode="hybrid", routing="off", rerank=True),
    "hybrid_full": dict(mode="hybrid", routing="shortlist", rerank=True),
    "hybrid_hard": dict(mode="hybrid", routing="hard", rerank=True),
}


def _normalize(text):
    return " ".join(text.split()).casefold()


def validate_reference_cases(cases, metadata):
    known = {(m.get("doc"), str(m.get("section_id"))) for m in metadata}
    for case in validate_cases(cases):
        gold = (case["gold_doc"], case["gold_section"])
        if gold not in known:
            raise ValueError(f"Missing gold section for {case['id']}")
        if "metadata_row" in case and "anchor" in case:
            i = case["metadata_row"]
            if not isinstance(i, int) or not 0 <= i < len(metadata):
                raise ValueError(f"Invalid metadata row for {case['id']}")
            chunk = metadata[i]
            if ((chunk.get("doc"), str(chunk.get("section_id"))) != gold
                    or not _normalize(case["anchor"])
                    or _normalize(case["anchor"]) not in _normalize(chunk["text"])):
                raise ValueError(f"Reference evidence changed for {case['id']}")


def _percentile(values, fraction):
    values = sorted(values)
    offset = (len(values) - 1) * fraction
    lo = int(offset)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (offset - lo)


def summarize_variant(rows, k):
    summary = summarize_retrieval(rows, k)
    latencies = [row["latency_s"] for row in rows]
    anchors = [row["anchor_topk"] for row in rows if "anchor_topk" in row]
    summary.update(
        p50_latency_s=round(_percentile(latencies, 0.5), 6),
        p95_latency_s=round(_percentile(latencies, 0.95), 6),
        anchor_cases=len(anchors),
        anchor_topk_rate=round(sum(anchors) / len(anchors), 4) if anchors else None,
    )
    return summary


def evaluate_variants(cases, retriever, names, *, k=5, warmup=1, clock=perf_counter):
    """Use the same raw question, cutoff and case order in every variant.

    Warm each configuration without including warmup in measurements, then
    rotate the order of variants per case to reduce fixed ordering effects.
    """
    validate_cases(cases)
    names = list(names)
    if not names or len(names) != len(set(names)) or any(n not in VARIANTS for n in names):
        raise ValueError("Choose nonempty, distinct, known variants")
    if k <= 0 or warmup < 0:
        raise ValueError("k must be positive and warmup nonnegative")

    for name in names:
        for case in cases[:warmup]:
            retriever.retrieve(case["question"], top_k=k, **VARIANTS[name])

    rows = {name: [] for name in names}
    for i, case in enumerate(cases):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = clock()
            results = retriever.retrieve(
                case["question"], top_k=k, **VARIANTS[name],
            )
            elapsed = clock() - start
            row = score_retrieval(case["question"], (case["gold_doc"], case["gold_section"]), results)
            row.update(id=case["id"], latency_s=elapsed,
                       retrieved_ids=[chunk_id(chunk) for chunk in results])
            if case.get("anchor"):
                row["anchor_topk"] = any(
                    _normalize(case["anchor"]) in _normalize(chunk.get("text", ""))
                    for chunk in results
                )
            rows[name].append(row)

    return {
        name: {"settings": VARIANTS[name].copy(),
               "summary": summarize_variant(rows[name], k), "results": rows[name]}
        for name in names
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_retriever(config, names, embedding_device, reranker_device):
    """Load only the components needed by the requested retrieval variants."""
    from ..agents.retrieval_agent import RetrievalAgent
    from ..ingestion.indexer import VectorStore

    settings = [VARIANTS[name] for name in names]
    needs_dense = any(s["mode"] != "keyword" for s in settings)
    needs_keyword = any(s["mode"] != "dense" for s in settings)
    needs_router = any(s["routing"] != "off" for s in settings)
    needs_reranker = any(s["rerank"] for s in settings)
    paths, models = config["paths"], config["models"]
    store = VectorStore(
        str(Path(paths["index_dir"]) / "main.index"),
        str(Path(paths["index_dir"]) / "main_meta.json"),
    )
    store.load()
    if needs_keyword and store.keyword_index is None:
        raise RuntimeError("Keyword index required by selected variants is unavailable")
    embedder = None
    if needs_dense:
        from ..ingestion.embedder import Embedder

        embedder = Embedder(models["embedding"]["name"], device=embedding_device)
        if store.index.d != embedder.dim:
            raise ValueError("Embedding dimension does not match the saved index")

    router_path = str(Path(paths["models_cache"]) / "nn_router.pt") if needs_router else None
    retriever = RetrievalAgent(
        embedder, store, router_path=router_path,
        categories=config["router"]["categories"],
        use_reranker=needs_reranker, reranker_device=reranker_device,
        candidate_k=config["retrieval"].get("top_k_retrieve", 20),
    )
    # Refuse silent fallback, otherwise an intended component comparison may
    # compare identical pipelines and produce misleading metrics.
    if needs_router and retriever.router is None:
        raise RuntimeError("Router required by selected variants failed to load")
    if needs_reranker and retriever.reranker is None:
        raise RuntimeError("Reranker required by selected variants failed to load")
    return retriever, router_path


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path,
                        default=Path("data/evaluation/retrieval_reference_cases.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--out", type=Path, default=Path("data/results/local/retrieval_ablation.json"))
    parser.add_argument("--k", type=int)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--embedding-device", default=None)
    parser.add_argument("--reranker-device", default="cpu")
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"Choose a new output file: {args.out}")
    if len(args.variants) != len(set(args.variants)):
        raise ValueError("Variants must be distinct")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cases = load_cases(args.questions)
    k = args.k if args.k is not None else config["retrieval"].get("top_k_rerank", 5)
    if k <= 0 or args.warmup < 0:
        raise ValueError("k must be positive and warmup nonnegative")
    embedding_device = args.embedding_device or config["models"]["embedding"].get("device") or "cpu"
    retriever, router_path = load_retriever(config, args.variants, embedding_device, args.reranker_device)
    if k > retriever.candidate_k:
        raise ValueError("k must not exceed the per-channel candidate budget")
    validate_reference_cases(cases, retriever.vector_store.metadata)
    report = {
        "dataset": str(args.questions),
        "dataset_sha256": file_sha256(args.questions),
        "config_sha256": file_sha256(args.config),
        "index_sha256": file_sha256(retriever.vector_store.index_path),
        "metadata_sha256": file_sha256(retriever.vector_store.metadata_path),
        "router_sha256": file_sha256(router_path) if router_path else None,
        "candidate_k_per_channel": retriever.candidate_k,
        "rerank_shortlist_limit": retriever._RERANK_LIMIT,
        "k": k,
        "warmup_cases_per_variant": min(args.warmup, len(cases)),
        "embedding_model": config["models"]["embedding"]["name"] if retriever.embedder else None,
        "embedding_device": retriever.embedder.device if retriever.embedder else None,
        "reranker_model": "BAAI/bge-reranker-v2-m3" if retriever.reranker is not None else None,
        "reranker_device": retriever.reranker_device if retriever.reranker is not None else None,
        "platform": platform.platform(),
        "variants": evaluate_variants(cases, retriever, args.variants, k=k, warmup=args.warmup),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for name, result in report["variants"].items():
        s = result["summary"]
        print(f"{name:18} Hit@{k}={s['topk_accuracy']:.1%} MRR={s['MRR']:.4f} "
              f"p50={s['p50_latency_s']:.4f}s p95={s['p95_latency_s']:.4f}s")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
