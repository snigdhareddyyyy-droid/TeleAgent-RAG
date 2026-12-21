"""Controlled 2x2 adapter x RAG evaluation on a fixed TeleQnA holdout sample."""

import argparse
from contextlib import nullcontext
import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from ..context_window import format_context, select_context_chunks
from ..ingestion.keyword_index import chunk_id
from .paired import answer, check_sources, contains, latency
from .retrieval_ablation import VARIANTS, file_sha256, load_retriever


ARMS = {
    "base_closed": (False, False),
    "adapter_closed": (True, False),
    "base_rag": (False, True),
    "adapter_rag": (True, True),
}


def load_items(path, source_path):
    dataset = json.loads(Path(path).read_text(encoding="utf-8"))
    if dataset.get("schema_version") != 1 or dataset.get("teleqna_sha256") != file_sha256(source_path):
        raise ValueError("Frozen case manifest or TeleQnA source has changed")
    items = dataset.get("cases", [])
    ids = set()
    for item in items:
        options, gold = item["options"], item["gold"]
        if (not item["id"] or item["id"] in ids or not item["question"]
                or not options or not all(isinstance(option, str) and option.strip() for option in options)
                or type(gold) is not int or not 1 <= gold <= len(options)):
            raise ValueError("Invalid or duplicate MCQ case")
        ids.add(item["id"])
    if not items:
        raise ValueError("Empty MCQ manifest")
    return items


def context_hash(context):
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def prepare_context(item, retriever, query_agent, *, k, gate, variant, clock=perf_counter):
    """Retrieve exactly once (plus the existing bounded broadening retry)."""
    question = item["question"]
    start = clock()
    query = query_agent.parse(question)["search_query"]
    settings = VARIANTS[variant]
    chunks = retriever.retrieve(query, top_k=k, keyword_query=question, **settings)
    relevance = retriever.max_relevance(chunks, default=None)
    broadened = relevance is not None and relevance < gate
    if broadened:
        chunks = retriever.retrieve(
            query, top_k=k, keyword_query=question, broaden=True, **settings,
        ) or chunks
    context = format_context(select_context_chunks(
        chunks, question, max_chunks=4, char_budget=500,
    ))
    row = {
        "id": item["id"], "context": context, "context_sha256": context_hash(context),
        "retrieved_ids": [chunk_id(chunk) for chunk in chunks],
        "retrieval_s": round(clock() - start, 6), "broadened": broadened,
    }
    if item.get("reference"):
        anchor = item["reference"]["anchor"]
        row.update(anchor_topk=any(contains(c["text"], anchor) for c in chunks),
                   anchor_prompt=contains(context, anchor))
    return row


def validate_contexts(items, contexts):
    ids = [item["id"] for item in items]
    if [row["id"] for row in contexts] != ids:
        raise ValueError("Frozen contexts must match the selected questions in order")
    for row in contexts:
        if context_hash(row["context"]) != row["context_sha256"]:
            raise ValueError(f"Context hash mismatch for {row['id']}")


def _predict(agent, item, context, arm, answer_mode):
    adapter_enabled, use_rag = ARMS[arm]
    # PEFT's context manager disables and then restores the adapter, avoiding a
    # second copy of the base model and keeping tokenizer and dtype identical.
    with nullcontext() if adapter_enabled else agent.model.disable_adapter():
        return answer(agent, item, context if use_rag else "", mode=answer_mode)


def evaluate(items, contexts, agent, *, warmup=1, clock=perf_counter, answer_mode="free"):
    if not items or warmup < 0:
        raise ValueError("Expected nonempty items and nonnegative warmup")
    validate_contexts(items, contexts)
    if not getattr(agent.model, "peft_config", None) or not callable(
        getattr(agent.model, "disable_adapter", None)
    ):
        raise RuntimeError("A loaded PEFT adapter with disable_adapter() is required")
    names = list(ARMS)
    for item, row in zip(items[:warmup], contexts[:warmup]):
        for arm in names:
            _predict(agent, item, row["context"], arm, answer_mode)

    rows = []
    for i, (item, frozen) in enumerate(zip(items, contexts)):
        row = {"id": item["id"], "question": item["question"], "options": item["options"],
               "gold": item["gold"], "category": item["category"],
               "random_50": item["random_50"], "in_scope": bool(item.get("reference")),
               "evidence": frozen, "arms": {}}
        offset = i % len(names)
        for arm in names[offset:] + names[:offset]:
            start = clock()
            prediction, raw = _predict(agent, item, frozen["context"], arm, answer_mode)
            row["arms"][arm] = {
                "prediction": prediction, "raw": raw,
                "generation_s": round(clock() - start, 6),
            }
        rows.append(row)
        if len(rows) % 5 == 0:
            print(f"{len(rows)}/{len(items)} four-arm cases complete", flush=True)
    return rows


def summarize(rows):
    if not rows:
        raise ValueError("No evaluated questions")
    n = len(rows)
    summary = {"n": n, "empty_context": sum(not row["evidence"]["context"] for row in rows)}
    for arm in ARMS:
        predictions = [row["arms"][arm]["prediction"] for row in rows]
        count = sum(value == row["gold"] for value, row in zip(predictions, rows))
        summary[arm] = {
            "correct": count, "accuracy": round(count / n, 6),
            "invalid": sum(value is None for value in predictions),
            **latency([row["arms"][arm] for row in rows], "generation_s"),
        }

    comparisons = {
        "adapter_effect_closed": ("base_closed", "adapter_closed"),
        "adapter_effect_rag": ("base_rag", "adapter_rag"),
        "rag_effect_base": ("base_closed", "base_rag"),
        "rag_effect_adapter": ("adapter_closed", "adapter_rag"),
    }
    effects = {}
    for name, (a, b) in comparisons.items():
        wins = losses = 0
        for row in rows:
            first = row["arms"][a]["prediction"] == row["gold"]
            second = row["arms"][b]["prediction"] == row["gold"]
            wins += not first and second
            losses += first and not second
        effects[name] = {"wins": wins, "losses": losses,
                         "net_correct": wins - losses,
                         "accuracy_delta_pp": round(100 * (wins - losses) / n, 4)}
    summary["effects"] = effects
    summary["interaction_pp"] = round(
        100 * (effects["adapter_effect_rag"]["net_correct"]
               - effects["adapter_effect_closed"]["net_correct"]) / n, 4
    )
    return summary


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/evaluation/qlora_mcq_cases.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--variant", choices=tuple(VARIANTS), default=None,
                        help="Retrieval variant (default hybrid_full)")
    parser.add_argument("--limit", type=int, help="Use a prefix for a smoke run, not the full benchmark")
    parser.add_argument("--device", default=None, help="Generation device override")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--answer-mode", choices=("free", "constrained"), default="free",
                        help="Strict free output (8 tokens) or one-token valid option selection")
    context_group = parser.add_mutually_exclusive_group()
    context_group.add_argument("--contexts-in", type=Path, help="Reuse exactly these frozen excerpts")
    context_group.add_argument("--contexts-out", type=Path, help="Save retrieved excerpts for later reuse")
    parser.add_argument("--prepare-only", action="store_true", help="Only retrieve and freeze contexts")
    parser.add_argument("--out", type=Path, default=Path("data/results/local/adapter_ablation.json"))
    args = parser.parse_args()
    if args.prepare_only and args.contexts_out is None:
        parser.error("--prepare-only requires --contexts-out")
    if (args.limit is not None and args.limit <= 0) or args.warmup < 0:
        parser.error("limit must be positive and warmup nonnegative")
    for path in (args.contexts_out, None if args.prepare_only else args.out):
        if path is not None and path.exists():
            raise FileExistsError(f"Choose an unused output file: {path}")
    if args.contexts_out and not args.prepare_only and args.contexts_out.resolve() == args.out.resolve():
        parser.error("--contexts-out and --out must differ")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_path = Path(config["evaluation"]["teleqna_path"]) / "extracted/teleqna_parsed.json"
    all_items = load_items(args.dataset, data_path)
    items = all_items[:args.limit]
    dataset_hash = file_sha256(args.dataset)
    variant = args.variant or "hybrid_full"
    settings, models = config["retrieval"], config["models"]
    model = models["lightweight"]
    adapter_path = Path(model.get("adapter_path") or ".")
    if not args.prepare_only:
        adapter_config = json.loads((adapter_path / "adapter_config.json").read_text(encoding="utf-8"))
        if adapter_config.get("base_model_name_or_path") != model["name"]:
            raise ValueError("Saved adapter was created for a different base model")
        # Verify existence before loading the multi-GB generation model.
        adapter_hash = file_sha256(adapter_path / "adapter_model.safetensors")

    if args.contexts_in:
        frozen = json.loads(args.contexts_in.read_text(encoding="utf-8"))
        if frozen.get("schema_version") != 1 or frozen.get("dataset_sha256") != dataset_hash:
            raise ValueError("Frozen context dataset mismatch")
        if args.variant is not None and frozen["retrieval_variant"] != args.variant:
            raise ValueError("Frozen context retrieval variant mismatch")
        contexts = frozen["contexts"]
        validate_contexts(items, contexts)
    else:
        from ..agents.query_agent import QueryAgent

        retriever, router_path = load_retriever(
            config, [variant], models["embedding"].get("device") or "cpu",
            models["reranker"].get("device") or "auto",
        )
        check_sources([item["reference"] for item in items if item.get("reference")],
                      retriever.vector_store.metadata)
        k = settings.get("top_k_rerank", 5)
        if not 0 < k <= retriever.candidate_k:
            raise ValueError("Invalid retrieval cutoff")
        query_agent = QueryAgent()
        contexts = [prepare_context(item, retriever, query_agent, k=k,
                                    gate=settings.get("relevance_gate", .50), variant=variant)
                    for item in items]
        frozen = {
            "schema_version": 1, "dataset_sha256": dataset_hash, "retrieval_variant": variant,
            "config_sha256": file_sha256(args.config),
            "index_sha256": file_sha256(retriever.vector_store.index_path),
            "metadata_sha256": file_sha256(retriever.vector_store.metadata_path),
            "router_sha256": file_sha256(router_path) if router_path else None,
            "candidate_k_per_channel": retriever.candidate_k, "top_k": k,
            "embedding_model": models["embedding"]["name"] if retriever.embedder else None,
            "embedding_device": retriever.embedder.device if retriever.embedder else None,
            "reranker_device": retriever.reranker_device if retriever.reranker is not None else None,
            "contexts": contexts,
        }
        del retriever
        gc.collect()
        if args.contexts_out:
            write_report(args.contexts_out, frozen)
            print(f"Frozen {len(contexts)} contexts at {args.contexts_out}")
    if args.prepare_only:
        return

    from ..agents.generation_agent import GenerationAgent

    agent = GenerationAgent(
        model_name=model["name"], device=args.device or model.get("device", "auto"),
        load_in_4bit=model.get("quantization", "int4") in {"int4", "nf4"},
        adapter_path=str(adapter_path),
    )
    rows = evaluate(items, contexts, agent, warmup=args.warmup, answer_mode=args.answer_mode)
    groups = {"overall": rows, "random_50": [r for r in rows if r["random_50"]],
              "in_scope": [r for r in rows if r["in_scope"]],
              "standards": [r for r in rows if r["category"] == "Standards specifications"]}
    report = {
        "dataset_sha256": dataset_hash, "config_sha256": file_sha256(args.config),
        "full_sample": len(items) == len(all_items), "base_model": model["name"],
        "adapter_config_sha256": file_sha256(adapter_path / "adapter_config.json"),
        "adapter_weights_sha256": adapter_hash, "device": agent.device,
        "generation_precision": agent.precision,
        "answer_mode": args.answer_mode,
        "thread_environment": {key: os.environ.get(key) for key in
                               ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "max_new_tokens": 1 if args.answer_mode == "constrained" else 8,
        "warmup_cases_per_arm": min(args.warmup, len(items)),
        "context_manifest": {key: value for key, value in frozen.items() if key != "contexts"},
        "summary": {name: summarize(group) for name, group in groups.items() if group},
        "results": rows,
    }
    write_report(args.out, report)
    for arm in ARMS:
        print(f"{arm:16} accuracy={report['summary']['overall'][arm]['accuracy']:.1%}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
