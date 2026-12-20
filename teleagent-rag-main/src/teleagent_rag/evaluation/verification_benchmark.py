"""Compare support decisions on frozen, independently labeled claim-evidence pairs."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

from ..agents.verification_agent import VerificationAgent
from .retrieval_ablation import file_sha256, _percentile


LABELS = ("supported", "contradicted", "neutral")
MODES = ("lexical", "similarity", "nli")


def _normalize(text):
    return " ".join(text.split())


def load_claims(path, metadata=None):
    """Read the frozen triplets and optionally verify their source provenance."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Expected a version-1 verification dataset")
    groups = data.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Expected nonempty premise groups")
    cases, ids, group_ids = [], set(), set()
    for group in groups:
        group_id, evidence, claims = group["id"], group["evidence"], group["claims"]
        if not isinstance(group_id, str) or not group_id or group_id in group_ids:
            raise ValueError("Duplicate or missing premise group id")
        group_ids.add(group_id)
        if any(not isinstance(evidence.get(key), str) or not evidence[key].strip()
               for key in ("text", "doc", "section_id")):
            raise ValueError(f"Missing evidence in {group_id}")
        if metadata is not None:
            index = evidence.get("metadata_row")
            if not isinstance(index, int) or not 0 <= index < len(metadata):
                raise ValueError(f"Invalid metadata row in {group_id}")
            source = metadata[index]
            if (source.get("doc") != evidence["doc"]
                    or str(source.get("section_id")) != evidence["section_id"]
                    or _normalize(evidence["text"]) not in _normalize(source["text"])):
                raise ValueError(f"Reference evidence changed in {group_id}")
        if sorted(claim["gold"] for claim in claims) != sorted(LABELS):
            raise ValueError(f"{group_id} must have one case for each NLI label")
        for claim in claims:
            if any(not isinstance(claim.get(key), str) or not claim[key].strip()
                   for key in ("id", "claim", "reason")):
                raise ValueError(f"Incomplete claim in {group_id}")
            if claim["id"] in ids:
                raise ValueError(f"Duplicate claim id: {claim['id']}")
            ids.add(claim["id"])
            cases.append(dict(claim, group_id=group_id, evidence=dict(evidence)))
    return cases


def _ratio(num, den):
    return round(num / den, 6) if den else None


def summarize(rows):
    """Binary support acceptance; separately report NLI's three-way verdicts."""
    if not rows:
        raise ValueError("Cannot summarize an empty benchmark")
    tp = sum(r["gold"] == "supported" and r["accepted"] for r in rows)
    fp = sum(r["gold"] != "supported" and r["accepted"] for r in rows)
    tn = sum(r["gold"] != "supported" and not r["accepted"] for r in rows)
    fn = sum(r["gold"] == "supported" and not r["accepted"] for r in rows)
    by_label = {}
    for label in LABELS:
        subset = [r for r in rows if r["gold"] == label]
        accepted = sum(r["accepted"] for r in subset)
        by_label[label] = {"n": len(subset), "accepted": accepted,
                           "acceptance_rate": _ratio(accepted, len(subset))}
    latencies = [r["latency_s"] for r in rows]
    result = {
        "n": len(rows), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "decision_accuracy": _ratio(tp + tn, len(rows)),
        "support_precision": _ratio(tp, tp + fp),
        "support_recall": _ratio(tp, tp + fn),
        "support_f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_discovery_rate": _ratio(fp, tp + fp),
        "by_gold_label": by_label,
        "p50_latency_s": round(_percentile(latencies, 0.5), 6),
        "p95_latency_s": round(_percentile(latencies, 0.95), 6),
    }
    if all("verdict" in r for r in rows):
        predictions = (*LABELS, "unchecked")
        result["nli_label_accuracy"] = _ratio(sum(r["gold"] == r["verdict"] for r in rows), len(rows))
        result["nli_confusion"] = {
            label: {pred: sum(r["gold"] == label and r["verdict"] == pred for r in rows)
                    for pred in predictions}
            for label in LABELS
        }
    return result


def _verify(agent, mode, case, threshold):
    result = agent.verify(case["claim"], [dict(case["evidence"])], threshold=threshold)
    expected_mode = "nli" if mode == "nli" else "similarity"
    if result.get("mode") != expected_mode:
        raise RuntimeError(f"{mode} silently used another verifier mode")
    if result["num_claims"] != 1 or result["refused"]:
        raise ValueError(f"Expected exactly one checked claim for {case['id']}")
    row = {
        "id": case["id"], "group_id": case["group_id"],
        "gold": case["gold"], "accepted": bool(result["is_faithful"]),
        "score": float(result["score"]),
    }
    if mode == "nli":
        details = result.get("claim_details", [])
        if len(details) != 1 or details[0]["status"] not in (*LABELS, "unchecked"):
            raise ValueError(f"Missing NLI claim verdict for {case['id']}")
        row["verdict"] = details[0]["status"]
    return row


def evaluate_modes(cases, agents, *, threshold=0.55, warmup=1, clock=perf_counter):
    """Evaluate identical frozen inputs, with rotated mode order and untimed warmup."""
    names = list(agents)
    if not names or any(name not in MODES for name in names):
        raise ValueError("Choose known verification modes")
    if not cases or warmup < 0 or not 0 <= threshold <= 1:
        raise ValueError("Expected cases, nonnegative warmup and threshold in [0, 1]")
    for name in names:
        for case in cases[:warmup]:
            _verify(agents[name], name, case, threshold)

    rows = {name: [] for name in names}
    for i, case in enumerate(cases):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = clock()
            row = _verify(agents[name], name, case, threshold)
            row["latency_s"] = clock() - start
            rows[name].append(row)
    return {name: {"summary": summarize(rows[name]), "results": rows[name]} for name in names}



def compare_decisions(baseline, challenger):
    """Count improvements and regressions on the same individual claims."""
    base_by_id = {row["id"]: row for row in baseline}
    other_by_id = {row["id"]: row for row in challenger}
    if (len(base_by_id) != len(baseline) or len(other_by_id) != len(challenger)
            or base_by_id.keys() != other_by_id.keys()):
        raise ValueError("Comparison requires identical unique case ids")
    counts = {"both_correct": 0, "challenger_wins": 0,
              "challenger_losses": 0, "both_wrong": 0}
    for case_id, base in base_by_id.items():
        other = other_by_id[case_id]
        if base["gold"] != other["gold"]:
            raise ValueError(f"Mismatched gold label for {case_id}")
        expected = base["gold"] == "supported"
        a, b = base["accepted"] == expected, other["accepted"] == expected
        key = ("both_correct" if a and b else "challenger_wins" if b
               else "challenger_losses" if a else "both_wrong")
        counts[key] += 1
    counts["net_correct_decisions"] = counts["challenger_wins"] - counts["challenger_losses"]
    return counts


def load_agents(modes, config, embedding_device):
    """Do not silently substitute lexical verification for requested models."""
    options = config["verification"]
    agents = {}
    for mode in modes:
        if mode == "lexical":
            agents[mode] = VerificationAgent()
        elif mode == "similarity":
            from ..ingestion.embedder import Embedder

            embedder = Embedder(config["models"]["embedding"]["name"], device=embedding_device)
            agents[mode] = VerificationAgent(embedder=embedder)
        elif mode == "nli":
            # Each case has exactly one evidence excerpt, so no embedding-based
            # evidence selection is needed. Keep the same premise for both modes.
            agent = VerificationAgent(
                mode="nli", nli_model=options["nli_model"],
                pair_budget=options.get("nli_pair_budget", 10),
                nli_confidence=options.get("nli_confidence", 0.70),
            )
            if agent.mode != "nli":
                raise RuntimeError("NLI initialization failed; refusing lexical fallback")
            agents[mode] = agent
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return agents


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/evaluation/verification_claims.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--out", type=Path, default=Path("data/results/local/verification_benchmark.json"))
    parser.add_argument("--embedding-device", default=None)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"Choose a new output file: {args.out}")
    if len(args.modes) != len(set(args.modes)):
        raise ValueError("Verification modes must be distinct")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    metadata_path = Path(config["paths"]["index_dir"]) / "main_meta.json"
    cases = load_claims(args.dataset, json.loads(metadata_path.read_text(encoding="utf-8")))
    threshold = args.threshold if args.threshold is not None else config["verification"]["faithfulness_threshold"]
    if not 0 <= threshold <= 1 or args.warmup < 0:
        raise ValueError("Expected threshold in [0, 1] and nonnegative warmup")
    device = args.embedding_device or config["models"]["embedding"].get("device") or "cpu"
    agents = load_agents(args.modes, config, device)
    report = {
        "dataset": str(args.dataset),
        "dataset_sha256": file_sha256(args.dataset),
        "metadata_sha256": file_sha256(metadata_path),
        "config_sha256": file_sha256(args.config),
        "threshold": threshold,
        "nli_model": config["verification"]["nli_model"] if "nli" in agents else None,
        "nli_confidence": config["verification"].get("nli_confidence", 0.70) if "nli" in agents else None,
        "nli_pair_budget": config["verification"].get("nli_pair_budget", 10) if "nli" in agents else None,
        "embedding_model": config["models"]["embedding"]["name"] if "similarity" in agents else None,
        "embedding_device": agents["similarity"].embedder.device if "similarity" in agents else None,
        "warmup_cases_per_mode": min(args.warmup, len(cases)),
        "platform": platform.platform(),
        "modes": evaluate_modes(cases, agents, threshold=threshold, warmup=args.warmup),
    }
    if "similarity" in agents and "nli" in agents:
        report["nli_vs_similarity"] = compare_decisions(
            report["modes"]["similarity"]["results"], report["modes"]["nli"]["results"]
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for name, result in report["modes"].items():
        s = result["summary"]
        print(f"{name:10} accuracy={s['decision_accuracy']:.1%} "
              f"FPR={s['false_positive_rate']:.1%} "
              f"p50={s['p50_latency_s']:.6f}s p95={s['p95_latency_s']:.6f}s")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
