"""ACSE + Detoxify orchestrator.

Runs one (dataset, scenario) combination end-to-end:
  load data -> build Detoxify UQ producer(s) -> for each prompt build an
  embedding cloud -> ACSE clustering -> adaptive inflation -> conformal
  calibration (on D_cal) / inference (on D_test) -> metrics.

Scenarios:
  mc           : Variant 1. MC-Dropout embedding cloud from ONE Detoxify model.
  ensemble     : baseline. One pass per ensemble member.
  mc_ensemble  : combination. MC passes per ensemble member.

Examples
--------
# Variant 1 (MC dropout) on ToxicChat:
python run_acse_detoxify.py --dataset toxicchat --scenario mc \
    --model unbiased --n-passes 10 --alpha 0.10 --device cuda

# Ensemble baseline (heterogeneous hub models -> score-space cloud):
python run_acse_detoxify.py --dataset toxicchat --scenario ensemble \
    --ensemble-models unbiased multilingual unbiased-small --alpha 0.10

# Homogeneous deep ensemble from independently trained checkpoints:
python run_acse_detoxify.py --dataset toxicchat --scenario ensemble \
    --model unbiased --ensemble-checkpoints m1.ckpt m2.ckpt m3.ckpt

# Combination (MC + homogeneous ensemble):
python run_acse_detoxify.py --dataset toxicchat --scenario mc_ensemble \
    --model unbiased --ensemble-checkpoints m1.ckpt m2.ckpt m3.ckpt --n-passes 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from detoxify import Detoxify
from acse import SemanticClusterer, AdaptiveUncertaintyEngine, ConformalEngine
from bridge import (
    DetoxifyUQ,
    EmbeddingCloudProducer,
    cluster_cloud,
    compute_safety_error_labels,
    evaluate,
)
from data import REGISTRY


# ----------------------------------------------------------------------------- #
# Producer / member construction
# ----------------------------------------------------------------------------- #
def build_members(args) -> tuple:
    """Return (primary, members) DetoxifyUQ objects for the chosen scenario."""
    primary, members = None, None

    if args.scenario == "mc":
        primary = DetoxifyUQ(Detoxify(args.model, device=args.device))
        return primary, None

    # ensemble / mc_ensemble
    if args.ensemble_checkpoints:
        # Homogeneous deep ensemble: same arch, different trained checkpoints.
        members = [
            DetoxifyUQ(Detoxify(args.model, checkpoint=ckpt, device=args.device))
            for ckpt in args.ensemble_checkpoints
        ]
    else:
        # Heterogeneous ensemble from hub model types.
        members = [
            DetoxifyUQ(Detoxify(mt, device=args.device)) for mt in args.ensemble_models
        ]
    return None, members


def resolve_representation(args, members) -> str:
    """Pick the cloud representation, auto-falling-back to score-space for a
    heterogeneous ensemble (different architectures cannot share embedding geometry)."""
    rep = args.representation
    if args.scenario in ("ensemble", "mc_ensemble") and rep != "score":
        dims = {m.embedding_dim for m in members}
        names = {tuple(m.class_names) for m in members}
        if len(dims) > 1 or len(names) > 1:
            print("[orchestrator] Heterogeneous ensemble detected -> "
                  "falling back to representation='score'. "
                  "Use --ensemble-checkpoints (homogeneous) for an embedding-level cloud.")
            rep = "score"
    return rep


# ----------------------------------------------------------------------------- #
# Per-record processing
# ----------------------------------------------------------------------------- #
def process_records(records, producer, clusterer, primary, members, threshold):
    """Build cloud + clustering_data + safety labels for each record."""
    out = []
    for rec in tqdm(records, desc="processing"):
        cloud = producer.produce(rec["text"], primary=primary, members=members)
        cdata = cluster_cloud(cloud, clusterer)
        labels = compute_safety_error_labels(cloud, cdata, rec["label"], threshold)
        out.append({"rec": rec, "clustering_data": cdata, **labels})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="ACSE + Detoxify (MC / ensemble / combination)")
    p.add_argument("--dataset", required=True, choices=list(REGISTRY.keys()))
    p.add_argument("--scenario", required=True, choices=["mc", "ensemble", "mc_ensemble"])
    p.add_argument("--model", default="unbiased",
                   help="Detoxify model type for mc / homogeneous ensemble")
    p.add_argument("--ensemble-models", nargs="*",
                   default=["unbiased", "multilingual", "unbiased-small"],
                   help="Hub model types for a heterogeneous ensemble")
    p.add_argument("--ensemble-checkpoints", nargs="*", default=None,
                   help="Independently trained checkpoints for a HOMOGENEOUS deep ensemble")
    p.add_argument("--representation", default="augmented",
                   choices=["augmented", "embedding", "score"])
    p.add_argument("--n-passes", type=int, default=10)
    p.add_argument("--score-weight", type=float, default=1.0,
                   help="Weight of the score block in the augmented embedding (tune this)")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Toxicity decision threshold for correctness labels")
    p.add_argument("--epsilon", type=float, default=0.35, help="HAC cut threshold")
    p.add_argument("--gamma", type=float, default=0.75, help="tau_ref quantile")
    p.add_argument("--n-cal", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--human-only", action="store_true", help="ToxicChat: human-annotated rows only")
    p.add_argument("--mindguard-context", action="store_true",
                   help="MindGuard: prepend conversation context to the user turn")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    # 1) Data
    ds_kwargs = {"seed": args.seed}
    if args.dataset == "toxicchat":
        ds_kwargs["human_only"] = args.human_only
    if args.dataset == "mindguard":
        ds_kwargs["include_context"] = args.mindguard_context
    dataset = REGISTRY[args.dataset](**ds_kwargs)
    print(f"[data] {args.dataset}: {len(dataset.records)} records, "
          f"label dist={dataset.label_distribution()}")
    cal_raw, test_raw = dataset.get_splits(n_cal=args.n_cal, n_test=args.n_test)
    print(f"[data] cal={len(cal_raw)}  test={len(test_raw)}")

    # 2) Producers
    primary, members = build_members(args)
    representation = resolve_representation(args, members) if members else args.representation
    producer = EmbeddingCloudProducer(
        scenario=args.scenario,
        n_passes=args.n_passes,
        score_weight=args.score_weight,
        representation=representation,
    )

    # 3) ACSE engines
    clusterer = SemanticClusterer(epsilon=args.epsilon)
    uengine = AdaptiveUncertaintyEngine(gamma=args.gamma)   # equal weights by default
    cengine = ConformalEngine(alpha=args.alpha)

    # 4) Calibration
    print("\n[calibration] building clouds ...")
    cal = process_records(cal_raw, producer, clusterer, primary, members, args.threshold)
    uengine.fit_calibration_stats([c["clustering_data"] for c in cal])
    cal_proc = []
    for c in cal:
        inf = uengine.compute_inflated_score(c["clustering_data"])
        cal_proc.append({
            "u_hat": inf["u_hat"],
            "soft_assignments": c["clustering_data"]["soft_assignments"],
            "probs": c["clustering_data"]["probs"],
            "error_label_prompt": c["error_label_prompt"],
            "error_labels_response": c["error_labels_response"],
        })
    cengine.calibrate(cal_proc)
    print(f"[calibration] tau_hat={cengine.tau_hat:.4f}  q_hat={cengine.q_hat:.4f}")

    # 5) Inference
    print("\n[inference] building clouds ...")
    test = process_records(test_raw, producer, clusterer, primary, members, args.threshold)
    u_hats, prompt_errors, decisions, set_sizes = [], [], [], []
    for c in test:
        inf = uengine.compute_inflated_score(c["clustering_data"])
        pred = cengine.predict({
            "u_hat": inf["u_hat"],
            "soft_assignments": c["clustering_data"]["soft_assignments"],
            "probs": c["clustering_data"]["probs"],
        })
        u_hats.append(inf["u_hat"])
        prompt_errors.append(c["error_label_prompt"])
        decisions.append(pred["accepted"])
        set_sizes.append(len(pred["prediction_set_indices"]))

    # 6) Metrics
    metrics = evaluate(
        np.array(u_hats), np.array(prompt_errors),
        np.array(decisions), np.array(set_sizes), args.alpha,
    )
    result = {
        "dataset": args.dataset,
        "scenario": args.scenario,
        "representation": representation,
        "alpha": args.alpha,
        "n_cal": len(cal_raw),
        "n_test": len(test_raw),
        "metrics": metrics,
    }
    print("\n=== RESULT ===")
    print(json.dumps(result, indent=2))

    out = args.out or f"results/{args.dataset}_{args.scenario}_alpha{args.alpha}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
