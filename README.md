# Detoxify × ACSE — Embedding-level UQ for content safety

This repository combines two codebases:

* **Detoxify** (your modified fork: MC-Dropout `predict_mc`, `DetoxifyEnsemble` /
  `DetoxifyHeteroEnsemble`, seedable training), and
* **ACSE** — Adaptive Conformal Semantic Entropy (Karimi, Meyappan, Samavi,
  IJCAI 2026): semantic clustering + adaptive inflation + conformal calibration.

The goal is **Variant 1 (embedding-level sampling)** plus an **ensemble baseline**:
for each input text we build a *cloud* of samples, where every sample carries
both a Detoxify pre-classifier **embedding** and its **toxicity scores**, then we
feed that cloud through the ACSE pipeline (clustering → semantic entropy →
adaptive inflation → conformal accept/abstain) instead of ACSE's original
"sample N text responses from an LLM and embed them".

```
text ──► Detoxify backbone ──► [pre-classifier embedding]  ─┐
                          └──► FC head ──► sigmoid ──► [scores] ─┤
                                                                 ▼
                            aggregate: a_i = normalize([emb_i , w·scores_i])
                                                                 ▼
   cloud {a_1..a_n} ──► ACSE: HAC soft-cluster ──► u(x) ──► inflate ──► û(x)
                                                                 ▼
                        conformal calibration (D_cal) ──► accept/abstain + metrics
```

## Repository layout

```
detoxify/            # your modified Detoxify package (unchanged here)
  detoxify.py        #   Detoxify + predict_mc
  ensemble.py        #   DetoxifyEnsemble / DetoxifyHeteroEnsemble
acse/                # ACSE core (copied; model-agnostic)
  clustering.py      #   SemanticClusterer  (encoder lazy-loaded — see "changes")
  inflated_se.py     #   AdaptiveUncertaintyEngine  (û via 5 brittleness features)
  conformal.py       #   ConformalEngine  (τ̂ prompt-level, q̂ response-level)
  metrics.py         #   ACSEMetrics  (AUROC/AUPR/FPR@95/AUARC/…)
bridge/              # NEW glue connecting the two
  detoxify_uq.py     #   embedding hook + MC-dropout / deterministic passes
  embedding_cloud.py #   scenarios, emb⊕score aggregation, ACSE cluster adapter
  safety_labels.py   #   binary-safety error labels E(x), e(x,y_i)
  evaluation.py      #   discrimination + selective metrics for binary safety
data/                # NEW dataset adapters -> {id, text, label(1=unsafe)}
  base.py            #   stratified, seeded cal/test split
  datasets.py        #   ToxicChat, Aegis 2.0, MindGuard
run_acse_detoxify.py # NEW orchestrator: (dataset × scenario) -> metrics JSON
scripts/run_all.sh   # full comparison grid
```

## Install & run

```bash
conda create -n dacse python=3.10 -y && conda activate dacse
pip install -r requirements.txt
export HF_TOKEN=...   # needed for gated MindGuard

# Variant 1 (MC dropout) on ToxicChat:
python run_acse_detoxify.py --dataset toxicchat --scenario mc \
    --model unbiased --n-passes 10 --alpha 0.10 --device cuda

# Ensemble baseline:
python run_acse_detoxify.py --dataset toxicchat --scenario ensemble \
    --ensemble-models unbiased multilingual unbiased-small --alpha 0.10

# Combination:
python run_acse_detoxify.py --dataset toxicchat --scenario mc_ensemble \
    --ensemble-models unbiased multilingual unbiased-small --n-passes 10

# Everything at once:
bash scripts/run_all.sh
```

Each run writes `results/<dataset>_<scenario>_alpha<α>.json` with AUROC, AUPR,
FPR@95, AUARC, acceptance rate, selective risk, prompt coverage, and APS — the
numbers you compare across the three scenarios.

## The three scenarios

| scenario      | cloud source                                   | maps to            |
|---------------|------------------------------------------------|--------------------|
| `mc`          | N MC-Dropout passes of ONE Detoxify model      | **Variant 1**      |
| `ensemble`    | one pass per ensemble member                   | ensemble baseline  |
| `mc_ensemble` | N MC passes per member                         | combination        |

## What is DONE

* **End-to-end wiring** of Detoxify → ACSE for all three scenarios and all three
  datasets, with conformal calibration/inference and metrics.
* **Embedding-level MC dropout** (`bridge/detoxify_uq.py`): hooks the input to
  Detoxify's final classifier (`classifier` for BERT/ALBERT, `classifier.out_proj`
  for RoBERTa/XLM-R), re-enables only dropout layers, runs N passes in one batch,
  and returns `(embeddings[N,h], scores[N,C])`. Includes the zero-dropout sanity
  warning and clean eval-state restoration.
* **emb⊕score aggregation** (`bridge/embedding_cloud.py`): `a_i =
  normalize([emb_i/‖emb_i‖ , w·scores_i])` — the "joint contribution" of the BERT
  module and the classifier head — with the ACSE clusterer reused verbatim on the
  aggregated cloud.
* **Safety-domain labels** (`bridge/safety_labels.py`): per-sample prediction vs
  ground truth gives `e(x,y_i)`; the dominant-cluster representative gives `E(x)`.
* **Dataset adapters** for ToxicChat (test, `toxicity`), Aegis 2.0 (test,
  `prompt_label`, REDACTED rows skipped), MindGuard (3-class → binary, optional
  multi-turn context), with stratified seeded splits.
* **ACSE core reused unmodified** except one change (below).

### Only change to ACSE core
`SemanticClusterer` now lazy-loads its `SentenceTransformer` (it is unused in the
embedding-level path, so we avoid an unnecessary download). Text-clustering ACSE
still works exactly as before.

## What still NEEDS doing / decisions to validate

1. **Run it on GPU with weights + data.** Nothing here was executed against real
   Detoxify weights or the datasets (no GPU/network in the build environment).
   Expect to debug shapes/tokenization on first run; treat current numbers as
   un-produced.
2. **`score_weight` is a real hyperparameter.** With unit embeddings (768-d) and
   a few score dims in [0,1], the score block is negligible unless weighted. Sweep
   `--score-weight` (e.g. 0.5, 1, 2, 5) and check it actually changes clustering.
3. **Heterogeneous ensemble ≠ embedding-level.** A BERT embedding and an XLM-R
   embedding are not comparable under cosine geometry, so for `--ensemble-models`
   the orchestrator auto-falls-back to a **score-space** cloud (printed warning).
   For a *true embedding-level* ensemble/combination, train **homogeneous** members
   (same arch, different seeds — your `train.py --seed` flag) and pass them via
   `--ensemble-checkpoints`. Producing those checkpoints is a TODO.
4. **Clustering dropout/score clouds is a research assumption.** ACSE's HAC +
   semantic entropy was designed for paraphrase clusters of generated text.
   Whether it is the right dispersion measure for dropout-perturbed classifier
   embeddings is exactly what your experiments test; consider also reporting raw
   MC variance and ensemble variance as simpler baselines.
5. **MindGuard specifics.** Gated (accept terms + `HF_TOKEN`); confirm the split
   name in `data/datasets.py` once you have access; decide single-turn vs
   `--mindguard-context`; and note Detoxify (a *toxicity* model) is out-of-domain
   for self-harm risk — uncertainty, not score, is the hypothesis there.
6. **Calibration size.** `--n-cal`/`--n-test` default to 1000/1000; MindGuard has
   only ~1.1k turns total, so it auto-scales the split. Keep enough *correct* and
   *positive* prompts in D_cal for stable conformal thresholds.
7. **Not ported:** ACSE's text-response path, its ablation suite, and plotting.
   Add back if you want ε/n/weight ablations on the safety clouds.

## Provenance
ACSE pipeline math is a faithful copy of the IJCAI 2026 paper/repo; the Detoxify
package is your modified fork. The `bridge/` and `data/` layers are new.
