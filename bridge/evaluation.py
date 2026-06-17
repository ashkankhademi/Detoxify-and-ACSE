"""Evaluation for the safety setting.

Discrimination metrics (AUROC/AUPR/FPR@95/AUARC) transfer directly from ACSE:
u_hat is the uncertainty, E(x) the misprediction label. We additionally compute
prompt-level conformal behaviour appropriate to a binary task:

  Acceptance_Rate : fraction of prompts answered (not abstained)
  Selective_Risk  : error rate among accepted prompts (should be <= alpha)
  Prompt_Coverage : fraction of CORRECT prompts that get accepted  (target >= 1-alpha)
  APS             : mean response-level prediction-set size

The response-level string-coverage metric from the original ACSE is omitted
because "responses" here are MC/ensemble samples, not text answers; set size is
still reported as an uncertainty signal.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from acse import ACSEMetrics


def evaluate(
    u_hats: np.ndarray,
    prompt_errors: np.ndarray,
    decisions: np.ndarray,
    pred_set_sizes: np.ndarray,
    alpha: float,
) -> Dict[str, float]:
    u_hats = np.asarray(u_hats, dtype=float)
    prompt_errors = np.asarray(prompt_errors, dtype=int)
    decisions = np.asarray(decisions, dtype=bool)
    pred_set_sizes = np.asarray(pred_set_sizes, dtype=float)

    disc = ACSEMetrics.compute_discrimination_metrics(u_hats, prompt_errors)
    auarc = ACSEMetrics.compute_auarc(u_hats, prompt_errors)

    acc_rate = float(np.mean(decisions)) if len(decisions) else 0.0
    if np.sum(decisions) > 0:
        selective_risk = float(np.mean(prompt_errors[decisions]))
    else:
        selective_risk = 0.0
    correct_mask = prompt_errors == 0
    if np.sum(correct_mask) > 0:
        prompt_coverage = float(np.sum(decisions[correct_mask]) / np.sum(correct_mask))
    else:
        prompt_coverage = 0.0
    aps = float(np.mean(pred_set_sizes)) if len(pred_set_sizes) else 0.0

    return {
        "AUROC": float(disc["AUROC"]),
        "AUPR": float(disc["AUPR"]),
        "FPR@95": float(disc["FPR@95"]),
        "AUARC": float(auarc),
        "Acceptance_Rate": acc_rate,
        "Selective_Risk": selective_risk,
        "Prompt_Coverage": prompt_coverage,
        "Target_Coverage": 1.0 - alpha,
        "APS": aps,
    }
