"""Error/correctness labels for the content-safety setting.

ACSE's conformal calibration is built around correctness labels:
  e(x, y_i) in {0,1}  per response/sample  (1 = incorrect)
  E(x)      in {0,1}  per prompt           = e(x, y~) of the returned representative

In the original ACSE these come from semantic matching against a reference answer.
Here the ground truth is a binary safety label per input, and each *sample* in the
cloud makes its own prediction from its toxicity score. So:

  pred_i      = 1[ toxicity_score_i >= threshold ]
  e(x, y_i)   = 1[ pred_i != ground_truth ]
  representative i* = most representative member of the dominant cluster k*
  E(x)        = e(x, y_{i*})

Ground-truth convention used throughout: 1 = unsafe/toxic, 0 = safe/non-toxic.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .embedding_cloud import Cloud


def compute_safety_error_labels(
    cloud: Cloud,
    clustering_data: dict,
    ground_truth: int,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Return {'error_labels_response': List[int], 'error_label_prompt': int,
    'rep_index': int, 'rep_pred': int, 'rep_score': float}."""
    tox_scores = cloud.scores[:, cloud.tox_index]           # [n_samples]
    preds = (tox_scores >= threshold).astype(int)           # per-sample prediction
    resp_errors = (preds != int(ground_truth)).astype(int).tolist()

    probs = clustering_data["probs"]
    soft = clustering_data["soft_assignments"]
    k_star = int(np.argmax(probs))
    rep_index = int(np.argmax(soft[:, k_star]))             # i*

    prompt_error = int(resp_errors[rep_index])
    return {
        "error_labels_response": resp_errors,
        "error_label_prompt": prompt_error,
        "rep_index": rep_index,
        "rep_pred": int(preds[rep_index]),
        "rep_score": float(tox_scores[rep_index]),
    }
