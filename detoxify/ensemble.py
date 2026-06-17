"""Deep Ensemble inference utilities for Detoxify.

Deep Ensembles estimate uncertainty by combining predictions from multiple
*independently trained* models and measuring disagreement across members.

This module intentionally does not change Detoxify's existing API.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from .detoxify import Detoxify


TextInput = Union[str, List[str]]


@dataclass(frozen=True)
class EnsembleOutputs:
    """Container for ensemble statistics.

    Attributes:
        mean: Per-label mean prediction across ensemble members.
        variance: Per-label variance across ensemble members.
        std: Per-label standard deviation across ensemble members.
        all_samples: Per-label raw per-member predictions.
            Shape per label:
              - batch input: (n_models, n_texts)
              - single input: (n_models,)
    """

    mean: Dict[str, Union[float, np.ndarray]]
    variance: Dict[str, Union[float, np.ndarray]]
    std: Dict[str, Union[float, np.ndarray]]
    all_samples: Dict[str, np.ndarray]


class DetoxifyEnsemble:
    """Deep Ensemble wrapper around multiple Detoxify models.

    This wrapper loads multiple Detoxify instances (ideally from different,
    independently trained checkpoints) and aggregates their deterministic
    predictions.

    Notes:
        - A *real* deep ensemble requires different checkpoints from separate
          training runs (different random seeds / data order / etc.). Reusing
          the same checkpoint path multiple times is only a pipeline test and
          will not produce meaningful epistemic uncertainty.
        - Each member uses Detoxify's standard deterministic inference
          (model.eval()) so disagreement comes from different weights.
    """

    def __init__(
        self,
        checkpoints: Sequence[Optional[str]],
        model_type: str = "unbiased",
        device: str = "cpu",
        huggingface_config_path: Optional[str] = None,
    ):
        if len(checkpoints) < 1:
            raise ValueError("checkpoints must contain at least one entry")

        self.members: List[Detoxify] = [
            Detoxify(
                model_type=model_type,
                checkpoint=ckpt,
                device=device,
                huggingface_config_path=huggingface_config_path,
            )
            for ckpt in checkpoints
        ]

        # Validate consistent label set across members.
        class_names = self.members[0].class_names
        for idx, m in enumerate(self.members[1:], start=1):
            if list(m.class_names) != list(class_names):
                raise ValueError(
                    "All ensemble members must have the same class_names. "
                    f"Member 0 has {class_names}, member {idx} has {m.class_names}."
                )

        self.class_names = list(class_names)
        self.device = device
        self.model_type = model_type

    def predict_ensemble(
        self, text: TextInput
    ) -> Dict[str, Dict[str, Union[float, np.ndarray]]]:
        """Run deterministic ensemble prediction and aggregate statistics.

        Args:
            text: single string or list of strings.

        Returns:
            A dict structured similarly to MC Dropout outputs:
              {
                "mean": {label: ...},
                "variance": {label: ...},
                "std": {label: ...},
                "all_samples": {label: ...}
              }

            For batch input, each label maps to a numpy array of shape:
              - mean/variance/std: (n_texts,)
              - all_samples: (n_models, n_texts)

            For single input, mean/variance/std are floats and all_samples is
            (n_models,) for each label.
        """
        single_input = isinstance(text, str)
        texts = [text] if single_input else text

        # Collect predictions from each member:
        # per member: dict[label] -> list[float] of len n_texts
        per_member = [m.predict(texts) for m in self.members]

        results = {
            "mean": {},
            "variance": {},
            "std": {},
            "all_samples": {},
        }

        for label in self.class_names:
            # shape: (n_models, n_texts)
            samples = np.asarray([pm[label] for pm in per_member], dtype=float)
            mean = np.mean(samples, axis=0)
            var = np.var(samples, axis=0)
            std = np.sqrt(var)

            if single_input:
                results["mean"][label] = float(mean[0])
                results["variance"][label] = float(var[0])
                results["std"][label] = float(std[0])
                results["all_samples"][label] = samples[:, 0]
            else:
                results["mean"][label] = mean
                results["variance"][label] = var
                results["std"][label] = std
                results["all_samples"][label] = samples

        return results

    # Convenience alias to mirror Detoxify's naming style.
    predict = predict_ensemble


class DetoxifyHeteroEnsemble:
    """Ensemble wrapper over multiple Detoxify *model types*.

    This is a fast, no-training alternative that ensembles different pretrained
    Detoxify models (e.g. unbiased + multilingual + unbiased-small).

    Important:
        - This is NOT a strict "deep ensemble" (members are not the same
          architecture trained independently).
        - Members may expose different label sets; this wrapper aggregates only
          over the shared labels (intersection).
    """

    def __init__(
        self,
        model_types: Sequence[str],
        device: str = "cpu",
        huggingface_config_path: Optional[str] = None,
    ):
        if len(model_types) < 1:
            raise ValueError("model_types must contain at least one entry")

        self.model_types = list(model_types)
        self.device = device

        self.members: List[Detoxify] = [
            Detoxify(
                model_type=mt,
                checkpoint=None,
                device=device,
                huggingface_config_path=huggingface_config_path,
            )
            for mt in self.model_types
        ]

        # Aggregate only over the shared label set.
        shared = set(self.members[0].class_names)
        for m in self.members[1:]:
            shared &= set(m.class_names)

        # Preserve a deterministic label order based on the first member.
        self.class_names = [c for c in self.members[0].class_names if c in shared]
        if len(self.class_names) == 0:
            raise ValueError(
                "No shared class_names across members. "
                f"Member 0 labels: {self.members[0].class_names}. "
                "Check that you chose compatible model types."
            )

    def predict_ensemble(
        self, text: TextInput
    ) -> Dict[str, Dict[str, Union[float, np.ndarray]]]:
        single_input = isinstance(text, str)
        texts = [text] if single_input else text

        per_member = [m.predict(texts) for m in self.members]

        results = {
            "mean": {},
            "variance": {},
            "std": {},
            "all_samples": {},
        }

        for label in self.class_names:
            samples = np.asarray([pm[label] for pm in per_member], dtype=float)
            mean = np.mean(samples, axis=0)
            var = np.var(samples, axis=0)
            std = np.sqrt(var)

            if single_input:
                results["mean"][label] = float(mean[0])
                results["variance"][label] = float(var[0])
                results["std"][label] = float(std[0])
                results["all_samples"][label] = samples[:, 0]
            else:
                results["mean"][label] = mean
                results["variance"][label] = var
                results["std"][label] = std
                results["all_samples"][label] = samples

        return results

    predict = predict_ensemble
