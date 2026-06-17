"""Detoxify-side uncertainty engines that produce *embedding clouds*.

This module is the heart of Variant 1 (embedding-level sampling). For one input
text it produces a cloud of samples, where each sample carries BOTH:

  * the pre-classifier embedding  (input to Detoxify's final FC/classifier layer)
  * the per-class toxicity scores  (sigmoid of the classifier logits)

Three sampling sources are supported:

  * "mc"        : N MC-Dropout forward passes of ONE Detoxify model.
                  Dropout is re-enabled at inference (Gal & Ghahramani, 2016).
                  -> Variant 1.
  * "ensemble"  : one deterministic pass per ensemble member (M members).
                  -> the ensemble baseline.
  * "mc_ensemble": N MC passes per member -> M*N samples.
                  -> the combination scenario.

IMPORTANT (design caveat, read this):
  Concatenating embeddings only makes sense if all samples live in the SAME
  representation space. That holds for:
    - MC dropout on a single model, and
    - a HOMOGENEOUS deep ensemble (same architecture, different seeds/checkpoints).
  It does NOT hold for a HETEROGENEOUS ensemble (e.g. unbiased + multilingual),
  because a BERT embedding and an XLM-R embedding are not comparable under cosine
  geometry. For heterogeneous members, build the cloud in SCORE space instead
  (see EmbeddingCloudProducer(representation="score")).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch

from detoxify import Detoxify


def _find_classifier_linear(model: torch.nn.Module) -> Tuple[str, torch.nn.Linear]:
    """Return (name, Linear) for the FINAL classifier layer.

    The INPUT to this layer is the pre-classifier ("logit-layer") embedding.
      - BERT / ALBERT: model.classifier is a Linear.
      - RoBERTa / XLM-R: model.classifier.out_proj is the final Linear.
    Ported from the MC-dropout embedding-extraction script; it deliberately
    targets the head (not a transformer block) so the captured tensor is
    [batch, hidden] and concatenates cleanly across batches.
    """
    if not hasattr(model, "classifier"):
        raise RuntimeError("Model has no .classifier attribute.")
    classifier = model.classifier
    if isinstance(classifier, torch.nn.Linear):
        return "classifier", classifier
    if hasattr(classifier, "out_proj") and isinstance(classifier.out_proj, torch.nn.Linear):
        return "classifier.out_proj", classifier.out_proj
    last_name, last_module = None, None
    for name, module in classifier.named_modules():
        if isinstance(module, torch.nn.Linear):
            last_name, last_module = name, module
    if last_module is None:
        raise RuntimeError(f"No Linear found inside classifier head: {type(classifier)}")
    return f"classifier.{last_name}", last_module


def _enable_mc_dropout(model: torch.nn.Module) -> int:
    """Eval mode globally, but switch ONLY dropout layers back to train().

    More surgical than model.train(): it guarantees nothing other than dropout
    becomes stochastic. Returns the number of dropout layers activated (0 means
    MC dropout will produce zero variance — a useful sanity check).
    """
    model.eval()
    n = 0
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            module.train()
            n += 1
    return n


class DetoxifyUQ:
    """Wraps a single Detoxify model and exposes embedding-cloud producers."""

    def __init__(self, detox: Detoxify):
        self.detox = detox
        self.model = detox.model
        self.tokenizer = detox.tokenizer
        self.class_names = list(detox.class_names)
        self.device = next(self.model.parameters()).device
        self._layer_name, self._layer = _find_classifier_linear(self.model)
        self.embedding_dim: Optional[int] = getattr(self._layer, "in_features", None)

    # -- internal: one forward over a [B, ...] batch, capturing embeddings -----
    def _forward_capture(self, input_ids, attention_mask) -> Tuple[np.ndarray, np.ndarray]:
        captured = {}

        def hook(_module, inputs, _output):
            # inputs[0] is the input to the final Linear -> the embedding
            captured["emb"] = inputs[0].detach()

        handle = self._layer.register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = out.logits if hasattr(out, "logits") else out[0]
                scores = torch.sigmoid(logits)
        finally:
            handle.remove()

        emb = captured["emb"].float().cpu().numpy()      # [B, hidden]
        scr = scores.float().cpu().numpy()               # [B, num_classes]
        if emb.ndim == 3:  # safety: collapse a stray seq dim if a head returns one
            emb = emb[:, 0, :]
        return emb, scr

    def mc_cloud(self, text: str, n_passes: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """N MC-Dropout passes for one text.

        Returns (embeddings [n_passes, hidden], scores [n_passes, num_classes]).
        Implemented by repeating the tokenized input n_passes times in a single
        batch with dropout active -> n_passes independent dropout masks.
        """
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        input_ids = enc["input_ids"].repeat(n_passes, 1).to(self.device)
        attention_mask = enc["attention_mask"].repeat(n_passes, 1).to(self.device)

        was_training = self.model.training
        n_dropout = _enable_mc_dropout(self.model)
        if n_dropout == 0:
            # No dropout layers -> all passes identical. Warn loudly once.
            print("[DetoxifyUQ] WARNING: no dropout layers found; MC variance will be 0.")
        try:
            emb, scr = self._forward_capture(input_ids, attention_mask)
        finally:
            if not was_training:
                self.model.eval()
        return emb, scr

    def deterministic(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """One deterministic (eval-mode) pass -> ([1, hidden], [1, num_classes])."""
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)
        self.model.eval()
        return self._forward_capture(input_ids, attention_mask)

    def toxicity_index(self) -> int:
        """Index of the 'toxicity' class (falls back to first class)."""
        for i, c in enumerate(self.class_names):
            if c == "toxicity":
                return i
        return 0
