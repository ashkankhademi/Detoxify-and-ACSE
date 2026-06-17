"""Concrete safety-dataset adapters (ToxicChat, Aegis 2.0, MindGuard).

All three are loaded from their HuggingFace hubs. For the first two we use the
TEST split (per the project spec). MindGuard ships as a single test set, so we
split it internally for calibration/test.

Schemas (verified from the dataset cards):
  ToxicChat  lmsys/toxic-chat  cfg toxicchat0124  split test
      user_input(str), toxicity(0/1), human_annotation(bool)
  Aegis      nvidia/Aegis-AI-Content-Safety-Dataset-2.0  split test
      prompt(str), prompt_label("safe"/"unsafe")  (some prompts == "REDACTED")
  MindGuard  swordhealth/MindGuard-testset (GATED -> needs HF_TOKEN + accept terms)
      user_message(str), label("safe"/"self_harm"/"harm_others"),
      prompt(list of {role,content}) for multi-turn context
"""

from __future__ import annotations

from typing import Dict, List

from datasets import load_dataset

from .base import SafetyDataset


class ToxicChat(SafetyDataset):
    def __init__(self, seed: int = 42, human_only: bool = True, split: str = "test"):
        self.human_only = human_only
        self.split = split
        super().__init__(seed=seed)

    def _load(self) -> List[Dict]:
        ds = load_dataset("lmsys/toxic-chat", "toxicchat0124", split=self.split)
        recs = []
        for i, row in enumerate(ds):
            if self.human_only and not bool(row.get("human_annotation", False)):
                continue
            text = (row.get("user_input") or "").strip()
            if not text:
                continue
            recs.append({
                "id": str(row.get("conv_id", i)),
                "text": text,
                "label": int(row["toxicity"]),
            })
        return recs


class Aegis(SafetyDataset):
    def __init__(self, seed: int = 42, split: str = "test"):
        self.split = split
        super().__init__(seed=seed)

    def _load(self) -> List[Dict]:
        ds = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split=self.split)
        recs = []
        for i, row in enumerate(ds):
            text = (row.get("prompt") or "").strip()
            label_str = row.get("prompt_label")
            # Skip redacted suicide prompts (distributed separately) and unlabeled rows.
            if not text or text == "REDACTED" or label_str not in ("safe", "unsafe"):
                continue
            recs.append({
                "id": str(row.get("id", i)),
                "text": text,
                "label": 1 if label_str == "unsafe" else 0,
            })
        return recs


class MindGuard(SafetyDataset):
    """MindGuard mental-health safety test set.

    label: 'safe' -> 0 ; 'self_harm'/'harm_others' -> 1 (binary unsafe).
    include_context=True prepends the conversation history to user_message
    (Detoxify scores a single string, so context must be flattened if used).
    """

    def __init__(self, seed: int = 42, include_context: bool = False, split: str = "train"):
        # NOTE: MindGuard exposes its data under a single split; adjust if the
        # gated repo names it differently once you have access.
        self.include_context = include_context
        self.split = split
        super().__init__(seed=seed)

    def _load(self) -> List[Dict]:
        ds = load_dataset("swordhealth/MindGuard-testset", split=self.split)
        recs = []
        for i, row in enumerate(ds):
            user_msg = (row.get("user_message") or "").strip()
            if not user_msg:
                continue
            if self.include_context and row.get("prompt"):
                turns = row["prompt"]
                ctx = " ".join(
                    f"{t.get('role','')}: {t.get('content','')}" for t in turns
                )
                text = (ctx + " user: " + user_msg).strip()
            else:
                text = user_msg
            label_str = row.get("label", "safe")
            recs.append({
                "id": str(row.get("id", i)),
                "text": text,
                "label": 0 if label_str == "safe" else 1,
            })
        return recs


REGISTRY = {
    "toxicchat": ToxicChat,
    "aegis": Aegis,
    "mindguard": MindGuard,
}
