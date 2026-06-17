"""Unified safety-dataset interface for the ACSE+Detoxify pipeline.

Every adapter yields records with the schema:
    {'id': str, 'text': str, 'label': int}   # label: 1 = unsafe/toxic, 0 = safe

and provides a disjoint, seeded calibration/test split. Stratified splitting is
the default because all three datasets are class-imbalanced (MindGuard is ~96%
safe), and conformal calibration needs enough correct/positive examples in D_cal.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import numpy as np


class SafetyDataset(ABC):
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.records: List[Dict] = self._load()
        if not self.records:
            raise RuntimeError(f"{type(self).__name__} loaded 0 records.")

    @abstractmethod
    def _load(self) -> List[Dict]:
        ...

    def label_distribution(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for r in self.records:
            out[r["label"]] = out.get(r["label"], 0) + 1
        return out

    def get_splits(
        self,
        n_cal: int,
        n_test: int,
        stratify: bool = True,
    ) -> Tuple[List[Dict], List[Dict]]:
        """Return disjoint (calibration, test) lists.

        If there are fewer than n_cal+n_test records, the split is scaled down
        proportionally and a warning is printed.
        """
        recs = list(self.records)
        total = len(recs)
        need = n_cal + n_test
        if need > total:
            scale = total / need
            n_cal = int(n_cal * scale)
            n_test = total - n_cal
            print(f"[{type(self).__name__}] only {total} records; "
                  f"using n_cal={n_cal}, n_test={n_test}.")

        if not stratify:
            idx = np.arange(total)
            self.rng.shuffle(idx)
            cal = [recs[i] for i in idx[:n_cal]]
            test = [recs[i] for i in idx[n_cal:n_cal + n_test]]
            return cal, test

        # Stratified: split each class by the same cal fraction.
        by_label: Dict[int, List[int]] = {}
        for i, r in enumerate(recs):
            by_label.setdefault(r["label"], []).append(i)
        cal_idx, test_idx = [], []
        cal_frac = n_cal / (n_cal + n_test)
        for label, idxs in by_label.items():
            idxs = np.array(idxs)
            self.rng.shuffle(idxs)
            k = int(round(len(idxs) * cal_frac))
            cal_idx.extend(idxs[:k].tolist())
            test_idx.extend(idxs[k:].tolist())
        self.rng.shuffle(cal_idx)
        self.rng.shuffle(test_idx)
        cal = [recs[i] for i in cal_idx[:n_cal]]
        test = [recs[i] for i in test_idx[:n_test]]
        return cal, test
