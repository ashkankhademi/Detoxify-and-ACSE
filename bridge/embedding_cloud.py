"""Builds the per-input sample cloud and adapts it to the ACSE pipeline.

Scenario -> cloud:
  mc          : DetoxifyUQ.mc_cloud on one model              (Variant 1)
  ensemble    : one deterministic pass per ensemble member    (baseline)
  mc_ensemble : mc_cloud per member, stacked                  (combination)

Aggregation (the "joint contribution" step in Variant 1):
  For each sample we have an embedding e_i (hidden_dim) and a score vector
  s_i (num_classes). We L2-normalize e_i, append score_weight * s_i, and
  L2-normalize the result:
        a_i = normalize( [ e_i/||e_i|| ,  score_weight * s_i ] )
  so the BERT-module variation and the classifier-output variation jointly
  shape the cloud that ACSE clusters. score_weight is a KEY hyperparameter:
  with unit embeddings, score_weight ~ 1 makes the score block roughly
  comparable in magnitude to the embedding block. Tune it.

ACSE adapter:
  cluster_cloud(...) reuses SemanticClusterer's geometric steps (HAC, centroids,
  soft assignments, normalized semantic entropy) on the aggregated embeddings,
  returning exactly the dict that AdaptiveUncertaintyEngine and ConformalEngine
  expect: {u_x, embeddings, centroids, probs, cluster_ids, soft_assignments}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import numpy as np

from acse import SemanticClusterer

if TYPE_CHECKING:  # avoid importing torch just to build/cluster a cloud
    from .detoxify_uq import DetoxifyUQ


def _l2(x: np.ndarray, axis=-1, eps=1e-9) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


@dataclass
class Cloud:
    """One input's sample cloud."""
    embeddings: np.ndarray   # [n_samples, hidden]  (raw pre-classifier embeddings)
    scores: np.ndarray       # [n_samples, num_classes]  (sigmoid outputs)
    aggregated: np.ndarray   # [n_samples, hidden + num_classes] L2-normalized
    tox_index: int           # index of the 'toxicity' class within `scores`


class EmbeddingCloudProducer:
    """Produces an aggregated embedding cloud per text for a chosen scenario."""

    def __init__(
        self,
        scenario: str = "mc",                # "mc" | "ensemble" | "mc_ensemble"
        n_passes: int = 10,
        score_weight: float = 1.0,
        representation: str = "augmented",   # "augmented" | "embedding" | "score"
    ):
        assert scenario in {"mc", "ensemble", "mc_ensemble"}
        assert representation in {"augmented", "embedding", "score"}
        self.scenario = scenario
        self.n_passes = n_passes
        self.score_weight = score_weight
        self.representation = representation

    def _aggregate(self, emb: np.ndarray, scr: np.ndarray) -> np.ndarray:
        if self.representation == "embedding":
            return _l2(emb)
        if self.representation == "score":
            return _l2(scr)
        # "augmented": joint contribution of BERT module + classifier outputs
        emb_u = _l2(emb)
        block = np.concatenate([emb_u, self.score_weight * scr], axis=1)
        return _l2(block)

    def produce(
        self,
        text: str,
        primary: Optional[DetoxifyUQ] = None,
        members: Optional[List[DetoxifyUQ]] = None,
    ) -> Cloud:
        """Build the cloud for one text.

        primary : the single model used for "mc".
        members : list of DetoxifyUQ used for "ensemble"/"mc_ensemble".
        """
        emb_list, scr_list = [], []

        if self.scenario == "mc":
            assert primary is not None, "mc scenario needs `primary`"
            e, s = primary.mc_cloud(text, self.n_passes)
            emb_list.append(e)
            scr_list.append(s)
            tox_index = primary.toxicity_index()

        elif self.scenario == "ensemble":
            assert members, "ensemble scenario needs `members`"
            self._check_homogeneous(members)
            for m in members:
                e, s = m.deterministic(text)
                emb_list.append(e)
                scr_list.append(s)
            tox_index = members[0].toxicity_index()

        else:  # mc_ensemble
            assert members, "mc_ensemble scenario needs `members`"
            self._check_homogeneous(members)
            for m in members:
                e, s = m.mc_cloud(text, self.n_passes)
                emb_list.append(e)
                scr_list.append(s)
            tox_index = members[0].toxicity_index()

        emb = np.concatenate(emb_list, axis=0)
        scr = np.concatenate(scr_list, axis=0)
        aggregated = self._aggregate(emb, scr)
        return Cloud(embeddings=emb, scores=scr, aggregated=aggregated, tox_index=tox_index)

    def _check_homogeneous(self, members: List[DetoxifyUQ]):
        if self.representation == "score":
            return  # score space is always comparable
        dims = {m.embedding_dim for m in members}
        names = {tuple(m.class_names) for m in members}
        if len(dims) > 1 or len(names) > 1:
            raise ValueError(
                "Embedding/augmented cloud across HETEROGENEOUS ensemble members is "
                "not meaningful (different representation spaces). Use a homogeneous "
                "deep ensemble (same arch, different seeds) OR set "
                "representation='score' for a heterogeneous ensemble."
            )


def cluster_cloud(cloud: Cloud, clusterer: SemanticClusterer) -> dict:
    """Run ACSE's geometric clustering on an aggregated embedding cloud.

    Returns the dict consumed by AdaptiveUncertaintyEngine / ConformalEngine.
    """
    emb = cloud.aggregated  # already L2-normalized
    labels, K = clusterer.cluster_responses(emb)
    centroids = clusterer.compute_centroids(emb, labels, K)
    s_ik = clusterer.compute_soft_assignments(emb, centroids)
    u_x, P_Ck = clusterer.compute_entropy(s_ik)
    return {
        "u_x": u_x,
        "embeddings": emb,
        "centroids": centroids,
        "probs": P_Ck,
        "cluster_ids": labels,
        "soft_assignments": s_ik,
    }
