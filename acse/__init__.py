"""ACSE core pipeline (model-agnostic).

Copied from the original ACSE repository (Karimi, Meyappan, Samavi, IJCAI 2026)
with one adaptation: the SentenceTransformer encoder in SemanticClusterer is now
lazy-loaded, because the embedding-level variant feeds Detoxify/MC embeddings
directly and does not need a sentence encoder.
"""

from .clustering import SemanticClusterer
from .inflated_se import AdaptiveUncertaintyEngine
from .conformal import ConformalEngine
from .metrics import ACSEMetrics

__all__ = [
    "SemanticClusterer",
    "AdaptiveUncertaintyEngine",
    "ConformalEngine",
    "ACSEMetrics",
]
