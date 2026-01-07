"""
DAMER library entry point.

This implementation mirrors the paper description by integrating three synergistic modules:
1. Dual-Stream (Dual-View) Attention Fusion: cross-view attention fusion replacing simple gating.
2. Progressive Confidence Labelling: curriculum-driven pseudo-label strategy based on dual-head agreement.
3. Style-Anchored Memory Learning: contrastive memory regulariser to mitigate cross-track style drift.
"""

from .config import (
    DAMERConfig,
    get_default_config,
    resolve_dataset_paths,
)
from .data import (
    MusicEmotionDataset,
    build_dataloaders,
    get_dataset_stats,
)
from .models import DAMERModel, MemoryBank
from .losses import (
    gdd_loss,
    lsd_loss,
)
from .train_utils import (
    set_seed,
    MetricsTracker,
    GradientScaler,
    compute_dynamic_tradeoff,
    js_divergence,
)

__all__ = [
    "DAMERConfig",
    "get_default_config",
    "resolve_dataset_paths",
    "MusicEmotionDataset",
    "build_dataloaders",
    "get_dataset_stats",
    "DAMERModel",
    "MemoryBank",
    "gdd_loss",
    "lsd_loss",
    "set_seed",
    "MetricsTracker",
    "GradientScaler",
    "compute_dynamic_tradeoff",
    "js_divergence",
]

