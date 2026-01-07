import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


@dataclass
class DAMERConfig:
    dataset: str = "memo2496"
    label_mode: str = "a"
    data_root: str = "/data/qilin.li/dataset"
    num_classes: int = 2
    batch_size: int = 256
    num_workers: int = 4
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adam"

    embed_dim: int = 128
    fusion_dim: int = 256
    num_heads: int = 4
    trans_layers: int = 2

    pseudo_threshold: float = 0.65
    pseudo_threshold_min: float = 0.35
    temperature_min: float = 0.7
    temperature_max: float = 1.5

    beta_tradeoff: float = 0.3
    gamma_pseudo: float = 0.6
    consistency_weight: float = 0.15
    contrastive_weight: float = 0.1

    memory_size: int = 512
    memory_momentum: float = 0.95
    contrastive_warmup_epochs: int = 0

    disable_cross_view: bool = False
    disable_curriculum: bool = False
    disable_contrastive: bool = False

    log_interval: int = 10
    log_path: str = "."
    log_file: str = "damer.log"
    out_dir: str = "checkpoints_damer"
    seed: int = 42
    val_ratio: float = 0.3
    max_grad_norm: float = 5.0
    cosine_scheduler: bool = True
    mixed_precision: bool = True
    loss_midpoint: float = 80.0
    loss_steepness: float = 20.0
    min_epochs: int = 400

    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def get_default_config(**overrides: Any) -> DAMERConfig:
    cfg = DAMERConfig()
    for key, value in overrides.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
        else:
            cfg.extra[key] = value
    return cfg


DATASET_FILES: Dict[str, Dict[str, str]] = {
    "memo2496": {
        "mel": "memo2496/mel_spec.npy",
        "coch": "memo2496/cochlegram.npy",
        "label_a": "memo2496/labels/label_a.npy",
        "label_v": "memo2496/labels/label_v.npy",
    },
}


def resolve_dataset_paths(data_root: str, dataset: str) -> Dict[str, str]:
    name = dataset.lower()
    if name not in DATASET_FILES:
        raise ValueError(f"Unknown dataset: {dataset}")
    mapping = DATASET_FILES[name]
    return {key: f"{data_root.rstrip('/')}/{value}" for key, value in mapping.items()}


def dataset_input_shapes(dataset: str) -> Tuple[int, int, int, int]:
    name = dataset.lower()
    if name == "memo2496":
        return 128, 84, 87, 2
    return 128, 84, 87, 2

