# DAMER: Domain-Adaptive Music Emotion Recognition

DAMER (Domain-Adaptive Music Emotion Recognition) is a deep learning framework for cross-domain music emotion recognition that addresses domain shift challenges through dual-view attention mechanisms and adaptive learning strategies.

## Features

- **Dual-Stream (Dual-View) Attention Fusion (DSAF)**: Cross-view attention fusion for mel-spectrogram and cochleagram tokens, replacing simple gating to enhance bidirectional interaction.
- **Progressive Confidence Labelling (PCL)**: Curriculum-driven pseudo-labelling based on dual-head agreement, improving label reliability during adaptation.
- **Style-Anchored Memory Learning (SAML)**: Contrastive memory bank to mitigate cross-track style drift with an InfoNCE-style supervised contrastive objective.

## Installation

### Requirements

- Python 3.7+
- PyTorch 1.8+
- NumPy
- scikit-learn
- Matplotlib

### Setup

```bash
git clone <repository-url>
cd DAMER
pip install -r requirements.txt
```

## Dataset

The framework currently supports the expert-annotated memo2496 dataset (2,496 instrumental tracks with continuous valence–arousal labels from 30 certified specialists). Organise the data as:

```
data_root/
└── memo2496/
    ├── mel_spec.npy
    ├── cochleagram.npy
    └── labels/
        ├── label_a.npy
        └── label_v.npy
```

## Usage

### Training

Train the DAMER model with default settings:

```bash
python train_damer.py --dataset memo2496 --label_mode v --data_root /path/to/dataset
```

### Key Parameters

- `--dataset`: Dataset name (default: `memo2496`)
- `--label_mode`: Label mode, either `a` (arousal) or `v` (valence) (default: `v`)
- `--data_root`: Root directory containing the dataset (default: `/data/qilin.li/dataset`)
- `--epochs`: Number of training epochs (default: `80`)
- `--batch_size`: Batch size (default: `256`)
- `--lr`: Learning rate (default: `5e-4`)
- `--embed_dim`: Embedding dimension (default: `128`)
- `--fusion_dim`: Fusion dimension (default: `256`)
- `--num_heads`: Number of attention heads (default: `4`)
- `--trans_layers`: Number of transformer layers (default: `2`)

### Advanced Options

- `--pseudo_threshold`: PCL confidence threshold (default: `0.65`)
- `--beta_tradeoff`: Domain adaptation tradeoff weight (default: `0.3`)
- `--gamma_pseudo`: PCL loss weight (default: `0.6`)
- `--contrastive_weight`: SAML contrastive loss weight (default: `0.1`)
- `--memory_size`: SAML memory bank queue size (default: `512`)
- `--mixed_precision`: Enable mixed precision training
- `--cosine_scheduler`: Enable cosine annealing learning rate scheduler

## Model Architecture

The DAMER model consists of:

1. **Feature Extractors**: Separate projections for mel-spectrogram and cochleagram inputs
2. **Dual-Stream (Dual-View) Attention Fusion (DSAF)**: Multi-layer cross-view attention for bidirectional interaction
3. **Fusion Module**: Concatenation and projection of dual-view features
4. **Classification Heads**: Separate heads for mel, coch, and fusion features
5. **Style-Anchored Memory Learning (SAML)**: Contrastive memory bank for regularisation

## Outputs

Training produces:

- Model checkpoints saved to `checkpoints_damer/`
- Training logs saved to `damer.log`
- Precision-Recall curve plots (PDF format)
- F1 score tables (CSV format) across different thresholds

## Citation

If you use DAMER in your research, please cite:

```bibtex
@misc{li2025memo2496expertannotateddatasetdualview,
      title={Memo2496: Expert-Annotated Dataset and Dual-View Adaptive Framework for Music Emotion Recognition}, 
      author={Qilin Li and C. L. Philip Chen and Tong Zhang},
      year={2025},
      eprint={2512.13998},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2512.13998}, 
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

This work builds upon prior research in domain adaptation and music emotion recognition. We acknowledge the contributions of the open-source community and the creators of the datasets used in this work.
