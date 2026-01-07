from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualViewAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn_m = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.cross_attn_c = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_m1 = nn.LayerNorm(embed_dim)
        self.norm_c1 = nn.LayerNorm(embed_dim)
        self.ffn_m = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.ffn_c = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        self.norm_m2 = nn.LayerNorm(embed_dim)
        self.norm_c2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, mel: torch.Tensor, coch: torch.Tensor, return_attn: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        cross_m, attn_m = self.cross_attn_m(
            mel,
            coch,
            coch,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        cross_c, attn_c = self.cross_attn_c(
            coch,
            mel,
            mel,
            need_weights=return_attn,
            average_attn_weights=True,
        )
        mel = self.norm_m1(mel + self.dropout(cross_m))
        coch = self.norm_c1(coch + self.dropout(cross_c))

        mel_ffn = self.ffn_m(mel)
        coch_ffn = self.ffn_c(coch)
        mel = self.norm_m2(mel + self.dropout(mel_ffn))
        coch = self.norm_c2(coch + self.dropout(coch_ffn))
        if not return_attn:
            attn_m = None
            attn_c = None
        return mel, coch, attn_m, attn_c


class DAMERModel(nn.Module):
    """
    DAMER main model architecture, implementing the Dual-Stream (Dual-View) Attention Fusion module.
    - Multi-layer cross-view attention to mix Mel-spectrogram and cochleagram tokens.
    - Outputs mel / coch / fusion representations and corresponding logits.
    """

    def __init__(
        self,
        mel_nodes: int,
        coch_nodes: int,
        feat_dim: int,
        embed_dim: int,
        fusion_dim: int,
        num_classes: int,
        num_heads: int = 4,
        trans_layers: int = 2,
    ) -> None:
        super().__init__()
        self.mel_proj = nn.Linear(feat_dim, embed_dim)
        self.coch_proj = nn.Linear(feat_dim, embed_dim)
        self.layers = nn.ModuleList(
            [DualViewAttention(embed_dim, num_heads) for _ in range(trans_layers)]
        )
        self.mel_pool = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, fusion_dim),
            nn.GELU(),
        )
        self.coch_pool = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, fusion_dim),
            nn.GELU(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.LayerNorm(fusion_dim),
        )

        self.mel_head = nn.Linear(fusion_dim, num_classes)
        self.coch_head = nn.Linear(fusion_dim, num_classes)
        self.fusion_head = nn.Linear(fusion_dim, num_classes)

        self.mel_nodes = mel_nodes
        self.coch_nodes = coch_nodes

    def forward(self, mel: torch.Tensor, coch: torch.Tensor, return_attn: bool = False) -> Dict[str, torch.Tensor]:
        mel_embed = self.mel_proj(mel)  # [B, N_m, D]
        coch_embed = self.coch_proj(coch)  # [B, N_c, D]

        attn_m: Optional[torch.Tensor] = None
        attn_c: Optional[torch.Tensor] = None
        for layer in self.layers:
            mel_embed, coch_embed, attn_m, attn_c = layer(mel_embed, coch_embed, return_attn=return_attn)

        attn_kwargs = {}
        if return_attn:
            attn_kwargs = {"attn_m": attn_m, "attn_c": attn_c}

        mel_feat = self.mel_pool(mel_embed.mean(dim=1))
        coch_feat = self.coch_pool(coch_embed.mean(dim=1))
        fusion_feat = self.fusion_proj(torch.cat([mel_feat, coch_feat], dim=-1))

        return {
            "mel_tokens": mel_embed,
            "coch_tokens": coch_embed,
            **attn_kwargs,
            "mel_feat": mel_feat,
            "coch_feat": coch_feat,
            "fusion_feat": fusion_feat,
            "mel_logits": self.mel_head(mel_feat),
            "coch_logits": self.coch_head(coch_feat),
            "fusion_logits": self.fusion_head(fusion_feat),
        }


class MemoryBank(nn.Module):
    """
    Style-Anchored Memory Learning component.
    Maintains a sliding contrastive queue to anchor emotion-discriminative features and
    mitigate cross-track style drift via InfoNCE-style supervised contrastive loss.
    """

    def __init__(self, feature_dim: int, queue_size: int = 512, momentum: float = 0.95) -> None:
        super().__init__()
        self.queue_size = queue_size
        self.momentum = momentum
        self.register_buffer("queue", torch.zeros(queue_size, feature_dim))
        self.register_buffer("labels", torch.full((queue_size,), -1, dtype=torch.long))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def update(self, features: torch.Tensor, labels: torch.Tensor) -> None:
        features = F.normalize(features.detach(), dim=1)
        labels = labels.detach()
        batch_size = features.size(0)
        ptr = int(self.ptr.item())
        end = ptr + batch_size
        if end <= self.queue_size:
            self.queue[ptr:end] = features
            self.labels[ptr:end] = labels
        else:
            first = self.queue_size - ptr
            self.queue[ptr:] = features[:first]
            self.labels[ptr:] = labels[:first]
            remain = batch_size - first
            if remain > 0:
                self.queue[:remain] = features[first:]
                self.labels[:remain] = labels[first:]
        self.ptr[0] = (ptr + batch_size) % self.queue_size

    def contrastive_loss(self, features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
        if (self.labels >= 0).sum() == 0:
            return features.new_tensor(0.0)

        feats = F.normalize(features, dim=1)
        queue = F.normalize(self.queue, dim=1)

        sim = feats @ queue.t() / temperature  # [B, Q]
        label_expand = labels.unsqueeze(1).expand_as(sim)
        queue_labels = self.labels.unsqueeze(0).expand_as(sim)
        positive_mask = queue_labels.eq(label_expand) & queue_labels.ne(-1)

        # Avoid cases with no positive samples
        positive_sim = torch.exp(sim) * positive_mask
        negative_sim = torch.exp(sim)
        pos_sum = positive_sim.sum(dim=1)
        all_sum = negative_sim.sum(dim=1) + 1e-8
        loss = -torch.log((pos_sum + 1e-8) / all_sum)
        loss[positive_mask.sum(dim=1) == 0] = 0.0
        return loss.mean()

