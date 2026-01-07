import argparse
import csv
import json
import os
from datetime import datetime
from typing import Dict

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from sklearn.metrics import auc as sklearn_auc, f1_score, precision_recall_curve
from torch import nn

# Set CUDA device
os.environ["CUDA_VISIBLE_DEVICES"] = "5"
from lib import (
    get_default_config,
    MusicEmotionDataset,
    build_dataloaders,
    DAMERModel,
    MemoryBank,
    gdd_loss,
    lsd_loss,
    set_seed,
    MetricsTracker,
    GradientScaler,
    compute_dynamic_tradeoff,
    js_divergence,
    get_dataset_stats,
)


def simple_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    scores = scores.astype(np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    all_scores = np.concatenate([pos, neg])
    ranks = all_scores.argsort().argsort() + 1
    r_pos = ranks[: len(pos)].sum()
    n_pos = len(pos)
    n_neg = len(neg)
    U = r_pos - n_pos * (n_pos + 1) / 2.0
    return float(U / (n_pos * n_neg))


def precision_recall_f1(preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    tp = np.sum((preds == 1) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    fn = np.sum((preds == 0) & (labels == 1))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate(model: nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    correct = 0
    all_labels = []
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            mel = batch["mel"].to(device)
            coch = batch["coch"].to(device)
            labels = batch["label"].to(device)
            outputs = model(mel, coch)
            logits = outputs["fusion_logits"]
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * mel.size(0)
            total += mel.size(0)
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            all_labels.append(labels.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())
    model.train()
    y_true = np.concatenate(all_labels) if all_labels else np.zeros((0,))
    y_prob = np.concatenate(all_probs) if all_probs else np.zeros((0,))
    y_pred = (y_prob >= 0.5).astype(np.int64)
    acc = correct / max(1, total)
    auc = simple_auc(y_true, y_prob) if y_true.size > 0 else 0.5
    prf = precision_recall_f1(y_pred, y_true) if y_true.size > 0 else {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "loss": total_loss / max(1, total),
        "acc": acc,
        "auc": auc,
        "probs": y_prob,
        "labels": y_true,
        **prf,
    }


def train(args: argparse.Namespace) -> None:
    cfg = get_default_config(**vars(args))

    # Dataset-specific heuristic overrides
    dataset_name = cfg.dataset.lower()
    if dataset_name == "pmemo":
        cfg.pseudo_threshold = max(cfg.pseudo_threshold, 0.55)
        cfg.pseudo_threshold_min = min(cfg.pseudo_threshold_min, 0.4)
        cfg.temperature_min = max(cfg.temperature_min, 0.95)
        cfg.temperature_max = max(cfg.temperature_max, 1.3)
        cfg.contrastive_weight = min(cfg.contrastive_weight, 0.05)
        cfg.contrastive_warmup_epochs = max(cfg.contrastive_warmup_epochs, 5)
        cfg.cosine_scheduler = True

    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MusicEmotionDataset(cfg.dataset, label_mode=cfg.label_mode, data_root=cfg.data_root)
    train_loader, val_loader = build_dataloaders(
        dataset,
        batch_size=cfg.batch_size,
        train_ratio=1.0 - cfg.val_ratio,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )
    stats = get_dataset_stats(dataset)

    if cfg.disable_cross_view:
        cfg.trans_layers = 0

    model = DAMERModel(
        mel_nodes=dataset.mel.shape[1],
        coch_nodes=dataset.coch.shape[1],
        feat_dim=dataset.feat_dim,
        embed_dim=cfg.embed_dim,
        fusion_dim=cfg.fusion_dim,
        num_classes=cfg.num_classes,
        num_heads=cfg.num_heads,
        trans_layers=cfg.trans_layers,
    ).to(device)
    memory = None
    if not cfg.disable_contrastive and cfg.contrastive_weight > 0:
        memory = MemoryBank(
            feature_dim=cfg.fusion_dim,
            queue_size=cfg.memory_size,
            momentum=cfg.memory_momentum,
        ).to(device)

    optimizer = (
        torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        if cfg.optimizer == "adam"
        else torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    )
    scheduler = None
    if cfg.cosine_scheduler:
        total_steps = max(1, len(train_loader) * cfg.epochs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    # class-balancing weights
    label_counts = torch.bincount(dataset.labels, minlength=cfg.num_classes).float()
    inv_freq = label_counts.sum() / (label_counts + 1e-6)
    class_weights = (inv_freq / inv_freq.mean()).to(device)

    scaler = GradientScaler(enabled=cfg.mixed_precision)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    metrics = MetricsTracker()
    os.makedirs(cfg.log_path, exist_ok=True)
    os.makedirs(cfg.out_dir, exist_ok=True)
    log_file = os.path.join(cfg.log_path, cfg.log_file)
    with open(log_file, "a") as f:
        f.write(f"Training parameters: {json.dumps(cfg.to_dict(), ensure_ascii=False)}\n")
        f.write(f"Dataset statistics: {json.dumps(stats, ensure_ascii=False)}\n")
        f.write(f"Device: {'cuda' if device.type == 'cuda' else 'cpu'}\n")

    best_acc = 0.0
    best_f1 = 0.0
    best_auc = 0.5

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_src = 0.0
        running_domain = 0.0
        running_pseudo = 0.0
        running_consistency = 0.0
        running_contrast = 0.0
        correct = 0
        seen = 0

        if cfg.disable_curriculum:
            schedule_ratio = 1.0
            threshold = cfg.pseudo_threshold
            temperature = 1.0
        else:
            schedule_ratio = 1.0 - (epoch - 1) / max(1, cfg.epochs)
            threshold = max(cfg.pseudo_threshold_min, cfg.pseudo_threshold * schedule_ratio)
            temperature = cfg.temperature_min + (1 - schedule_ratio) * (cfg.temperature_max - cfg.temperature_min)

        for step, batch in enumerate(train_loader, start=1):
            mel = batch["mel"].to(device)
            coch = batch["coch"].to(device)
            labels = batch["label"].to(device)

            with scaler.autocast():
                outputs = model(mel, coch)
                mel_logits = outputs["mel_logits"]
                coch_logits = outputs["coch_logits"]
                fusion_logits = outputs["fusion_logits"]

                src_loss = criterion(mel_logits, labels) + 0.5 * criterion(fusion_logits, labels)

                with torch.no_grad():
                    mel_probs = F.softmax(mel_logits / temperature, dim=1)
                    coch_probs = F.softmax(coch_logits / temperature, dim=1)
                    fused_probs = 0.5 * (mel_probs + coch_probs)
                    confidence, pseudo_labels = fused_probs.max(dim=1)
                    if cfg.disable_curriculum:
                        reliability = torch.ones_like(confidence)
                        pseudo_strength = confidence
                    else:
                        disagreement = js_divergence(mel_probs, coch_probs)
                        reliability = torch.exp(-disagreement)
                        pseudo_strength = confidence * reliability
                    mask = pseudo_strength >= threshold

                if mask.sum() > 0:
                    pseudo_loss = (F.cross_entropy(coch_logits[mask], pseudo_labels[mask], reduction="none") * reliability[mask]).mean()
                    lsd_val = lsd_loss(
                        outputs["mel_feat"],
                        outputs["coch_feat"][mask],
                        labels,
                        pseudo_labels[mask],
                        reliability[mask],
                        num_classes=cfg.num_classes,
                    )
                else:
                    pseudo_loss = coch_logits.new_tensor(0.0)
                    lsd_val = coch_logits.new_tensor(0.0)

                gdd_val = gdd_loss(outputs["mel_feat"], outputs["coch_feat"])
                alpha = compute_dynamic_tradeoff(gdd_val.detach(), lsd_val.detach())
                domain_loss = (1 - alpha) * gdd_val + alpha * lsd_val

                consistency = F.mse_loss(outputs["mel_feat"], outputs["coch_feat"])
                if memory is not None and cfg.contrastive_weight > 0:
                    if cfg.contrastive_warmup_epochs > 0 and epoch <= cfg.contrastive_warmup_epochs:
                        contrast_weight = cfg.contrastive_weight * (epoch / cfg.contrastive_warmup_epochs)
                    else:
                        contrast_weight = cfg.contrastive_weight
                    contrast_loss = memory.contrastive_loss(outputs["fusion_feat"], labels)
                else:
                    contrast_weight = 0.0
                    contrast_loss = outputs["fusion_feat"].new_tensor(0.0)

                total_loss = (
                    src_loss
                    + cfg.beta_tradeoff * domain_loss
                    + cfg.gamma_pseudo * pseudo_loss
                    + cfg.consistency_weight * consistency
                    + contrast_weight * contrast_loss
                )

            optimizer.zero_grad()
            scaled_loss = scaler.scale(total_loss)
            scaled_loss.backward()
            if cfg.max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()

            if memory is not None:
                with torch.no_grad():
                    memory.update(outputs["fusion_feat"], labels)

            running_loss += float(total_loss.item())
            running_src += float(src_loss.item())
            running_domain += float(domain_loss.item())
            running_pseudo += float(pseudo_loss.item())
            running_consistency += float(consistency.item())
            running_contrast += float(contrast_loss.item())

            preds = fusion_logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            seen += labels.size(0)

            if step % cfg.log_interval == 0:
                msg = (
                    f"epoch {epoch} step {step}/{len(train_loader)} "
                    f"loss {total_loss.item():.4f} src {src_loss.item():.4f} "
                    f"domain {domain_loss.item():.4f} pseudo {pseudo_loss.item():.4f} "
                    f"cons {consistency.item():.4f} contrast {contrast_loss.item():.4f} "
                    f"thr {threshold:.2f} temp {temperature:.2f} acc {correct / max(1, seen):.4f}"
                )
                print(msg)
                with open(log_file, "a") as f:
                    f.write(msg + "\n")

        train_acc = correct / max(1, seen)
        metrics.update(
            train_loss=running_loss / max(1, len(train_loader)),
            train_acc=train_acc,
        )

        val_metrics = evaluate(model, val_loader, device)
        val_line = (
            f"Epoch {epoch} - Train loss: {running_loss / max(1, len(train_loader)):.4f}, Val loss: {val_metrics['loss']:.4f}\n"
            f"Epoch {epoch} - Train accuracy: {train_acc:.4f}, Val accuracy: {val_metrics['acc']:.4f}\n"
            f"Epoch {epoch} - Precision: {val_metrics['precision']:.4f}, Recall: {val_metrics['recall']:.4f}, "
            f"F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}"
        )
        print(val_line)
        with open(log_file, "a") as f:
            f.write(val_line + "\n")

        if val_metrics["acc"] >= best_acc:
            best_acc = val_metrics["acc"]
            best_f1 = val_metrics["f1"]
            best_auc = val_metrics["auc"]
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ckpt_path = os.path.join(cfg.out_dir, f"damer_{cfg.dataset}_{cfg.label_mode}_{ts}.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.to_dict(),
                    "val_metrics": val_metrics,
                    "memory": memory.state_dict() if memory is not None else None,
                },
                ckpt_path,
            )
            with open(log_file, "a") as f:
                f.write(f"Model saved to {ckpt_path}\n")
        torch.cuda.empty_cache()

    summary = metrics.summary()
    final_line = (
        f"Training completed! Best validation accuracy: {best_acc:.4f}, "
        f"Best F1: {best_f1:.4f}, Best AUC: {best_auc:.4f}, "
        f"Training averages: {json.dumps(summary, ensure_ascii=False)}"
    )
    print(final_line)
    with open(log_file, "a") as f:
        f.write(final_line + "\n")

    if val_metrics.get("probs") is not None:
        probs = val_metrics["probs"]
        labels = val_metrics["labels"]
        precision, recall, _ = precision_recall_curve(labels, probs)
        auprc = sklearn_auc(recall, precision)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(recall, precision, lw=2, label="PR curve")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.4)
        pr_path = os.path.join(cfg.out_dir, f"{cfg.dataset}_{cfg.label_mode}_pr.pdf")
        fig.savefig(pr_path, format="pdf", bbox_inches="tight")
        plt.close(fig)

        thresholds = np.arange(0.2, 0.801, 0.05)
        f1_scores = []
        for thr in thresholds:
            preds = (probs >= thr).astype(np.int64)
            f1_scores.append(f1_score(labels, preds))
        csv_path = os.path.join(cfg.out_dir, f"{cfg.dataset}_{cfg.label_mode}_f1_table.csv")
        with open(csv_path, "w", newline="") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["threshold", "f1"])
            for thr, score in zip(thresholds, f1_scores):
                writer.writerow([f"{thr:.2f}", f"{score:.4f}"])

        best_idx = int(np.nanargmax(f1_scores))
        best_thr = float(thresholds[best_idx])
        best_f1_final = float(f1_scores[best_idx])
        summary_msg = f"AUPRC={auprc:.3f}, best-F1={best_f1_final:.3f}@threshold={best_thr:.2f}"
        print(summary_msg)
        with open(log_file, "a") as f:
            f.write(summary_msg + "\n")
        with open(log_file, "a") as f:
            f.write(f"PR saved to {pr_path}\n")
        with open(log_file, "a") as f:
            f.write(f"F1 table saved to {csv_path}\n")

    return best_acc, best_f1, best_auc


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Train DAMER with dual-view attention")
    parser.add_argument("--dataset", type=str, default="memo2496", choices=["memo2496"])
    parser.add_argument("--label_mode", type=str, default="v", choices=["a", "v"])
    parser.add_argument("--data_root", type=str, default="/data/qilin.li/dataset")
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", type=str, default="adam", choices=["adam", "sgd"])
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--fusion_dim", type=int, default=256)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--trans_layers", type=int, default=2)
    parser.add_argument("--pseudo_threshold", type=float, default=0.65)
    parser.add_argument("--pseudo_threshold_min", type=float, default=0.35)
    parser.add_argument("--temperature_min", type=float, default=0.7)
    parser.add_argument("--temperature_max", type=float, default=1.5)
    parser.add_argument("--gamma_pseudo", type=float, default=0.6)
    parser.add_argument("--beta_tradeoff", type=float, default=0.3)
    parser.add_argument("--consistency_weight", type=float, default=0.15)
    parser.add_argument("--contrastive_weight", type=float, default=0.1)
    parser.add_argument("--memory_size", type=int, default=512)
    parser.add_argument("--memory_momentum", type=float, default=0.95)
    parser.add_argument("--log_path", type=str, default=".")
    parser.add_argument("--out_dir", type=str, default="checkpoints_damer")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument("--cosine_scheduler", action="store_true")
    parser.add_argument("--val_ratio", type=float, default=0.3)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    return parser


if __name__ == "__main__":
    parser = build_argparser()
    args = parser.parse_args()
    train(args)

