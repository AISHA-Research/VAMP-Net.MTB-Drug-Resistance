import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from .metrics import compute_binary_metrics
from .attention import aggregate_attention_by_variant, plot_attention_summary, print_attention_summary


def compute_class_weights(train_loader):
    label_counts = Counter()
    for batch in train_loader:
        labels = batch["labels"].view(-1).tolist()
        label_counts.update(labels)

    total = sum(label_counts.values())
    num_classes = len(label_counts)
    weights = []
    for i in range(num_classes):
        weights.append(total / (num_classes * max(label_counts[i], 1)))
    return torch.tensor(weights, dtype=torch.float)


def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    all_preds, all_labels, all_probas = [], [], []

    pbar = tqdm(train_loader, desc="Training")
    for batch in pbar:
        sequences = batch["sequences"].to(device)
        features = batch["features"].to(device)
        labels = batch["labels"].to(device)
        attentions = batch["attentions"].to(device)
        mask = batch["mask"].to(device)

        optimizer.zero_grad()

        outputs = model(sequences, features, mask, attentions)
        loss = criterion(outputs, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = torch.argmax(outputs, dim=1)
        all_probas.extend(probs.detach().cpu().numpy())

        total += labels.size(0)
        correct += (preds == labels).sum().item()

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix({
            "Loss": f"{loss.item():.4f}",
            "Acc": f"{100. * correct / total:.2f}%"
        })

    metrics = compute_binary_metrics(all_labels, all_preds, all_probas)
    return {
        "loss": total_loss / max(len(train_loader), 1),
        "accuracy": 100. * correct / max(total, 1),
        "y_true": np.asarray(all_labels),
        "y_pred": np.asarray(all_preds),
        "y_proba": np.asarray(all_probas),
        **metrics,
    }


@torch.no_grad()
def evaluate_split(
    model,
    loader,
    criterion,
    device,
    split_name="Validation",
    raw_sequences=None,
    seed=0,
    epoch=0,
    top_k=10,
    plot_attention=True,
):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds, all_labels, all_probas = [], [], []
    all_sample_ids = []
    all_attn = []

    start = time.perf_counter()

    for batch in tqdm(loader, desc=split_name, leave=False):
        sequences = batch["sequences"].to(device)
        features = batch["features"].to(device)
        attentions = batch["attentions"].to(device)
        labels = batch["labels"].to(device)
        mask = batch["mask"].to(device)
        sample_ids = batch["sample_idx"].detach().cpu().numpy()

        outputs, attn_list = model(sequences, features, mask, attentions, return_attention=True)
        loss = criterion(outputs, labels)
        total_loss += loss.item()

        probs = torch.softmax(outputs, dim=1)[:, 1]
        preds = torch.argmax(outputs, dim=1)

        all_probas.extend(probs.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())
        all_sample_ids.extend(sample_ids)
        all_attn.extend(attn_list)

        total += labels.size(0)
        correct += (preds == labels).sum().item()

    end = time.perf_counter()
    infer_time = end - start
    n_samples = max(total, 1)

    metrics = compute_binary_metrics(all_labels, all_preds, all_probas)
    attention_summary = aggregate_attention_by_variant(raw_sequences, all_sample_ids, all_attn, top_k=top_k)

    if plot_attention and raw_sequences is not None:
        print_attention_summary(attention_summary, split_name, epoch, seed)
        plot_attention_summary(attention_summary, split_name, epoch, seed, top_k=top_k)

    return {
        "loss": total_loss / max(len(loader), 1),
        "accuracy": 100. * correct / n_samples,
        "inference_time_sec": infer_time,
        "inference_time_per_sample_ms": 1000.0 * infer_time / n_samples,
        "samples_per_sec": n_samples / infer_time if infer_time > 0 else np.nan,
        "y_true": np.asarray(all_labels),
        "y_pred": np.asarray(all_preds),
        "y_proba": np.asarray(all_probas),
        "attention_summary": attention_summary,
        **metrics,
    }


def train_Drug_model(
    model,
    train_loader,
    val_loader,
    test_loader,
    device,
    drug_name,
    num_epochs=10,
    lr=1e-3,
    out=True,
    seed=0,
    raw_sequences=None,
    top_k_attention=10,
):
    print("STARTING Drug RESISTANCE MODEL TRAINING")
    print("=" * 50)

    weights = compute_class_weights(train_loader).to(device)
    print("weights: ", weights)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5
    )

    history = {
        "train_losses": [], "val_losses": [], "test_losses": [],
        "train_accs": [], "val_accs": [], "test_accs": [],
        "train_f1s": [], "val_f1s": [], "test_f1s": [],
        "train_recalls": [], "val_recalls": [], "test_recalls": [],
        "train_precisions": [], "val_precisions": [], "test_precisions": [],
        "train_rocs": [], "val_rocs": [], "test_rocs": [],
        "train_auprcs": [], "val_auprcs": [], "test_auprcs": [],
        "train_pr_aucs": [], "val_pr_aucs": [], "test_pr_aucs": [],
        "train_balanced_accs": [], "val_balanced_accs": [], "test_balanced_accs": [],
        "train_mccs": [], "val_mccs": [], "test_mccs": [],
        "train_kappas": [], "val_kappas": [], "test_kappas": [],
        "train_infer_times": [], "val_infer_times": [], "test_infer_times": [],
        "train_attention": [], "val_attention": [], "test_attention": [],
    }

    best_score = -np.inf
    best_epoch = -1
    best_path = f"best_{drug_name}_seed{seed}.pth"

    for epoch in range(num_epochs):
        if out:
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 30)

        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics = evaluate_split(
            model, val_loader, criterion, device,
            split_name="Validation", raw_sequences=raw_sequences,
            seed=seed, epoch=epoch + 1, top_k=top_k_attention, plot_attention=True
        )
        test_metrics = evaluate_split(
            model, test_loader, criterion, device,
            split_name="Test", raw_sequences=raw_sequences,
            seed=seed, epoch=epoch + 1, top_k=top_k_attention, plot_attention=True
        )

        scheduler.step(val_metrics["loss"])

        history["train_losses"].append(train_metrics["loss"])
        history["val_losses"].append(val_metrics["loss"])
        history["test_losses"].append(test_metrics["loss"])

        history["train_accs"].append(train_metrics["accuracy"])
        history["val_accs"].append(val_metrics["accuracy"])
        history["test_accs"].append(test_metrics["accuracy"])

        history["train_f1s"].append(train_metrics["f1"])
        history["val_f1s"].append(val_metrics["f1"])
        history["test_f1s"].append(test_metrics["f1"])

        history["train_recalls"].append(train_metrics["recall"])
        history["val_recalls"].append(val_metrics["recall"])
        history["test_recalls"].append(test_metrics["recall"])

        history["train_precisions"].append(train_metrics["precision"])
        history["val_precisions"].append(val_metrics["precision"])
        history["test_precisions"].append(test_metrics["precision"])

        history["train_rocs"].append(train_metrics["roc_auc"])
        history["val_rocs"].append(val_metrics["roc_auc"])
        history["test_rocs"].append(test_metrics["roc_auc"])

        history["train_auprcs"].append(train_metrics["auprc"])
        history["val_auprcs"].append(val_metrics["auprc"])
        history["test_auprcs"].append(test_metrics["auprc"])

        history["train_pr_aucs"].append(train_metrics["pr_auc"])
        history["val_pr_aucs"].append(val_metrics["pr_auc"])
        history["test_pr_aucs"].append(test_metrics["pr_auc"])

        history["train_balanced_accs"].append(train_metrics["balanced_accuracy"])
        history["val_balanced_accs"].append(val_metrics["balanced_accuracy"])
        history["test_balanced_accs"].append(test_metrics["balanced_accuracy"])

        history["train_mccs"].append(train_metrics["mcc"])
        history["val_mccs"].append(val_metrics["mcc"])
        history["test_mccs"].append(test_metrics["mcc"])

        history["train_kappas"].append(train_metrics["kappa"])
        history["val_kappas"].append(val_metrics["kappa"])
        history["test_kappas"].append(test_metrics["kappa"])

        history["train_infer_times"].append(np.nan)
        history["val_infer_times"].append(val_metrics["inference_time_sec"])
        history["test_infer_times"].append(test_metrics["inference_time_sec"])

        history["train_attention"].append(train_metrics.get("attention_summary", []))
        history["val_attention"].append(val_metrics.get("attention_summary", []))
        history["test_attention"].append(test_metrics.get("attention_summary", []))

        if out:
            print("\nTrain -> "
                  f"Loss: {train_metrics['loss']:.4f}, "
                  f"Acc: {train_metrics['accuracy']:.2f}%, "
                  f"F1: {train_metrics['f1']:.4f}, "
                  f"Recall: {train_metrics['recall']:.4f}, "
                  f"Precision: {train_metrics['precision']:.4f}, "
                  f"AUC: {train_metrics['roc_auc']:.4f}, "
                  f"PR-AUC: {train_metrics['pr_auc']:.4f}, "
                  f"AUPRC: {train_metrics['auprc']:.4f}, "
                  f"Infer Time: {train_metrics.get('inference_time_sec', np.nan):.4f}s")

            print("Val   -> "
                  f"Loss: {val_metrics['loss']:.4f}, "
                  f"Acc: {val_metrics['accuracy']:.2f}%, "
                  f"F1: {val_metrics['f1']:.4f}, "
                  f"Recall: {val_metrics['recall']:.4f}, "
                  f"Precision: {val_metrics['precision']:.4f}, "
                  f"AUC: {val_metrics['roc_auc']:.4f}, "
                  f"PR-AUC: {val_metrics['pr_auc']:.4f}, "
                  f"AUPRC: {val_metrics['auprc']:.4f}, "
                  f"Infer Time: {val_metrics['inference_time_sec']:.4f}s")

            print("Test  -> "
                  f"Loss: {test_metrics['loss']:.4f}, "
                  f"Acc: {test_metrics['accuracy']:.2f}%, "
                  f"F1: {test_metrics['f1']:.4f}, "
                  f"Recall: {test_metrics['recall']:.4f}, "
                  f"Precision: {test_metrics['precision']:.4f}, "
                  f"AUC: {test_metrics['roc_auc']:.4f}, "
                  f"PR-AUC: {test_metrics['pr_auc']:.4f}, "
                  f"AUPRC: {test_metrics['auprc']:.4f}, "
                  f"Infer Time: {test_metrics['inference_time_sec']:.4f}s")

        score = val_metrics["roc_auc"]
        if np.isnan(score):
            score = val_metrics["balanced_accuracy"]

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_path)
            if out:
                print(f"New best model saved! Score: {best_score:.4f} at epoch {best_epoch}")

    if out:
        print("\nTraining Complete!")
        print(f"Best validation score: {best_score:.4f} at epoch {best_epoch}")

    torch.save(model.state_dict(), f"{drug_name}_seed{seed}_last.pth")

    return {
        **history,
        "best_score": best_score,
        "best_epoch": best_epoch,
        "best_path": best_path,
    }
