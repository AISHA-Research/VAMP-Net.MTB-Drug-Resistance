import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .model import DrugResistanceModel
from .utils import seed_everything
from .engine import train_Drug_model, evaluate_split, compute_class_weights


def build_model_from_hparams(prepared_data, best_hparams, token_size, device):
    model = DrugResistanceModel(
        vocab_size=prepared_data["vocab_size"],
        num_features=prepared_data["num_features"],
        emb_dim=best_hparams["emb_dim"],
        hidden_dim=best_hparams["hidden_dim"],
        token_size=token_size,
        num_heads=2,
        conv_layers=best_hparams["conv_layers"],
        conv_kernel=best_hparams["conv_kernel"],
        num_layers=best_hparams["num_layers"],
        dropout=best_hparams["dropout"],
        activation=best_hparams["activation"],
        fusion_activation="sigmoid",
        gumbel_hard=False
    ).to(device)
    return model


def evaluate_best_model(model, train_loader, val_loader, test_loader, criterion, device, raw_sequences, seed, top_k_attention=10):
    train_metrics = evaluate_split(
        model, train_loader, criterion, device,
        split_name="Train", raw_sequences=raw_sequences, seed=seed, epoch="BEST",
        top_k=top_k_attention, plot_attention=True
    )
    val_metrics = evaluate_split(
        model, val_loader, criterion, device,
        split_name="Validation", raw_sequences=raw_sequences, seed=seed, epoch="BEST",
        top_k=top_k_attention, plot_attention=True
    )
    test_metrics = evaluate_split(
        model, test_loader, criterion, device,
        split_name="Test", raw_sequences=raw_sequences, seed=seed, epoch="BEST",
        top_k=top_k_attention, plot_attention=True
    )
    return train_metrics, val_metrics, test_metrics


def run_seeds_experiment(
    prepared_data,
    train_loader,
    val_loader,
    test_loader,
    best_hparams,
    drug_name,
    token_size,
    device,
    seeds=(42, 123, 2024),
    num_epochs=10,
    lr=None,
    raw_sequences=None,
    top_k_attention=10,
):
    if lr is None:
        lr = best_hparams["lr"]

    all_seed_rows = []
    seed_histories = {}
    seed_best_metrics = {}

    for seed in seeds:
        print("\n" + "=" * 100)
        print(f"RUNNING SEED {seed}")
        print("=" * 100)
        seed_everything(seed)

        model = build_model_from_hparams(prepared_data, best_hparams, token_size=token_size, device=device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("\nModel Statistics:")
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Model size: ~{total_params * 4 / 1024**2:.1f} MB")

        sample_batch = next(iter(train_loader))
        model.eval()
        with torch.no_grad():
            output = model(
                sample_batch["sequences"].to(device),
                sample_batch["features"].to(device),
                sample_batch["mask"].to(device),
                sample_batch["attentions"].to(device),
            )
        print(f"   Output shape: {output.shape}")

        history = train_Drug_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
            drug_name=drug_name,
            num_epochs=num_epochs,
            lr=lr,
            out=True,
            seed=seed,
            raw_sequences=raw_sequences,
            top_k_attention=top_k_attention,
        )

        seed_histories[seed] = history

        best_path = history["best_path"]
        model.load_state_dict(torch.load(best_path, map_location=device))
        model.to(device)
        model.eval()

        criterion = nn.CrossEntropyLoss(weight=compute_class_weights(train_loader).to(device), label_smoothing=0.1)

        train_metrics, val_metrics, test_metrics = evaluate_best_model(
            model, train_loader, val_loader, test_loader,
            criterion, device, raw_sequences, seed, top_k_attention=top_k_attention
        )

        seed_best_metrics[seed] = {
            "train": train_metrics,
            "val": val_metrics,
            "test": test_metrics,
            "best_epoch": history["best_epoch"],
            "best_score": history["best_score"],
        }

        row = {
            "seed": seed,
            "best_epoch": history["best_epoch"],
            "best_score": history["best_score"],
        }
        for split_name, metrics in [("train", train_metrics), ("val", val_metrics), ("test", test_metrics)]:
            prefix = f"{split_name}_"
            row.update({
                f"{prefix}accuracy": metrics["accuracy"],
                f"{prefix}balanced_accuracy": metrics["balanced_accuracy"],
                f"{prefix}precision": metrics["precision"],
                f"{prefix}recall": metrics["recall"],
                f"{prefix}f1": metrics["f1"],
                f"{prefix}specificity": metrics["specificity"],
                f"{prefix}mcc": metrics["mcc"],
                f"{prefix}kappa": metrics["kappa"],
                f"{prefix}roc_auc": metrics["roc_auc"],
                f"{prefix}pr_auc": metrics["pr_auc"],
                f"{prefix}auprc": metrics["auprc"],
                f"{prefix}inference_time_sec": metrics["inference_time_sec"],
                f"{prefix}inference_time_per_sample_ms": metrics["inference_time_per_sample_ms"],
                f"{prefix}samples_per_sec": metrics["samples_per_sec"],
                f"{prefix}brier": metrics["brier"],
            })
        all_seed_rows.append(row)

    summary_df = pd.DataFrame(all_seed_rows)

    print("\n" + "=" * 100)
    print("SEED SUMMARY")
    print("=" * 100)
    print(summary_df.to_string(index=False))

    metrics_to_aggregate = [
        "train_accuracy", "train_balanced_accuracy", "train_precision", "train_recall", "train_f1",
        "train_specificity", "train_mcc", "train_kappa", "train_roc_auc", "train_pr_auc", "train_auprc",
        "train_inference_time_sec", "train_inference_time_per_sample_ms", "train_samples_per_sec",

        "val_accuracy", "val_balanced_accuracy", "val_precision", "val_recall", "val_f1",
        "val_specificity", "val_mcc", "val_kappa", "val_roc_auc", "val_pr_auc", "val_auprc",
        "val_inference_time_sec", "val_inference_time_per_sample_ms", "val_samples_per_sec",

        "test_accuracy", "test_balanced_accuracy", "test_precision", "test_recall", "test_f1",
        "test_specificity", "test_mcc", "test_kappa", "test_roc_auc", "test_pr_auc", "test_auprc",
        "test_inference_time_sec", "test_inference_time_per_sample_ms", "test_samples_per_sec",
    ]

    agg_rows = []
    for metric in metrics_to_aggregate:
        if metric in summary_df.columns:
            agg_rows.append({
                "metric": metric,
                "mean": summary_df[metric].mean(),
                "std": summary_df[metric].std(ddof=1),
            })

    agg_df = pd.DataFrame(agg_rows)

    print("\n" + "=" * 100)
    print("AGGREGATED MEAN ± STD ACROSS SEEDS")
    print("=" * 100)
    print(agg_df.to_string(index=False))

    return {
        "summary_df": summary_df,
        "agg_df": agg_df,
        "seed_histories": seed_histories,
        "seed_best_metrics": seed_best_metrics,
    }
