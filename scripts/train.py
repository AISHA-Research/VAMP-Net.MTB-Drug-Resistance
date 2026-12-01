"""
Train VampNet on a drug-resistance dataset.

Example:
    python scripts/train.py --drug RFB --data-dir ./data --output-dir ./runs/RFB

Expects a pickle file (see vampnet.data_loading.DATA_FILENAMES) containing a
dict with keys: "pathA_input" (list[list[str]] SNP/variant tokens per sample),
"pathB_input" (list[np.ndarray] per-timestep numerical features), and "y"
(binary labels). Optionally "presence_absence_input" / "all_snps" if you want
to run the optional chi-square feature selection step first.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from vampnet.utils import seed_everything, get_device
from vampnet.data_loading import load_and_inspect_data, get_data_path
from vampnet.chi_square_selection import chi_square_full_update
from vampnet.tokenizer_utils import train_genetic_tokenizer, load_genetic_tokenizer
from vampnet.dataset import prepare_data, create_data_loaders
from vampnet.experiment import run_seeds_experiment


def parse_args():
    parser = argparse.ArgumentParser(description="Train VampNet")

    parser.add_argument("--drug", type=str, required=True, help="Drug code, e.g. RIF, INH, EMB, RFB, BDQ, DLM")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing the drug pickle files")
    parser.add_argument("--output-dir", type=str, default="./runs", help="Where to write checkpoints/results")

    parser.add_argument("--tokenizer-dir", type=str, default=None,
                         help="Path to an existing genetic_tokenizer directory. If omitted, a tokenizer is trained from scratch.")
    parser.add_argument("--variant-token-len", type=int, default=26, help="Fixed token length per SNP/variant string")

    parser.add_argument("--use-chi-square", action="store_true",
                         help="Optional: run chi-square SNP feature selection before training")
    parser.add_argument("--chi-p-threshold", type=float, default=0.001)
    parser.add_argument("--chi-top-k", type=int, default=11567)

    parser.add_argument("--emb-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3264581051129274)
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "gelu"])
    parser.add_argument("--conv-layers", type=int, default=1)
    parser.add_argument("--conv-kernel", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.0014111087520638783)

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--top-k-attention", type=int, default=10)

    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.chdir(args.output_dir)

    seed_everything(42)
    device = get_device()
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")

    drug_name = args.drug

    # -----------------------------------------------------------------
    # 1. Load data
    # -----------------------------------------------------------------
    data_path = get_data_path(drug_name, args.data_dir)
    data = load_and_inspect_data(data_path, drug_name=drug_name)
    if data is None:
        raise SystemExit(f"Failed to load data from {data_path}")

    # -----------------------------------------------------------------
    # 2. Optional chi-square SNP feature selection
    # -----------------------------------------------------------------
    if args.use_chi_square:
        data, selected_idx, chi_scores, p_values = chi_square_full_update(
            data, k=args.chi_top_k, p_threshold=args.chi_p_threshold
        )

    raw_sequences = data.get("pathA_input")

    # -----------------------------------------------------------------
    # 3. Tokenizer
    # -----------------------------------------------------------------
    if args.tokenizer_dir:
        tokenizer = load_genetic_tokenizer(os.path.join(args.tokenizer_dir, "tokenizer.json"))
    else:
        tokenizer = train_genetic_tokenizer(data["pathA_input"], output_dir="genetic_tokenizer")

    # -----------------------------------------------------------------
    # 4. Prepare data + loaders
    # -----------------------------------------------------------------
    prepared_data = prepare_data(data, args.variant_token_len, tokenizer, drug_name=drug_name)

    train_loader, val_loader, test_loader = create_data_loaders(
        prepared_data,
        tokenizer,
        batch_size=args.batch_size,
        raw_sequences=raw_sequences,
    )

    # -----------------------------------------------------------------
    # 5. Train across seeds
    # -----------------------------------------------------------------
    best_hparams = {
        "emb_dim": args.emb_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "activation": args.activation,
        "conv_layers": args.conv_layers,
        "conv_kernel": args.conv_kernel,
        "lr": args.lr,
    }

    results = run_seeds_experiment(
        prepared_data=prepared_data,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        best_hparams=best_hparams,
        drug_name=drug_name,
        token_size=args.variant_token_len,
        device=device,
        seeds=tuple(args.seeds),
        num_epochs=args.num_epochs,
        lr=best_hparams["lr"],
        raw_sequences=raw_sequences,
        top_k_attention=args.top_k_attention,
    )

    results["summary_df"].to_csv(f"{drug_name}_seed_summary.csv", index=False)
    results["agg_df"].to_csv(f"{drug_name}_aggregated_metrics.csv", index=False)

    with open(f"{drug_name}_hparams.json", "w") as f:
        json.dump(best_hparams, f, indent=2)

    print(f"\nDone. Results written to: {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()
