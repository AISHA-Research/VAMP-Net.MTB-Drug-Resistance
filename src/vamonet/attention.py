from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


def aggregate_attention_by_variant(
    raw_sequences,
    sample_ids,
    attn_list,
    top_k=10,
):
    """
    raw_sequences: list[list[str]] in original global order
    sample_ids: tensor/list of original sample indices
    attn_list: list[tensor] one tensor per sample, shape [num_valid_variants]
    """
    variant_scores = defaultdict(list)

    for sid, attn_vec in zip(sample_ids, attn_list):
        sid = int(sid)
        if raw_sequences is None:
            continue
        variants = raw_sequences[sid]
        attn_vec = attn_vec.detach().cpu().float().numpy()
        valid_len = min(len(variants), len(attn_vec))
        for v, s in zip(variants[:valid_len], attn_vec[:valid_len]):
            variant_scores[v].append(float(s))

    summary = []
    for variant, vals in variant_scores.items():
        summary.append({
            "variant": variant,
            "mean_attention": float(np.mean(vals)),
            "std_attention": float(np.std(vals)),
            "count": int(len(vals)),
        })

    summary = sorted(summary, key=lambda x: (x["mean_attention"], x["count"]), reverse=True)[:top_k]
    return summary


def plot_attention_summary(summary, split_name, epoch, seed, top_k=10):
    if len(summary) == 0:
        return

    labels = [x["variant"] for x in summary]
    values = [x["mean_attention"] for x in summary]

    plt.figure(figsize=(max(12, len(labels) * 1.1), 5))
    plt.bar(range(len(labels)), values)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right")
    plt.ylabel("Mean attention")
    plt.title(f"{split_name} top attention SNPs | epoch {epoch} | seed {seed}")
    plt.tight_layout()
    plt.show()


def print_attention_summary(summary, split_name, epoch, seed):
    print(f"\n{split_name.upper()} TOP SNP ATTENTION | epoch {epoch} | seed {seed}")
    print("-" * 80)
    for i, row in enumerate(summary, 1):
        print(
            f"{i:02d}. {row['variant']}  "
            f"| mean_attn={row['mean_attention']:.6f}  "
            f"| std={row['std_attention']:.6f}  "
            f"| count={row['count']}"
        )
