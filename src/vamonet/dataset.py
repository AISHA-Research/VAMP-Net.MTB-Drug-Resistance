import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from .tokenizer_utils import GeneticVariantEncoder


class DrugDataset(Dataset):
    """Dataset class for drug resistance prediction"""

    def __init__(self, encoded_sequences, attention_masks, features,
                 masks, labels, padding_token, max_seq_len, sample_ids=None, raw_sequences=None):
        self.encoded_sequences = encoded_sequences
        self.attention_masks = attention_masks
        self.features = features
        self.labels = labels
        self.masks = masks
        self.padding_token = padding_token
        self.max_seq_len = max_seq_len
        self.sample_ids = sample_ids if sample_ids is not None else list(range(len(labels)))
        self.raw_sequences = raw_sequences

        print("Dataset created:")
        print(f"  Samples: {len(labels)}")
        print(f"  Max sequence length: {max_seq_len}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        seq = self.encoded_sequences[idx]
        att = self.attention_masks[idx]
        mask = self.masks[idx]
        labels = self.labels[idx]
        feats = self.features[idx]
        sid = self.sample_ids[idx]

        return {
            "sequences": torch.tensor(seq, dtype=torch.long),
            "attentions": torch.tensor(att, dtype=torch.float32),
            "features": torch.tensor(feats, dtype=torch.float32).squeeze(-1),
            "labels": torch.tensor(labels, dtype=torch.long),
            "mask": torch.tensor(mask, dtype=torch.bool),
            "sample_idx": torch.tensor(sid, dtype=torch.long),
        }


def prepare_data(data, max_len, tokenizer, drug_name=""):
    """Prepare drug resistance data for training"""

    print(f"PREPARING {drug_name} RESISTANCE DATA")
    print("=" * 40)

    pathA_sequences = data["pathA_input"]
    pathB_features = data["pathB_input"]
    labels = data["y"]

    print("Data Summary:")
    print(f"   Samples: {len(labels):,}")
    print(f"   Genetic sequences: {len(pathA_sequences)}")
    print(f"   Feature arrays: {len(pathB_features)}")
    print(f"   Labels: {len(labels)} (0: {np.sum(labels==0)}, 1: {np.sum(labels==1)})")

    seq_lengths = [len(seq) for seq in pathA_sequences]
    print("\nSequence Analysis:")
    print(f"   Min length: {min(seq_lengths)}")
    print(f"   Max length: {max(seq_lengths)}")
    print(f"   Mean length: {np.mean(seq_lengths):.1f}")
    print(f"   95th percentile: {np.percentile(seq_lengths, 95):.0f}")

    max_seq_len = max(seq_lengths)
    print(f"   Using max_seq_len: {max_seq_len}")

    encoder = GeneticVariantEncoder(tokenizer, max_seq_len, variant_token_len=max_len)
    encoder.fit(pathA_sequences)
    encoded_sequences, attention_masks, masks = encoder.encode_all(pathA_sequences, pathB_features)

    print("\nFeature Analysis:")
    print(f"   Feature array shape: {pathB_features[0].shape}")
    print(f"   Number of features per timestep: {pathB_features[0].shape[1]}")
    print(f"   Value range: [{pathB_features[0].min():.3f}, {pathB_features[0].max():.3f}]")

    print("\nData preparation complete!")

    return {
        "encoded_sequences": encoded_sequences,
        "attention_masks": attention_masks,
        "masks": masks,
        "features": pathB_features,
        "labels": labels,
        "encoder": encoder,
        "max_seq_len": max_seq_len,
        "vocab_size": encoder.vocab_size,
        "num_features": pathB_features[0].shape[1],
    }


def balance_indices(indices, labels, neg_pos_ratio=1.0):
    """Undersample negatives to match positives ratio"""

    labels = np.array(labels)

    pos_idx = indices[labels[indices] == 0]
    neg_idx = indices[labels[indices] == 1]

    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return indices  # safety fallback

    target_neg = min(len(neg_idx), int(len(pos_idx) * neg_pos_ratio))

    keep_neg = np.random.choice(neg_idx, size=target_neg, replace=False)

    new_idx = np.concatenate([pos_idx, keep_neg])
    np.random.shuffle(new_idx)

    return new_idx


def create_data_loaders(
    prepared_data,
    tokenizer,
    batch_size=16,
    val_size=0.25,
    test_size=0.25,
    neg_pos_ratio=0.9,   # negatives = positives * ratio
    seed=42,
    raw_sequences=None
):
    """Train/val/test split + safe undersampling (train only)"""

    print("Creating train/validation/test split...")

    np.random.seed(seed)

    # -----------------------------
    # Load data
    # -----------------------------
    encoded_sequences = prepared_data['encoded_sequences']
    attentions = prepared_data['attention_masks']
    features = prepared_data['features']
    masks = prepared_data['masks']
    labels = np.array(prepared_data['labels'])
    max_seq_len = prepared_data['max_seq_len']

    all_idx = np.arange(len(labels))

    # -----------------------------
    # 1. Split (stratified)
    # -----------------------------
    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        stratify=labels,
        random_state=seed
    )

    adjusted_val_size = val_size / (1 - test_size)

    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=adjusted_val_size,
        stratify=labels[train_val_idx],
        random_state=seed
    )

    # -----------------------------
    # 2. UNDERSAMPLING (TRAIN ONLY)
    # -----------------------------
    train_labels = labels[train_idx]

    pos_idx = train_idx[train_labels == 0]  # positive class
    neg_idx = train_idx[train_labels == 1]  # negative class

    print("\nBefore undersampling:")
    print("   Positives:", len(pos_idx))
    print("   Negatives:", len(neg_idx))

    target_neg = min(len(neg_idx), round(len(pos_idx) * neg_pos_ratio))

    if len(neg_idx) == 0:
        raise ValueError("No negative samples found in training split!")

    keep_neg = np.random.choice(
        neg_idx,
        size=int(target_neg),
        replace=False
    )

    train_idx = balance_indices(train_idx, labels, neg_pos_ratio)

    print("\nAfter undersampling:")
    print("   Train size:", len(train_idx))
    print("   Train classes:", np.bincount(labels[train_idx]))

    assert len(train_idx) > 0, "Empty training set after undersampling!"

    # -----------------------------
    # 3. Indexing helper
    # -----------------------------
    def index_data(indices):
        return (
            [encoded_sequences[i] for i in indices],
            [attentions[i] for i in indices],
            [features[i] for i in indices],
            [masks[i] for i in indices],
            labels[indices]
        )

    train_sequences, train_att, train_features, train_masks, train_labels = index_data(train_idx)
    val_sequences, val_att, val_features, val_masks, val_labels = index_data(val_idx)
    test_sequences, test_att, test_features, test_masks, test_labels = index_data(test_idx)

    # -----------------------------
    # 4. Logging
    # -----------------------------
    print("\nData split:")
    print("   Training:", len(train_labels))
    print("   Validation:", len(val_labels))
    print("   Test:", len(test_labels))

    print("   Train classes:", np.bincount(train_labels))
    print("   Val classes:", np.bincount(val_labels))
    print("   Test classes:", np.bincount(test_labels))

    # -----------------------------
    # 5. Dataset
    # -----------------------------
    train_dataset = DrugDataset(train_sequences, train_att, train_features, train_masks, train_labels,
                                 tokenizer.pad_token_id, max_seq_len, sample_ids=train_idx, raw_sequences=raw_sequences)
    val_dataset = DrugDataset(val_sequences, val_att, val_features, val_masks, val_labels,
                               tokenizer.pad_token_id, max_seq_len, sample_ids=val_idx, raw_sequences=raw_sequences)
    test_dataset = DrugDataset(test_sequences, test_att, test_features, test_masks, test_labels,
                                tokenizer.pad_token_id, max_seq_len, sample_ids=test_idx, raw_sequences=raw_sequences)

    # -----------------------------
    # 6. DataLoaders
    # -----------------------------
    def make_loader(ds, shuffle=False):
        return DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=True
        )

    train_loader = make_loader(train_dataset, shuffle=True)
    val_loader = make_loader(val_dataset)
    test_loader = make_loader(test_dataset)

    print("\nData loaders created:")
    print("   Train batches:", len(train_loader))
    print("   Val batches:", len(val_loader))
    print("   Test batches:", len(test_loader))

    return train_loader, val_loader, test_loader
