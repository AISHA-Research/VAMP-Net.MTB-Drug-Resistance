import os

import torch
from tqdm import tqdm
from tokenizers import BertWordPieceTokenizer
from transformers import PreTrainedTokenizerFast

# Loaded HuggingFace tokenizer, set by train_genetic_tokenizer() /
# load_genetic_tokenizer(). GeneticVariantEncoder reads this module-level
# tokenizer, matching how the tokenizer was used in the original pipeline.
tokenizer: PreTrainedTokenizerFast = None


def collect_unique_variants(pathA_input):
    unique_variants = set()
    for sample in pathA_input:
        unique_variants.update(sample)
    return unique_variants


def train_genetic_tokenizer(pathA_input, output_dir="genetic_tokenizer"):
    """Train a WordPiece tokenizer over all unique SNP/variant strings."""
    global tokenizer

    unique_variants = list(collect_unique_variants(pathA_input))
    print(f"Unique variants count (vocab size): {len(unique_variants)}")

    wp_tokenizer = BertWordPieceTokenizer(lowercase=False)
    wp_tokenizer.train_from_iterator(unique_variants, vocab_size=len(unique_variants), show_progress=True)

    os.makedirs(output_dir, exist_ok=True)
    wp_tokenizer.save_model(output_dir)
    wp_tokenizer.save(os.path.join(output_dir, "tokenizer.json"))

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=os.path.join(output_dir, "tokenizer.json"))
    tokenizer.add_special_tokens({"pad_token": "<PAD>", "unk_token": "<UNK>"})
    return tokenizer


def load_genetic_tokenizer(tokenizer_json_path):
    """Load a previously trained tokenizer.json file."""
    global tokenizer
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_json_path)
    tokenizer.add_special_tokens({"pad_token": "<PAD>", "unk_token": "<UNK>"})
    return tokenizer


class GeneticVariantEncoder:
    def __init__(self, tokenizer_path, max_seq_len, variant_token_len=5):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.variant_token_len = variant_token_len

    def fit(self, sequences):
        return self

    def encode_variant(self, variant):
        encoding = self.tokenizer(
            variant,
            return_tensors="pt",
            add_special_tokens=False,
            padding="max_length",
            truncation=True,
            max_length=self.variant_token_len,
        )
        tokens = encoding["input_ids"].squeeze(0)
        masks = encoding["attention_mask"].squeeze(0)
        return tokens, masks

    def encode_all(self, variant_lists, features_list=None):
        print("Encoding sequences to fixed-length variant tokens...")
        all_token_ids = []
        all_attention_masks = []
        all_variant_presence_masks = []

        for variants in tqdm(variant_lists, total=len(variant_lists)):
            encoded = [self.encode_variant(v) for v in variants]
            token_ids = [e[0] for e in encoded]
            attention_masks = [e[1] for e in encoded]

            num_variants = len(token_ids)
            variant_presence = [True] * num_variants

            pad_len = self.max_seq_len - num_variants
            if pad_len > 0:
                pad_token = torch.tensor([self.tokenizer.pad_token_id] * self.variant_token_len, dtype=torch.long)
                token_ids += [pad_token] * pad_len
                pad_token_att = torch.tensor([0] * self.variant_token_len, dtype=torch.long)
                attention_masks += [pad_token_att] * pad_len
                variant_presence += [False] * pad_len

            all_token_ids.append(torch.stack(token_ids))
            all_attention_masks.append(torch.stack(attention_masks))
            all_variant_presence_masks.append(torch.tensor(variant_presence, dtype=torch.bool))

        return all_token_ids, all_attention_masks, all_variant_presence_masks

    @property
    def vocab_size(self):
        return self.tokenizer.vocab_size
