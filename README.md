
# VAMP-Net: Variant-quality-Aware Multi-Path Network

**VAMP-Net** an Interpretable Multi-Path Fusion Architecture for *Mycobacterium Tuberculosis* **MTB Drug Resistance Prediction**.

VAMP-Net addresses a critical gap in genomic modeling by disentangling biological causality from technical sequencing noise. By leveraging a Set Attention Transformer and a Quality-Aware CNN, the Nettwork provides robust, auditable resistance calls even for rare genomic variants.

## 🏗️ Architecture Overview
![VAMP-Net Architecture](https://github.com/Aicha-AI/VAMP-Net.MTB-Drug-Resistance/blob/main/Figures/model_architecture_detailed_new.png)
 
*Overview of the Multi-Path design.*

The **dual-pathway design**:

1. **Path 1 (Biological Topology):** Utilizes a **Set Attention Transformer (SAB)** to process genomic variant sequences as unordered sets. It captures high-order *epistatic interactions* while maintaining permutation invariance.
2. **Path 2 (Technical Confidence):** Employs a **Quality-Aware 1D-CNN** to process multi-channel VCF features (e.g., FRS, Depth), extracting patterns of sequencing reliability.

### 🔗 Adaptive Fusion
The outputs are integrated at a **Late Fusion Node** via an adaptive gating mechanism, allowing technical confidence to modulate biological findings for superior predictive performance.

## ✨ Key Features

* **Compositional Tokenization:** Handles rare/OOV variants by breaking them into fundamental sub-units (coordinates, nucleotides, delimiters).
* **Permutation Invariance:** Treats genomic mutations as a set rather than an artificial sequence.
* **Learnable Quality Aware:** Moves beyond binary VCF filters to learn from the continuous spectrum of sequencing confidence.
* **Interpretability:** Attention maps and fusion gates provide clinical insights into "why" a resistance call was made.

## Project layout

```text
VampNet/
├── requirements.txt
├── scripts/
│   └── train.py                 # CLI entry point
└── src/
    └── vampnet/
        ├── utils.py             # seeding / device helpers
        ├── data_loading.py      # pickle loading
        ├── chi_square_selection.py  # OPTIONAL SNP feature selection
        ├── tokenizer_utils.py   # WordPiece tokenizer + variant encoder
        ├── dataset.py           # DrugDataset, prepare_data, data loaders
        ├── layers.py            # MAB / SAB / PMA / gated fusion building blocks
        ├── model.py             # DrugResistanceModel (VampNet)
        ├── metrics.py           # binary classification metrics
        ├── attention.py         # attention-based SNP importance (XAI)
        ├── engine.py            # train/eval loops
        └── experiment.py        # multi-seed experiment runner
```

## Data format
Each drug's data is a pickle file containing a dict with:
- path-1_input: list[list[str]] — per-sample list of SNP/variant token strings.
- path-2_input: list[np.ndarray] — per-sample array of shape [num_variants, num_features].
- y: binary labels (0 = susceptible, 1 = resistant).
- (optional, only needed for --use-chi-square) presence_absence_input (SNP x sample matrix) and all_snps (SNP name list).

Place your files in a single directory and point --data-dir at it; see vampnet/data_loading.py:DATA_FILENAMES for the expected filenames per drug code (edit this mapping to match your own file names).

## Usage
pip install -r requirements.txt

python scripts/train.py \
  --drug RFB \
  --data-dir ./data \
  --output-dir ./runs/RFB \
  --num-epochs 10 \
  --seeds 42 123 2024

This will:
1. Load the drug's pickle file.
2. (Optionally) run chi-square SNP feature selection (--use-chi-square).
3. Train a WordPiece tokenizer over the SNP/variant vocabulary (or load an existing one with --tokenizer-dir).
4. Build train/val/test loaders with class-balanced undersampling on the training split.
5. Train VampNet across the given random seeds, saving the best checkpoint per seed and a per-seed / aggregated metrics CSV to --output-dir.

* Hyperparameters: 

Default hyperparameters in scripts/train.py (--emb-dim, --hidden-dim, --dropout, etc.) reflect the configuration used in the paper's experiments; override any of them from the command line.

* Notes
The chi-square feature selection step (chi_square_selection.py) is provided for reference/reproducibility only — it is not required to train or use VampNet.
layers.py includes attribution comments for code adapted from the Set Transformer reference implementation (Lee et al., 2019).

## 📝 Citation

Boutorh, A., Baghdadi, K.H. & Daoud, A. VAMP-Net: a variant-quality-aware, interpretable permutation-invariant multi-path network for auditable MTB drug-resistance. Appl Intell 56, 508 (2026). https://doi.org/10.1007/s10489-026-07496-4

## 🏛️ Institutional Support
Developed at the National School of Artificial Intelligence (ENSIA)
Algiers, Algeria

