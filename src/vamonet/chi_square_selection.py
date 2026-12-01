"""
Optional chi-square SNP feature selection.

This step is not required to train VampNet - it is provided for
reference / reproducibility of the feature-selection step used in the
paper. `presence_absence_input` is only used here; pathA/pathB/y are
otherwise untouched.
"""

import numpy as np
from sklearn.feature_selection import chi2
from scipy.sparse import csr_matrix


def chi_square_full_update(data, k=11567, p_threshold=0.001):

    print("\n================ Chi-Square Full Dataset Update ================\n")

    # -------------------------
    # Extract inputs
    # -------------------------
    X = data['presence_absence_input']   # (N, SNPs)
    y = np.array(data['y'])

    pathA = data['pathA_input']          # list length N
    pathB = data['pathB_input']          # list/array length N

    N = len(y)

    print("Samples:", N)
    print("Original SNP shape:", X.shape)

    # -------------------------
    # Sparse safety
    # -------------------------
    if not isinstance(X, csr_matrix):
        X = csr_matrix(X)

    # -------------------------
    # Chi-square test
    # -------------------------
    chi_scores, p_values = chi2(X, y)

    chi_scores = np.nan_to_num(chi_scores)
    p_values = np.nan_to_num(p_values, nan=1.0)

    # -------------------------
    # Select SNPs
    # -------------------------
    if p_threshold is not None:
        selected_idx = np.where(p_values < p_threshold)[0]
        print(f"Using p-value threshold: {p_threshold}")
    else:
        selected_idx = np.argsort(chi_scores)[::-1][:k]
        print(f"Selecting top-k SNPs: {k}")

    print("Selected SNPs:", len(selected_idx))

    # -------------------------
    # Filter SNP matrix ONLY
    # -------------------------
    X_selected = X[:, selected_idx]

    # -------------------------
    # IMPORTANT: KEEP ROW ALIGNMENT
    # (NO CHANGE to samples, only features)
    # -------------------------
    pathA_new = [pathA[i] for i in range(N)]
    pathB_new = [pathB[i] for i in range(N)]
    y_new = y.copy()

    # -------------------------
    # Update dictionary
    # -------------------------
    data_updated = {
        "presence_absence_input": X_selected,
        "pathA_input": pathA_new,
        "pathB_input": pathB_new,
        "y": y_new,
        "snp_index": {i: idx for i, idx in enumerate(selected_idx)},
        "all_snps": [data['all_snps'][i] for i in selected_idx]
    }

    # -------------------------
    # Print stats
    # -------------------------
    print("\n================ DONE ================\n")
    print("New SNP shape:", X_selected.shape)
    print("pathA size:", len(pathA_new))
    print("pathB size:", len(pathB_new))
    print("labels size:", len(y_new))

    return data_updated, selected_idx, chi_scores, p_values
