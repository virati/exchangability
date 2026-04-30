import numpy as np
from numpy.random import default_rng


def demonstrate_exchangeability():
    """
    Demonstrates exchangeable vs non-exchangeable matrices for permutation testing.

    Exchangeability means the joint distribution is invariant under permutations
    of rows. Under the null hypothesis, labels can be swapped without changing
    the distribution.
    """
    rng = default_rng(42)

    # Exchangeable: all observations drawn from the same distribution N(0, 1)
    # Permuting rows does not change the joint distribution
    exchangeable_matrix = rng.normal(loc=0, scale=1, size=(5, 4))

    # Non-exchangeable: rows come from different distributions
    # Row group 0-1 ~ N(5, 1), row group 2-4 ~ N(0, 1)
    # Permuting rows changes the joint distribution
    non_exchangeable_matrix = np.vstack(
        [
            rng.normal(loc=5, scale=1, size=(2, 4)),
            rng.normal(loc=0, scale=1, size=(3, 4)),
        ]
    )

    print("Exchangeable matrix (all rows ~ N(0,1)):")
    print(np.round(exchangeable_matrix, 3))
    print(f"\nRow means: {np.round(exchangeable_matrix.mean(axis=1), 3)}")
    print(f"Row stds:  {np.round(exchangeable_matrix.std(axis=1), 3)}")

    print("\n" + "=" * 50)

    print("\nNon-exchangeable matrix (rows 0-1 ~ N(5,1), rows 2-4 ~ N(0,1)):")
    print(np.round(non_exchangeable_matrix, 3))
    print(f"\nRow means: {np.round(non_exchangeable_matrix.mean(axis=1), 3)}")
    print(f"Row stds:  {np.round(non_exchangeable_matrix.std(axis=1), 3)}")

    return exchangeable_matrix, non_exchangeable_matrix


def assess_matrix_exchangeability(matrix, n_permutations=5000, seed=None):
    """
    Assess whether the rows of a 2D matrix are exchangeable.

    Tests the null hypothesis that all rows are drawn from the same distribution
    by comparing row heterogeneity against a null distribution built from
    permuting all matrix elements (which preserves marginal structure but
    destroys any row-specific structure).

    Parameters
    ----------
    matrix : np.ndarray
        2D array of shape (n_rows, n_features).
    n_permutations : int
        Number of permutations for the null distribution.
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    dict
        Assessment results including p-value, observed statistics,
        and null distributions.
    """
    matrix = np.asarray(matrix)
    if matrix.ndim != 2:
        raise ValueError("Input must be a 2D matrix")

    rng = default_rng(seed)
    n_rows, n_cols = matrix.shape

    # Test statistics
    row_means = matrix.mean(axis=1)
    row_stds = matrix.std(axis=1)

    observed_mean_var = np.var(row_means, ddof=1)  # variance of row means
    observed_std_var = np.var(row_stds, ddof=1)  # variance of row stds
    observed_total_var = observed_mean_var + observed_std_var

    # Build null distribution by permuting all elements of the matrix
    flat = matrix.flatten()
    null_mean_vars = np.zeros(n_permutations)
    null_std_vars = np.zeros(n_permutations)

    for i in range(n_permutations):
        permuted = rng.permutation(flat).reshape(n_rows, n_cols)
        perm_means = permuted.mean(axis=1)
        perm_stds = permuted.std(axis=1)
        null_mean_vars[i] = np.var(perm_means, ddof=1)
        null_std_vars[i] = np.var(perm_stds, ddof=1)

    # P-values: proportion of null >= observed (one-sided)
    p_mean = np.mean(null_mean_vars >= observed_mean_var)
    p_std = np.mean(null_std_vars >= observed_std_var)

    is_exchangeable = (p_mean > 0.05) and (p_std > 0.05)

    return {
        "is_exchangeable": is_exchangeable,
        "p_value_means": p_mean,
        "p_value_stds": p_std,
        "observed_mean_variance": observed_mean_var,
        "observed_std_variance": observed_std_var,
        "null_mean_variance_range": (null_mean_vars.min(), null_mean_vars.max()),
        "null_std_variance_range": (null_std_vars.min(), null_std_vars.max()),
        "n_rows": n_rows,
        "n_cols": n_cols,
    }


def demonstrate_behavior_mapping_exchangeability():
    """
    Demonstrates exchangeability with respect to a behavior mapping.

    Given a matrix X and behavior vector y, if y is a fixed non-zero linear
    mapping of the rows of X (y = X @ w), then rows are NOT exchangeable with
    respect to y — the specific pairing matters. Under the null (no relationship),
    rows ARE exchangeable.

    Permutation testing shuffles the (row, behavior) pairings to build a null
    distribution and assess significance.
    """
    rng = default_rng(42)

    # --- Rebuild the exchangeable matrix for reuse ---
    exchangeable_matrix = rng.normal(loc=0, scale=1, size=(5, 4))

    # --- Non-exchangeable w.r.t. behavior: y = X @ w + noise (real relationship) ---
    true_weights = np.array([1.0, -0.5, 2.0, 0.3])  # non-zero mapping
    noise = rng.normal(0, 0.3, size=5)
    behavior_coupled = exchangeable_matrix @ true_weights + noise

    print("Matrix X (5 samples x 4 features):")
    print(np.round(exchangeable_matrix, 3))
    print(f"\nTrue weight vector w: {true_weights}")
    print(f"Behavior y = X @ w + noise: {np.round(behavior_coupled, 3)}")

    # Observed correlation between predicted and actual behavior
    predicted = exchangeable_matrix @ true_weights
    observed_r = np.corrcoef(predicted, behavior_coupled)[0, 1]
    print(f"\nObserved correlation (X@w vs y): {observed_r:.4f}")

    # Build null distribution by permuting rows of X relative to y
    n_permutations = 1000
    null_correlations = np.zeros(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(5)
        permuted_predicted = exchangeable_matrix[perm] @ true_weights
        null_correlations[i] = np.corrcoef(permuted_predicted, behavior_coupled)[0, 1]

    p_value = np.mean(np.abs(null_correlations) >= np.abs(observed_r))
    print(f"\nPermutation test (n={n_permutations}):")
    print(
        f"  Null correlation range: [{null_correlations.min():.4f}, {null_correlations.max():.4f}]"
    )
    print(f"  Observed correlation:   {observed_r:.4f}")
    print(f"  p-value: {p_value:.4f}")
    print(f"  => Rows are NOT exchangeable w.r.t. behavior (real mapping exists)")

    # --- Exchangeable w.r.t. behavior: y is independent noise ---
    behavior_independent = rng.normal(0, 1, size=5)
    observed_r_null = np.corrcoef(predicted, behavior_independent)[0, 1]
    null_correlations_null = np.zeros(n_permutations)
    for i in range(n_permutations):
        perm = rng.permutation(5)
        permuted_predicted = exchangeable_matrix[perm] @ true_weights
        null_correlations_null[i] = np.corrcoef(
            permuted_predicted, behavior_independent
        )[0, 1]

    p_value_null = np.mean(np.abs(null_correlations_null) >= np.abs(observed_r_null))
    print("\n" + "=" * 50)
    print(
        f"\nIndependent behavior y (no relationship to X): {np.round(behavior_independent, 3)}"
    )
    print(f"\nObserved correlation (X@w vs independent y): {observed_r_null:.4f}")
    print(f"Permutation test p-value: {p_value_null:.4f}")
    print(f"=> Rows ARE exchangeable w.r.t. behavior (no mapping exists)")

    return (
        exchangeable_matrix,
        behavior_coupled,
        behavior_independent,
        true_weights,
    )


def main():
    demonstrate_exchangeability()
    print("\n" + "#" * 60 + "\n")
    demonstrate_behavior_mapping_exchangeability()
    print("\n" + "#" * 60 + "\n")
    _demo_assess_matrix_exchangeability()


def _demo_assess_matrix_exchangeability():
    """Run assess_matrix_exchangeability on example matrices."""
    rng = default_rng(42)

    exchangeable = rng.normal(loc=0, scale=1, size=(50, 10))
    non_exchangeable = np.vstack(
        [
            rng.normal(loc=3, scale=1, size=(25, 10)),
            rng.normal(loc=0, scale=1, size=(25, 10)),
        ]
    )

    for label, mat in [
        ("Exchangeable (rows ~ N(0,1))", exchangeable),
        ("Non-exchangeable (rows ~ N(3,1) and N(0,1))", non_exchangeable),
    ]:
        result = assess_matrix_exchangeability(mat, seed=42)
        print(f"\n{label}:")
        print(f"  Exchangeable? {result['is_exchangeable']}")
        print(f"  p-value (means): {result['p_value_means']:.4f}")
        print(f"  p-value (stds):  {result['p_value_stds']:.4f}")
        print(f"  Observed mean var: {result['observed_mean_variance']:.4f}")
        print(
            f"  Null mean var range: [{result['null_mean_variance_range'][0]:.4f}, "
            f"{result['null_mean_variance_range'][1]:.4f}]"
        )


if __name__ == "__main__":
    main()
