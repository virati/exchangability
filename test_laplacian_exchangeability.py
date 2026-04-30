import numpy as np
from numpy.random import default_rng
from main import assess_matrix_exchangeability


def _random_graph_laplacian(n_nodes, edge_prob, rng):
    """Generate a random graph Laplacian from an Erdős-Rényi model."""
    A = rng.random((n_nodes, n_nodes))
    A = np.tril(A, -1)  # lower triangle
    A = A + A.T  # symmetric
    A[A < edge_prob] = 0
    A[A >= edge_prob] = 1
    np.fill_diagonal(A, 0)  # no self-loops
    degrees = A.sum(axis=1)
    D = np.diag(degrees)
    return D - A


def test_exchangeable_laplacians():
    """N Laplacians from the same ER model should be exchangeable."""
    rng = default_rng(123)
    n_laplacians = 20
    n_nodes = 10
    edge_prob = 0.3

    laplacians = [
        _random_graph_laplacian(n_nodes, edge_prob, rng) for _ in range(n_laplacians)
    ]
    matrix = np.array([L.flatten() for L in laplacians])

    result = assess_matrix_exchangeability(matrix, n_permutations=1000, seed=42)

    print("Test: Exchangeable Laplacians (all ER(n=10, p=0.3))")
    print(f"  is_exchangeable: {result['is_exchangeable']}")
    print(f"  p_value_means: {result['p_value_means']:.4f}")
    print(f"  p_value_stds: {result['p_value_stds']:.4f}")

    assert result["is_exchangeable"], (
        f"Expected exchangeable, got p_means={result['p_value_means']:.4f}, "
        f"p_stds={result['p_value_stds']:.4f}"
    )
    print("  PASSED\n")
    return True


def test_non_exchangeable_laplacians():
    """N Laplacians from two different ER models should NOT be exchangeable."""
    rng = default_rng(456)
    n_laplacians = 20
    n_nodes = 10
    edge_prob_low = 0.1
    edge_prob_high = 0.7

    # First half: sparse graphs; second half: dense graphs
    laplacians = []
    for _ in range(n_laplacians // 2):
        laplacians.append(_random_graph_laplacian(n_nodes, edge_prob_low, rng))
    for _ in range(n_laplacians // 2):
        laplacians.append(_random_graph_laplacian(n_nodes, edge_prob_high, rng))

    matrix = np.array([L.flatten() for L in laplacians])

    result = assess_matrix_exchangeability(matrix, n_permutations=1000, seed=42)

    print("Test: Non-exchangeable Laplacians (ER(n=10, p=0.1) vs ER(n=10, p=0.7))")
    print(f"  is_exchangeable: {result['is_exchangeable']}")
    print(f"  p_value_means: {result['p_value_means']:.4f}")
    print(f"  p_value_stds: {result['p_value_stds']:.4f}")

    assert not result["is_exchangeable"], (
        f"Expected non-exchangeable, got p_means={result['p_value_means']:.4f}, "
        f"p_stds={result['p_value_stds']:.4f}"
    )
    print("  PASSED\n")
    return True


if __name__ == "__main__":
    test_exchangeable_laplacians()
    test_non_exchangeable_laplacians()
    print("All tests passed.")
