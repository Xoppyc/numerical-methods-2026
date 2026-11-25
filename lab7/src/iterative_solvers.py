import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def generate_diagonally_dominant_system(n: int = 10, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    A = np.random.uniform(-5.0, 5.0, (n, n))
    for i in range(n):
        # Strict diagonal dominance to guarantee convergence
        A[i, i] = np.sum(np.abs(A[i])) + 10.0

    x_exact = np.ones(n, dtype=float)
    b = A @ x_exact
    return A, b, x_exact


def vector_norm(v: np.ndarray) -> float:
    return float(np.max(np.abs(v)))


def matrix_norm(M: np.ndarray) -> float:
    return float(np.max(np.sum(np.abs(M), axis=1)))


def simple_iteration(A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> tuple[np.ndarray, list[float]]:
    # x^{(k+1)} = x^{(k)} - tau * (A x^{(k)} - b)
    # Optimal tau = 2 / (lambda_max + lambda_min) or tau = 1 / ||A||_inf
    tau = 0.9 / matrix_norm(A)
    x = x0.copy()
    history = [vector_norm(x - np.ones_like(x))]

    for _ in range(max_iter):
        r = A @ x - b
        if vector_norm(r) < tol:
            break
        x = x - tau * r
        history.append(vector_norm(A @ x - b))

    return x, history


def jacobi_method(A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> tuple[np.ndarray, list[float]]:
    n = len(b)
    x = x0.copy()
    history = [vector_norm(A @ x - b)]

    D = np.diag(A)
    R = A - np.diag(D)

    for _ in range(max_iter):
        r = A @ x - b
        if vector_norm(r) < tol:
            break
        x = (b - R @ x) / D
        history.append(vector_norm(A @ x - b))

    return x, history


def seidel_method(A: np.ndarray, b: np.ndarray, x0: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> tuple[np.ndarray, list[float]]:
    n = len(b)
    x = x0.copy()
    history = [vector_norm(A @ x - b)]

    for _ in range(max_iter):
        r = A @ x - b
        if vector_norm(r) < tol:
            break
        for i in range(n):
            s1 = sum(A[i, j] * x[j] for j in range(i))
            s2 = sum(A[i, j] * x[j] for j in range(i + 1, n))
            x[i] = (b[i] - s1 - s2) / A[i, i]
        history.append(vector_norm(A @ x - b))

    return x, history


def run_lab7_experiment(n: int = 10, tol: float = 1e-10) -> dict:
    data_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab7/data")
    plots_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab7/plots")
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    A, b, x_exact = generate_diagonally_dominant_system(n)
    np.savetxt(data_dir / "matrix_A.txt", A, fmt="%.8f")
    np.savetxt(data_dir / "vector_b.txt", b, fmt="%.8f")

    x0 = np.zeros(n, dtype=float)

    x_simple, hist_simple = simple_iteration(A, b, x0, tol=tol)
    x_jacobi, hist_jacobi = jacobi_method(A, b, x0, tol=tol)
    x_seidel, hist_seidel = seidel_method(A, b, x0, tol=tol)

    # Plot convergence
    plt.figure(figsize=(7, 4), dpi=150)
    plt.semilogy(range(len(hist_simple)), hist_simple, "r.-", label=f"Проста ітерація ({len(hist_simple)-1} іт.)")
    plt.semilogy(range(len(hist_jacobi)), hist_jacobi, "g.-", label=f"Метод Якобі ({len(hist_jacobi)-1} іт.)")
    plt.semilogy(range(len(hist_seidel)), hist_seidel, "b.-", label=f"Метод Зейделя ({len(hist_seidel)-1} іт.)", linewidth=2)
    plt.axhline(tol, color="gray", linestyle="--", label=r"Точність $\varepsilon = 10^{-10}$")
    plt.title("Порівняння швидкості збіжності ітераційних методів СЛАР")
    plt.xlabel("Номер ітерації")
    plt.ylabel(r"Невиязка $\|A x^{(k)} - b\|_\infty$")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "slae_iterative_convergence.png")
    plt.close()

    return {
        "n": n,
        "norm_A": matrix_norm(A),
        "iters_simple": len(hist_simple) - 1,
        "iters_jacobi": len(hist_jacobi) - 1,
        "iters_seidel": len(hist_seidel) - 1,
        "err_simple": vector_norm(x_simple - x_exact),
        "err_jacobi": vector_norm(x_jacobi - x_exact),
        "err_seidel": vector_norm(x_seidel - x_exact),
    }


if __name__ == "__main__":
    res = run_lab7_experiment(10, tol=1e-10)
    print(f"Норма матриці ||A||: {res['norm_A']:.4f}")
    print(f"Проста ітерація: {res['iters_simple']} ітерацій, похибка: {res['err_simple']:.2e}")
    print(f"Метод Якобі    : {res['iters_jacobi']} ітерацій, похибка: {res['err_jacobi']:.2e}")
    print(f"Метод Зейделя  : {res['iters_seidel']} ітерацій, похибка: {res['err_seidel']:.2e}")
