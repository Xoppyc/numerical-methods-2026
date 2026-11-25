import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def generate_system(n: int = 10, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(seed)
    # Generate diagonally dominant matrix to ensure numerical stability
    A = np.random.uniform(-10.0, 10.0, (n, n))
    for i in range(n):
        A[i, i] = np.sum(np.abs(A[i])) + 5.0

    x_exact = np.ones(n, dtype=float)
    b = A @ x_exact
    return A, b, x_exact


def save_matrix(path: Path, mat: np.ndarray) -> None:
    np.savetxt(path, mat, fmt="%.8f")


def load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path)


def lu_decomposition(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = A.shape[0]
    L = np.eye(n, dtype=float)
    U = np.zeros((n, n), dtype=float)

    for i in range(n):
        # Upper triangle
        for k in range(i, n):
            s = sum(L[i, j] * U[j, k] for j in range(i))
            U[i, k] = A[i, k] - s

        # Lower triangle
        for k in range(i + 1, n):
            s = sum(L[k, j] * U[j, i] for j in range(i))
            if abs(U[i, i]) < 1e-15:
                raise ValueError("Zero pivot encountered in LU decomposition")
            L[k, i] = (A[k, i] - s) / U[i, i]

    return L, U


def solve_lu(L: np.ndarray, U: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(b)
    # Forward substitution Ly = b
    y = np.zeros(n, dtype=float)
    for i in range(n):
        s = sum(L[i, j] * y[j] for j in range(i))
        y[i] = b[i] - s

    # Backward substitution Ux = y
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = sum(U[i, j] * x[j] for j in range(i + 1, n))
        x[i] = (y[i] - s) / U[i, i]

    return x


def vector_norm(v: np.ndarray) -> float:
    return float(np.max(np.abs(v)))


def iterative_refinement(
    A: np.ndarray, b: np.ndarray, L: np.ndarray, U: np.ndarray, x0: np.ndarray, tol: float = 1e-12, max_iter: int = 20
) -> tuple[np.ndarray, list[float]]:
    x = x0.copy()
    history = [vector_norm(A @ x - b)]

    for it in range(max_iter):
        r = b - A @ x
        res_norm = vector_norm(r)
        if res_norm < tol:
            break
        # Solve A * dx = r using existing LU
        dx = solve_lu(L, U, r)
        x += dx
        history.append(vector_norm(A @ x - b))

    return x, history


def run_lab6_experiment(n: int = 10) -> dict:
    data_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab6/data")
    plots_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab6/plots")
    data_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    A, b, x_exact = generate_system(n)
    save_matrix(data_dir / "matrix_A.txt", A)
    save_matrix(data_dir / "vector_b.txt", b)

    L, U = lu_decomposition(A)
    save_matrix(data_dir / "matrix_L.txt", L)
    save_matrix(data_dir / "matrix_U.txt", U)

    # Solve via LU
    x_lu = solve_lu(L, U, b)
    err_lu = vector_norm(x_lu - x_exact)
    res_lu = vector_norm(A @ x_lu - b)

    # Iterative refinement
    x_refined, history = iterative_refinement(A, b, L, U, x_lu, tol=1e-15)
    err_refined = vector_norm(x_refined - x_exact)

    # Plot convergence
    plt.figure(figsize=(7, 4), dpi=150)
    plt.semilogy(range(len(history)), history, "bo-", linewidth=2, markersize=6)
    plt.title("Збіжність ітераційного уточнення розв'язку СЛАР (LU-розклад)")
    plt.xlabel("Номер ітерації уточнення")
    plt.ylabel(r"Невиязка $\|A x^{(k)} - b\|_\infty$")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(plots_dir / "lu_refinement_convergence.png")
    plt.close()

    return {
        "n": n,
        "x_exact": x_exact,
        "x_lu": x_lu,
        "err_lu": err_lu,
        "res_lu": res_lu,
        "x_refined": x_refined,
        "err_refined": err_refined,
        "history": history,
    }


if __name__ == "__main__":
    res = run_lab6_experiment(10)
    print(f"Розмірність системи n: {res['n']}")
    print(f"Похибка LU розв'язку: {res['err_lu']:.2e}")
    print(f"Початкова невязка: {res['res_lu']:.2e}")
    print(f"Ітерацій уточнення: {len(res['history']) - 1}")
    print(f"Кінцева невязка: {res['history'][-1]:.2e}")
    print(f"Похибка уточненого розв'язку: {res['err_refined']:.2e}")
