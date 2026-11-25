import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# -------------------------------------------------------------
# Part 1: Transcendental equation f(x) = exp(-x) - sin(x) = 0
# Roots in [0, 4]: x1 ~ 0.58853 (decreasing), x2 ~ 3.09636 (increasing)
# -------------------------------------------------------------
def f_trans(x: float | np.ndarray) -> float | np.ndarray:
    return np.exp(-x) - np.sin(x)


def df_trans(x: float | np.ndarray) -> float | np.ndarray:
    return -np.exp(-x) - np.cos(x)


def d2f_trans(x: float | np.ndarray) -> float | np.ndarray:
    return np.exp(-x) + np.sin(x)


def newton_method(x0: float, tol: float = 1e-10, max_iter: int = 100) -> tuple[float, int, list[float]]:
    x = x0
    history = [abs(f_trans(x))]
    for it in range(1, max_iter + 1):
        fx = f_trans(x)
        dfx = df_trans(x)
        dx = fx / dfx
        x_new = x - dx
        history.append(abs(f_trans(x_new)))
        if abs(f_trans(x_new)) < tol and abs(x_new - x) < tol:
            return x_new, it, history
        x = x_new
    return x, max_iter, history


def secant_method(x0: float, x1: float, tol: float = 1e-10, max_iter: int = 100) -> tuple[float, int, list[float]]:
    history = [abs(f_trans(x1))]
    for it in range(1, max_iter + 1):
        f0 = f_trans(x0)
        f1 = f_trans(x1)
        if abs(f1 - f0) < 1e-15:
            break
        x_new = x1 - f1 * (x1 - x0) / (f1 - f0)
        history.append(abs(f_trans(x_new)))
        if abs(f_trans(x_new)) < tol and abs(x_new - x1) < tol:
            return x_new, it, history
        x0, x1 = x1, x_new
    return x1, max_iter, history


def chebyshev_method(x0: float, tol: float = 1e-10, max_iter: int = 100) -> tuple[float, int, list[float]]:
    # x_{k+1} = x_k - f/f' - 0.5 * (f^2 * f'') / (f'^3)
    x = x0
    history = [abs(f_trans(x))]
    for it in range(1, max_iter + 1):
        fx = f_trans(x)
        dfx = df_trans(x)
        d2fx = d2f_trans(x)
        step = fx / dfx + 0.5 * (fx**2 * d2fx) / (dfx**3)
        x_new = x - step
        history.append(abs(f_trans(x_new)))
        if abs(f_trans(x_new)) < tol and abs(x_new - x) < tol:
            return x_new, it, history
        x = x_new
    return x, max_iter, history


# -------------------------------------------------------------
# Part 2: Polynomial P(x) = x^3 - 3x^2 + 4x - 12 = (x - 3)(x^2 + 4)
# Roots: x = 3, and x = +/- 2i
# -------------------------------------------------------------
def horner_eval(poly_coeffs: list[float], x: float) -> tuple[float, list[float]]:
    # poly: a_n x^n + ... + a_0
    b = [poly_coeffs[0]]
    for a in poly_coeffs[1:]:
        b.append(b[-1] * x + a)
    # b[-1] is P(x), b[:-1] are coefficients of quotient Q(x)
    return b[-1], b[:-1]


def newton_horner(poly_coeffs: list[float], x0: float, tol: float = 1e-10, max_iter: int = 100) -> tuple[float, int]:
    x = x0
    for it in range(1, max_iter + 1):
        px, q_coeffs = horner_eval(poly_coeffs, x)
        dpx, _ = horner_eval(q_coeffs, x)
        dx = px / dpx
        x_new = x - dx
        if abs(px) < tol and abs(dx) < tol:
            return x_new, it
        x = x_new
    return x, max_iter


def lin_method_quadratic_factor(poly_coeffs: list[float], p0: float = 0.0, q0: float = 3.0, tol: float = 1e-10, max_iter: int = 100) -> tuple[float, float, int]:
    # Factorize P(x) by quadratic divisor x^2 + p*x + q
    # For x^3 - 3x^2 + 4x - 12 and root x=3: factor is x^2 + 0x + 4 -> p=0, q=4
    p, q = p0, q0
    n = len(poly_coeffs) - 1 # degree 3
    a = poly_coeffs

    for it in range(1, max_iter + 1):
        # Synthetic division by x^2 + px + q
        b = [0.0] * (n + 1)
        b[0] = a[0]
        b[1] = a[1] - p * b[0]
        for k in range(2, n - 1):
            b[k] = a[k] - p * b[k-1] - q * b[k-2]
        # For cubic polynomial, quotient is degree 1: b[0]*x + b[1]
        # Remainder: R(x) = (a2 - p*b1 - q*b0)*x + (a3 - q*b1)
        # Lin's recurrence for p and q:
        p_new = (a[2] - q * b[0]) / b[1] if abs(b[1]) > 1e-12 else p
        q_new = a[3] / b[1] if abs(b[1]) > 1e-12 else q
        
        if abs(p_new - p) < tol and abs(q_new - q) < tol:
            return p_new, q_new, it
        p, q = p_new, q_new

    return p, q, max_iter


def run_lab8_experiment() -> dict:
    plots_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab8/plots")
    data_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab8/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tabulation of transcendental function
    x_tab = np.arange(0.0, 4.01, 0.05)
    f_tab = f_trans(x_tab)
    np.savetxt(data_dir / "transcendental_tabulation.txt", np.column_stack([x_tab, f_tab]), fmt="%.4f %.6f")

    # Plot transcendental function
    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(x_tab, f_tab, 'b-', label=r"$f(x) = e^{-x} - \sin(x)$", linewidth=2)
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.plot([0.5885, 3.0964], [0, 0], 'ro', label="Корені x1 ≈ 0.5885, x2 ≈ 3.0964")
    plt.title(r"Графік функції $f(x) = e^{-x} - \sin(x)$")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "transcendental_roots.png")
    plt.close()

    # Solve root 1 (x0 = 0.5)
    r1_newton, it_n1, _ = newton_method(0.5)
    r1_secant, it_s1, _ = secant_method(0.4, 0.5)
    r1_cheb, it_c1, _ = chebyshev_method(0.5)

    # Solve root 2 (x0 = 3.2)
    r2_newton, it_n2, _ = newton_method(3.2)
    r2_secant, it_s2, _ = secant_method(3.3, 3.2)
    r2_cheb, it_c2, _ = chebyshev_method(3.2)

    # Part 2: Polynomial x^3 - 3x^2 + 4x - 12
    poly = [1.0, -3.0, 4.0, -12.0]
    np.savetxt(data_dir / "poly_coeffs.txt", poly, fmt="%.2f")

    real_root, it_poly_newton = newton_horner(poly, x0=2.0)
    # Lin's method for quadratic factor x^2 + 4 -> p=0, q=4
    p_lin, q_lin, it_lin = lin_method_quadratic_factor(poly, p0=0.1, q0=3.8)

    # Plot polynomial
    xp = np.linspace(-1, 4, 300)
    yp = [horner_eval(poly, xi)[0] for xi in xp]
    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(xp, yp, 'g-', label=r"$P(x) = x^3 - 3x^2 + 4x - 12$", linewidth=2)
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.plot(real_root, 0, 'mo', label=f"Дійсний корінь x = {real_root:.4f}")
    plt.title(r"Поліном $P(x) = (x - 3)(x^2 + 4)$ з комплексними коренями $\pm 2i$")
    plt.xlabel("x")
    plt.ylabel("P(x)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "polynomial_roots.png")
    plt.close()

    return {
        "r1_newton": r1_newton, "it_n1": it_n1,
        "r1_secant": r1_secant, "it_s1": it_s1,
        "r1_cheb": r1_cheb, "it_c1": it_c1,
        "r2_newton": r2_newton, "it_n2": it_n2,
        "r2_secant": r2_secant, "it_s2": it_s2,
        "r2_cheb": r2_cheb, "it_c2": it_c2,
        "real_root": real_root, "it_poly_newton": it_poly_newton,
        "p_lin": p_lin, "q_lin": q_lin, "it_lin": it_lin,
    }


if __name__ == "__main__":
    res = run_lab8_experiment()
    print("--- Корінь 1 (спадання) ---")
    print(f"Ньютон  : {res['r1_newton']:.8f} ({res['it_n1']} іт.)")
    print(f"Хорди   : {res['r1_secant']:.8f} ({res['it_s1']} іт.)")
    print(f"Чебишев : {res['r1_cheb']:.8f} ({res['it_c1']} іт.)")

    print("\n--- Корінь 2 (зростання) ---")
    print(f"Ньютон  : {res['r2_newton']:.8f} ({res['it_n2']} іт.)")
    print(f"Хорди   : {res['r2_secant']:.8f} ({res['it_s2']} іт.)")
    print(f"Чебишев : {res['r2_cheb']:.8f} ({res['it_c2']} іт.)")

    print("\n--- Алгебраїчний поліном ---")
    print(f"Дійсний корінь Ньютона-Горнера: {res['real_root']:.8f} ({res['it_poly_newton']} іт.)")
    print(f"Факторизація Ліна: p = {res['p_lin']:.6f}, q = {res['q_lin']:.6f} ({res['it_lin']} іт.) -> корені ±{np.sqrt(res['q_lin']):.4f}i")
