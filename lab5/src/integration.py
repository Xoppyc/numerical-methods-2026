import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path


def server_load_function(x: float | np.ndarray) -> float | np.ndarray:
    return 50.0 + 20.0 * np.sin(x / 4.0) + 5.0 * np.exp(-0.2 * x) - 2.0


def exact_integral(a: float, b: float) -> float:
    # F(x) = (50 - 2)*x - 20 * 4 * cos(x/4) + 5 / (-0.2) * exp(-0.2 * x)
    # F(x) = 48*x - 80*cos(x/4) - 25*exp(-0.2*x)
    def antiderivative(x: float) -> float:
        return 48.0 * x - 80.0 * np.cos(x / 4.0) - 25.0 * np.exp(-0.2 * x)

    return float(antiderivative(b) - antiderivative(a))


def simpson_rule(a: float, b: float, n: int) -> float:
    if n % 2 != 0:
        n += 1
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = server_load_function(x)
    integral = (h / 3.0) * (y[0] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]) + y[-1])
    return float(integral)


def runge_romberg(i_h: float, i_half_h: float, p: int = 4) -> float:
    return i_half_h + (i_half_h - i_h) / (2.0**p - 1.0)


def aitken_extrapolation(i1: float, i2: float, i3: float) -> tuple[float, float]:
    denom = i3 - 2.0 * i2 + i1
    if abs(denom) < 1e-15:
        return i3, 4.0
    i_aitken = (i1 * i3 - i2**2) / denom
    ratio = (i1 - i2) / (i2 - i3)
    p_est = np.log2(ratio) if ratio > 0 else 4.0
    return i_aitken, p_est


def adaptive_simpson(a: float, b: float, tol: float = 1e-12) -> tuple[float, int]:
    eval_count = 0

    def simpson_step(x0: float, x1: float, f0: float, f1: float, fm: float) -> float:
        return (x1 - x0) / 6.0 * (f0 + 4.0 * fm + f1)

    def recursive_step(x0: float, x1: float, f0: float, f1: float, fm: float, whole: float, tol_sub: float) -> float:
        nonlocal eval_count
        xm = (x0 + x1) / 2.0
        x_left_mid = (x0 + xm) / 2.0
        x_right_mid = (xm + x1) / 2.0

        f_left_mid = server_load_function(x_left_mid)
        f_right_mid = server_load_function(x_right_mid)
        eval_count += 2

        left = simpson_step(x0, xm, f0, fm, f_left_mid)
        right = simpson_step(xm, x1, fm, f1, f_right_mid)
        one_step = left + right
        delta = one_step - whole

        if abs(delta) <= 15.0 * tol_sub:
            return one_step + delta / 15.0
        return (
            recursive_step(x0, xm, f0, fm, f_left_mid, left, tol_sub / 2.0)
            + recursive_step(xm, x1, fm, f1, f_right_mid, right, tol_sub / 2.0)
        )

    f_a = server_load_function(a)
    f_b = server_load_function(b)
    m = (a + b) / 2.0
    f_m = server_load_function(m)
    eval_count = 3
    init_val = simpson_step(a, b, f_a, f_b, f_m)
    res = recursive_step(a, b, f_a, f_b, f_m, init_val, tol)
    return res, eval_count


def generate_plots(a: float, b: float, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    exact = exact_integral(a, b)

    # 1. Load plot f(x)
    x = np.linspace(a, b, 500)
    y = server_load_function(x)

    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(x, y, 'b-', label=r"$f(x) = 50 + 20\sin(x/4) + 5e^{-0.2x} - 2$", linewidth=2)
    plt.fill_between(x, y, color='lightblue', alpha=0.4, label=f"Площа I0 = {exact:.4f}")
    plt.title("Профіль інтенсивності навантаження на сервер f(x)")
    plt.xlabel("Час t, год")
    plt.ylabel("Навантаження f(x), %")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "server_load_profile.png")
    plt.close()

    # 2. Error vs N
    n_values = np.arange(10, 1002, 2)
    errors = [abs(simpson_rule(a, b, int(n)) - exact) for n in n_values]

    plt.figure(figsize=(7, 4), dpi=150)
    plt.loglog(n_values, errors, 'r.-', label="Похибка формули Сімпсона e(N)")
    plt.axhline(1e-12, color='green', linestyle='--', label=r"Задана точність $\varepsilon = 10^{-12}$")
    plt.title("Залежність похибки e(N) від числа розбиттів N (log-log)")
    plt.xlabel("Число розбиттів N")
    plt.ylabel("Похибка |I(N) - I0|")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "simpson_error_vs_n.png")
    plt.close()

    print(f"Графіки збережено в {out_dir}")


if __name__ == "__main__":
    a, b = 0.0, 24.0
    out_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab5/plots")
    exact = exact_integral(a, b)
    print(f"Точний інтеграл I0 на [{a}; {b}]: {exact:.12f}")

    generate_plots(a, b, out_dir)

    n_test = [10, 20, 50, 100, 200, 500, 1000]
    print("\n--- Результати складової формули Сімпсона ---")
    print(f"{'N':<8} | {'I(N)':<16} | {'Похибка':<14}")
    print("-" * 44)
    for n in n_test:
        val = simpson_rule(a, b, n)
        err = abs(val - exact)
        print(f"{n:<8} | {val:<16.10f} | {err:<14.2e}")

    # Runge-Romberg & Aitken on N=10, 20, 40
    i1 = simpson_rule(a, b, 10)
    i2 = simpson_rule(a, b, 20)
    i3 = simpson_rule(a, b, 40)

    rr_val = runge_romberg(i1, i2, p=4)
    rr_err = abs(rr_val - exact)

    aitken_val, p_est = aitken_extrapolation(i1, i2, i3)
    aitken_err = abs(aitken_val - exact)

    print("\n--- Уточнення методами Рунге-Ромберга та Ейткена ---")
    print(f"I(N=10)       : {i1:.10f} (Похибка: {abs(i1 - exact):.2e})")
    print(f"I(N=20)       : {i2:.10f} (Похибка: {abs(i2 - exact):.2e})")
    print(f"I(N=40)       : {i3:.10f} (Похибка: {abs(i3 - exact):.2e})")
    print(f"Рунге-Ромберг : {rr_val:.12f} (Похибка: {rr_err:.2e})")
    print(f"Ейткен        : {aitken_val:.12f} (Похибка: {aitken_err:.2e}, p={p_est:.4f})")

    # Adaptive Simpson
    adapt_val, evals = adaptive_simpson(a, b, tol=1e-12)
    adapt_err = abs(adapt_val - exact)
    print(f"\n--- Адаптивний алгоритм (tol=1e-12) ---")
    print(f"Значення      : {adapt_val:.12f}")
    print(f"Похибка       : {adapt_err:.2e}")
    print(f"Кількість evals: {evals}")
