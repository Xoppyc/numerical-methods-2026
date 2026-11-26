import numpy as np
import matplotlib.pyplot as plt
from typing import Callable
from pathlib import Path


# -------------------------------------------------------------
# Cauchy Problem:
# y' = f(x, y) = y - x^2 + 1,  x in [0, 2]
# Initial condition: y(0) = 0.5
# Exact analytical solution: y(x) = (x + 1)^2 - 0.5 * exp(x)
# -------------------------------------------------------------
def ode_f(x: float, y: float) -> float:
    return y - x**2 + 1.0


def exact_solution(x: float | np.ndarray) -> float | np.ndarray:
    return (x + 1.0)**2 - 0.5 * np.exp(x)


# -------------------------------------------------------------
# Part 1: Adams-Bashforth-Moulton 2nd order (Predictor-Corrector)
# Predictor: y_{n+1}^* = y_n + (h/2) * (3*f_n - f_{n-1})
# Corrector: y_{n+1} = y_n + (h/2) * (f(x_{n+1}, y_{n+1}^*) + f_n)
# -------------------------------------------------------------
def adams_pc2(
    f: Callable[[float, float], float],
    x0: float,
    y0: float,
    x_end: float,
    h: float,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    steps = int(round((x_end - x0) / h))
    x = np.linspace(x0, x_end, steps + 1)
    y = np.zeros(steps + 1)
    y[0] = y0

    # First step via Runge-Kutta 2 (Heun)
    k1 = h * f(x[0], y[0])
    k2 = h * f(x[0] + h, y[0] + k1)
    y[1] = y[0] + 0.5 * (k1 + k2)

    local_est = [0.0, 0.0]

    for n in range(1, steps):
        fn = f(x[n], y[n])
        fn_minus_1 = f(x[n-1], y[n-1])

        # Predictor (Adams-Bashforth 2)
        y_pred = y[n] + 0.5 * h * (3.0 * fn - fn_minus_1)

        # Corrector (Adams-Moulton 2 / Trapezoidal)
        fn_plus_1 = f(x[n+1], y_pred)
        y_corr = y[n] + 0.5 * h * (fn_plus_1 + fn)

        y[n+1] = y_corr
        # Local error estimate Milne: (5/12) * |y_corr - y_pred|
        err_est = (5.0 / 12.0) * abs(y_corr - y_pred)
        local_est.append(err_est)

    return x, y, local_est


# -------------------------------------------------------------
# Part 2: Classical Runge-Kutta 4th Order (RK4)
# -------------------------------------------------------------
def rk4(
    f: Callable[[float, float], float],
    x0: float,
    y0: float,
    x_end: float,
    h: float,
) -> tuple[np.ndarray, np.ndarray]:
    steps = int(round((x_end - x0) / h))
    x = np.linspace(x0, x_end, steps + 1)
    y = np.zeros(steps + 1)
    y[0] = y0

    for i in range(steps):
        xi, yi = x[i], y[i]
        k1 = f(xi, yi)
        k2 = f(xi + 0.5 * h, yi + 0.5 * h * k1)
        k3 = f(xi + 0.5 * h, yi + 0.5 * h * k2)
        k4 = f(xi + h, yi + h * k3)
        y[i+1] = yi + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return x, y


# -------------------------------------------------------------
# Adaptive Step Size RK4 with Runge's rule: |y_h - y_{h/2}| / 15
# -------------------------------------------------------------
def adaptive_rk4(
    f: Callable[[float, float], float],
    x0: float,
    y0: float,
    x_end: float,
    tol: float = 1e-6,
    h_init: float = 0.1,
) -> tuple[list[float], list[float], list[float]]:
    x_list = [x0]
    y_list = [y0]
    h_list = [h_init]

    x, y, h = x0, y0, h_init

    def step_rk4(cur_x: float, cur_y: float, step: float) -> float:
        k1 = f(cur_x, cur_y)
        k2 = f(cur_x + 0.5 * step, cur_y + 0.5 * step * k1)
        k3 = f(cur_x + 0.5 * step, cur_y + 0.5 * step * k2)
        k4 = f(cur_x + step, cur_y + step * k3)
        return cur_y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    while x < x_end:
        if x + h > x_end:
            h = x_end - x

        # 1 full step
        y_full = step_rk4(x, y, h)

        # 2 half steps
        y_half_1 = step_rk4(x, y, 0.5 * h)
        y_half_2 = step_rk4(x + 0.5 * h, y_half_1, 0.5 * h)

        # Runge error estimate
        err = abs(y_half_2 - y_full) / 15.0

        if err <= tol or h <= 1e-7:
            x += h
            y = y_half_2 + (y_half_2 - y_full) / 15.0
            x_list.append(x)
            y_list.append(y)
            h_list.append(h)

        # Adjust step
        if err > 0:
            factor = 0.9 * (tol / err)**0.2
            h = h * max(0.2, min(2.0, factor))
        else:
            h *= 2.0

    return x_list, y_list, h_list


def run_lab10_experiment() -> dict:
    plots_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab10/plots")
    data_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab10/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    x0, y0, x_end = 0.0, 0.5, 2.0
    h = 0.1

    # 1. Part 1: Adams PC 2
    xa, ya, local_est = adams_pc2(ode_f, x0, y0, x_end, h)
    y_exact_a = exact_solution(xa)
    err_adams = np.abs(ya - y_exact_a)

    # 2. Part 2: RK4
    xr, yr = rk4(ode_f, x0, y0, x_end, h)
    y_exact_r = exact_solution(xr)
    err_rk4 = np.abs(yr - y_exact_r)

    # 3. Adaptive RK4
    x_ad, y_ad, h_ad = adaptive_rk4(ode_f, x0, y0, x_end, tol=1e-6, h_init=0.1)

    # Save trajectory data
    np.savetxt(
        data_dir / "ode_solutions.txt",
        np.column_stack([xr, y_exact_r, yr, err_rk4, ya, err_adams]),
        header="x exact y_rk4 err_rk4 y_adams err_adams",
        fmt="%.6f",
    )

    # 4. Plots
    # Plot 1: Solutions comparison
    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(xr, y_exact_r, "k-", label="Аналітичний розв'язок y(x)", linewidth=2)
    plt.plot(xr, yr, "b.--", label="Рунге-Кутта 4 (h=0.1)")
    plt.plot(xa, ya, "r.:", label="Адамс предикатор-коректор (h=0.1)")
    plt.title(r"Розв'язок задачі Коші $y' = y - x^2 + 1, \quad y(0) = 0.5$")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "ode_solutions_comparison.png")
    plt.close()

    # Plot 2: Error comparison (log scale)
    plt.figure(figsize=(7, 4), dpi=150)
    plt.semilogy(xr[1:], err_rk4[1:], "b.-", label="Похибка Рунге-Кутта 4")
    plt.semilogy(xa[1:], err_adams[1:], "r.-", label="Похибка Адамса (2-й порядок)")
    plt.title("Порівняння абсолютної похибки методів чисельного інтегрування СДР")
    plt.xlabel("x")
    plt.ylabel("Абсолютна похибка |y_num - y_exact|")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "ode_errors_log.png")
    plt.close()

    # Plot 3: Adaptive step profile
    plt.figure(figsize=(7, 4), dpi=150)
    plt.step(x_ad, h_ad, "g-", where="post", linewidth=2, label="Крок інтегрування h(x)")
    plt.title(r"Профіль автоматичного вибору кроку $h(x)$ (толерантність $\varepsilon = 10^{-6}$)")
    plt.xlabel("x")
    plt.ylabel("Величина кроку h")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "adaptive_step_profile.png")
    plt.close()

    return {
        "max_err_adams": float(np.max(err_adams)),
        "max_err_rk4": float(np.max(err_rk4)),
        "adaptive_steps": len(x_ad) - 1,
        "y_end_exact": float(y_exact_r[-1]),
        "y_end_rk4": float(yr[-1]),
        "y_end_adams": float(ya[-1]),
    }


if __name__ == "__main__":
    res = run_lab10_experiment()
    print("--- Результати розв'язання задачі Коші (x in [0; 2]) ---")
    print(f"Точне значення y(2): {res['y_end_exact']:.8f}")
    print(f"Рунге-Кутта 4 y(2)  : {res['y_end_rk4']:.8f} (макс. похибка: {res['max_err_rk4']:.2e})")
    print(f"Адамс ПК2 y(2)      : {res['y_end_adams']:.8f} (макс. похибка: {res['max_err_adams']:.2e})")
    print(f"Кількість кроків адаптивного RK4: {res['adaptive_steps']}")
