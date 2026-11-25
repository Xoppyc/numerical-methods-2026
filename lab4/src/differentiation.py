import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from pathlib import Path


def moisture_function(t: float | np.ndarray) -> float | np.ndarray:
    return 50.0 * np.exp(-0.1 * t) + 5.0 * np.sin(t)


def exact_derivative(t: float | np.ndarray) -> float | np.ndarray:
    return -5.0 * np.exp(-0.1 * t) + 5.0 * np.cos(t)


def central_difference(t: float, h: float) -> float:
    return (moisture_function(t + h) - moisture_function(t - h)) / (2.0 * h)


def runge_romberg(d_h: float, d_half_h: float, p: int = 2) -> float:
    return d_half_h + (d_half_h - d_h) / (2.0**p - 1.0)


def aitken_extrapolation(d1: float, d2: float, d3: float) -> tuple[float, float]:
    denom = d3 - 2.0 * d2 + d1
    if abs(denom) < 1e-15:
        return d3, 2.0
    d_aitken = (d1 * d3 - d2**2) / denom
    
    ratio = (d1 - d2) / (d2 - d3)
    if ratio > 0:
        p_est = np.log2(ratio)
    else:
        p_est = 2.0
    return d_aitken, p_est


@dataclass(slots=True)
class DifferentiationResult:
    step: float
    value: float
    error: float


def run_analysis(t0: float = 1.0) -> dict:
    exact = float(exact_derivative(t0))
    print(f"Точне значення похідної M'(1): {exact:.10f}")

    steps = [0.1, 0.05, 0.01, 0.005, 0.0025, 0.001, 0.0005, 0.0001]
    results = []
    for h in steps:
        val = central_difference(t0, h)
        err = abs(val - exact)
        results.append(DifferentiationResult(step=h, value=val, error=err))

    # Base steps for Runge-Romberg and Aitken
    h0 = 0.01
    d1 = central_difference(t0, h0)
    d2 = central_difference(t0, h0 / 2.0)
    d3 = central_difference(t0, h0 / 4.0)

    # Runge-Romberg
    rr_val = runge_romberg(d1, d2, p=2)
    rr_err = abs(rr_val - exact)

    # Aitken
    aitken_val, p_est = aitken_extrapolation(d1, d2, d3)
    aitken_err = abs(aitken_val - exact)

    return {
        "t0": t0,
        "exact": exact,
        "steps_results": results,
        "d1": d1,
        "d2": d2,
        "d3": d3,
        "rr_val": rr_val,
        "rr_err": rr_err,
        "aitken_val": aitken_val,
        "aitken_err": aitken_err,
        "p_est": p_est,
    }


def generate_plots(t0: float, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Model plot M(t)
    t = np.linspace(0, 10, 500)
    m = moisture_function(t)
    
    plt.figure(figsize=(7, 4), dpi=150)
    plt.plot(t, m, 'b-', label=r"$M(t) = 50e^{-0.1t} + 5\sin(t)$", linewidth=2)
    plt.plot(t0, moisture_function(t0), 'ro', label=f"Точка t0 = {t0}")
    plt.title("Модель вологості ґрунту M(t)")
    plt.xlabel("Час t, доби")
    plt.ylabel("Вологість M(t), %")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "moisture_model.png")
    plt.close()

    # 2. Error vs Step (log-log)
    h_sweep = np.logspace(-6, 0, 100)
    exact = exact_derivative(t0)
    errors = [abs(central_difference(t0, h) - exact) for h in h_sweep]

    plt.figure(figsize=(7, 4), dpi=150)
    plt.loglog(h_sweep, errors, 'm.-', label="Похибка central difference")
    plt.title("Залежність абсолютної похибки від кроку h (log-log)")
    plt.xlabel("Крок h")
    plt.ylabel("Абсолютна похибка |D(h) - M'(t0)|")
    plt.grid(True, which="both", linestyle="--", alpha=0.6)
    plt.axvline(1e-5, color='gray', linestyle=':', label="Зона машинної похибки h < 1e-5")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "error_vs_step.png")
    plt.close()

    print(f"Графіки збережено в {out_dir}")


if __name__ == "__main__":
    out_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab4/plots")
    res = run_analysis(1.0)
    generate_plots(1.0, out_dir)

    print("\n--- Таблиця розрахунків ---")
    print(f"{'h':<10} | {'D(h)':<14} | {'Похибка':<14}")
    print("-" * 42)
    for r in res["steps_results"]:
        print(f"{r.step:<10.5f} | {r.value:<14.8f} | {r.error:<14.2e}")

    print("\n--- Уточнення результатів ---")
    print(f"D(h=0.01)    : {res['d1']:.8f}")
    print(f"D(h=0.005)   : {res['d2']:.8f}")
    print(f"D(h=0.0025)  : {res['d3']:.8f}")
    print(f"Рунге-Ромберг : {res['rr_val']:.8f} (Похибка: {res['rr_err']:.2e})")
    print(f"Ейткен        : {res['aitken_val']:.8f} (Похибка: {res['aitken_err']:.2e}, оцінка порядку p={res['p_est']:.4f})")
