import numpy as np
import matplotlib.pyplot as plt
from typing import Callable
from pathlib import Path


# -------------------------------------------------------------
# Test function: Rosenbrock function f(x, y) = 100*(y - x^2)^2 + (1 - x)^2
# Minimum at (1, 1), f(1, 1) = 0
# -------------------------------------------------------------
def rosenbrock(x: np.ndarray) -> float:
    return float(100.0 * (x[1] - x[0]**2)**2 + (1.0 - x[0])**2)


# -------------------------------------------------------------
# System of nonlinear equations:
# f1(x, y) = x^2 + y^2 - 4 = 0   (circle radius 2)
# f2(x, y) = exp(x) + y - 1 = 0  (y = 1 - exp(x))
# Target function: Phi(x, y) = f1(x, y)^2 + f2(x, y)^2
# -------------------------------------------------------------
def system_equations(x: np.ndarray) -> tuple[float, float]:
    f1 = x[0]**2 + x[1]**2 - 4.0
    f2 = np.exp(x[0]) + x[1] - 1.0
    return f1, f2


def target_phi(x: np.ndarray) -> float:
    f1, f2 = system_equations(x)
    return float(f1**2 + f2**2)


def exploratory_search(x_base: np.ndarray, delta: np.ndarray, func: Callable[[np.ndarray], float]) -> np.ndarray:
    x = x_base.copy()
    current_val = func(x)

    for i in range(len(x)):
        # Try positive step
        x[i] += delta[i]
        val_plus = func(x)
        if val_plus < current_val:
            current_val = val_plus
        else:
            # Try negative step
            x[i] -= 2.0 * delta[i]
            val_minus = func(x)
            if val_minus < current_val:
                current_val = val_minus
            else:
                x[i] += delta[i] # revert

    return x


def hooke_jeeves(
    func: Callable[[np.ndarray], float],
    x0: np.ndarray,
    delta0: np.ndarray,
    alpha: float = 2.0,
    beta: float = 0.5,
    eps: float = 1e-8,
    max_iter: int = 1000,
) -> tuple[np.ndarray, list[np.ndarray], int]:
    x_base = x0.copy()
    delta = delta0.copy()
    trajectory = [x_base.copy()]

    k = 0
    while np.max(delta) > eps and k < max_iter:
        k += 1
        # 1. Exploratory search around base point
        x1 = exploratory_search(x_base, delta, func)

        if func(x1) < func(x_base):
            # 2. Pattern move (accelerated step)
            while True:
                trajectory.append(x1.copy())
                # Extrapolate
                x_p = x1 + alpha * (x1 - x_base)
                x_base = x1.copy()

                # Exploratory search around pattern point
                x1 = exploratory_search(x_p, delta, func)
                if func(x1) >= func(x_base):
                    break
        else:
            # Reduce step size
            delta *= beta

    trajectory.append(x_base.copy())
    return x_base, trajectory, k


def run_lab9_experiment() -> dict:
    plots_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab9/plots")
    data_dir = Path("/home/xyc/Dev/numerical-methods-2026/lab9/data")
    plots_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test on Rosenbrock
    x0_rosen = np.array([-1.2, 1.0])
    delta_rosen = np.array([0.5, 0.5])
    min_rosen, traj_rosen, it_rosen = hooke_jeeves(rosenbrock, x0_rosen, delta_rosen, eps=1e-6)

    # 2. Solve nonlinear system
    x0_sys = np.array([1.5, -1.0])
    delta_sys = np.array([0.5, 0.5])
    sol_sys, traj_sys, it_sys = hooke_jeeves(target_phi, x0_sys, delta_sys, eps=1e-8)

    # Save trajectory to data file
    traj_arr = np.array(traj_sys)
    np.savetxt(data_dir / "descent_trajectory.txt", traj_arr, fmt="%.8f")

    # 3. Plot system curves and trajectory
    theta = np.linspace(0, 2 * np.pi, 200)
    x_circ = 2.0 * np.cos(theta)
    y_circ = 2.0 * np.sin(theta)

    x_exp = np.linspace(-0.5, 1.8, 200)
    y_exp = 1.0 - np.exp(x_exp)

    plt.figure(figsize=(7, 5), dpi=150)
    plt.plot(x_circ, y_circ, "b-", label=r"Коло $x^2 + y^2 = 4$")
    plt.plot(x_exp, y_exp, "r-", label=r"Експонента $y = 1 - e^x$")
    plt.plot(traj_arr[:, 0], traj_arr[:, 1], "go--", markersize=4, label="Траєкторія спуску Хука-Дживса")
    plt.plot(sol_sys[0], sol_sys[1], "k*", markersize=12, label=f"Розв'язок ({sol_sys[0]:.4f}, {sol_sys[1]:.4f})")
    plt.title("Розв'язання системи нелінійних рівнянь методом Хука-Дживса")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(-2.5, 2.5)
    plt.ylim(-2.5, 2.5)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "hooke_jeeves_trajectory.png")
    plt.close()

    return {
        "min_rosen": min_rosen,
        "val_rosen": rosenbrock(min_rosen),
        "it_rosen": it_rosen,
        "sol_sys": sol_sys,
        "f_sys": system_equations(sol_sys),
        "phi_sys": target_phi(sol_sys),
        "it_sys": it_sys,
        "steps_count": len(traj_sys),
    }


if __name__ == "__main__":
    res = run_lab9_experiment()
    print("--- Тест на функції Розенброка ---")
    print(f"Знайдений мінімум: ({res['min_rosen'][0]:.6f}, {res['min_rosen'][1]:.6f}), f = {res['val_rosen']:.2e} ({res['it_rosen']} іт.)")

    print("\n--- Розв'язання нелінійної системи ---")
    print(f"Точка мінімуму (x, y): ({res['sol_sys'][0]:.8f}, {res['sol_sys'][1]:.8f})")
    print(f"Значення нев'язок (f1, f2): ({res['f_sys'][0]:.2e}, {res['f_sys'][1]:.2e})")
    print(f"Значення цільової функції Phi: {res['phi_sys']:.2e}")
    print(f"Кількість кроків траєкторії: {res['steps_count']}")
