import unittest
import numpy as np
from src.ode_solvers import (
    ode_f,
    exact_solution,
    rk4,
    adams_pc2,
    adaptive_rk4,
)

class TestODESolvers(unittest.TestCase):
    def test_rk4_convergence(self):
        _, y1 = rk4(ode_f, 0.0, 0.5, 1.0, 0.1)
        _, y2 = rk4(ode_f, 0.0, 0.5, 1.0, 0.05)
        exact = exact_solution(1.0)
        err1 = abs(y1[-1] - exact)
        err2 = abs(y2[-1] - exact)
        # Order 4 convergence ~ 16x improvement
        ratio = err1 / err2
        self.assertAlmostEqual(ratio, 16.0, delta=1.5)

    def test_adams_pc2_accuracy(self):
        _, y, _ = adams_pc2(ode_f, 0.0, 0.5, 1.0, 0.05)
        exact = exact_solution(1.0)
        self.assertLess(abs(y[-1] - exact), 5e-3)

    def test_adaptive_rk4_tolerance(self):
        tol = 1e-5
        x, y, _ = adaptive_rk4(ode_f, 0.0, 0.5, 2.0, tol=tol)
        exact = exact_solution(x[-1])
        self.assertLess(abs(y[-1] - exact), tol * 10)

if __name__ == '__main__':
    unittest.main()
