import unittest
import numpy as np
from src.hooke_jeeves import (
    rosenbrock,
    target_phi,
    system_equations,
    hooke_jeeves,
)

class TestHookeJeeves(unittest.TestCase):
    def test_rosenbrock_optimization(self):
        x0 = np.array([-1.0, 1.0])
        delta = np.array([0.5, 0.5])
        xmin, _, _ = hooke_jeeves(rosenbrock, x0, delta, eps=1e-5)
        np.testing.assert_allclose(xmin, [1.0, 1.0], atol=5e-3)

    def test_nonlinear_system_solution(self):
        x0 = np.array([1.5, -1.0])
        delta = np.array([0.5, 0.5])
        sol, traj, _ = hooke_jeeves(target_phi, x0, delta, eps=1e-7)
        f1, f2 = system_equations(sol)
        self.assertLess(abs(f1), 1e-4)
        self.assertLess(abs(f2), 1e-4)
        self.assertGreater(len(traj), 1)

if __name__ == '__main__':
    unittest.main()
