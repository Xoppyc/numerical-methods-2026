import unittest
import numpy as np
from src.iterative_solvers import (
    generate_diagonally_dominant_system,
    simple_iteration,
    jacobi_method,
    seidel_method,
    vector_norm,
)

class TestIterativeSolvers(unittest.TestCase):
    def setUp(self):
        self.A, self.b, self.x_exact = generate_diagonally_dominant_system(6, seed=101)
        self.x0 = np.zeros(6, dtype=float)

    def test_jacobi_convergence(self):
        x, hist = jacobi_method(self.A, self.b, self.x0, tol=1e-8)
        self.assertLess(vector_norm(x - self.x_exact), 1e-8)

    def test_seidel_faster_than_jacobi(self):
        _, hist_j = jacobi_method(self.A, self.b, self.x0, tol=1e-10)
        _, hist_s = seidel_method(self.A, self.b, self.x0, tol=1e-10)
        self.assertLessEqual(len(hist_s), len(hist_j))

    def test_simple_iteration(self):
        x, hist = simple_iteration(self.A, self.b, self.x0, tol=1e-8)
        self.assertLess(vector_norm(x - self.x_exact), 1e-8)

if __name__ == '__main__':
    unittest.main()
