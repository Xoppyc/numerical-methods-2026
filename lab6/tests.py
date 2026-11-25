import unittest
import numpy as np
from src.lu_solver import (
    generate_system,
    lu_decomposition,
    solve_lu,
    iterative_refinement,
    vector_norm,
)

class TestLUSolver(unittest.TestCase):
    def test_lu_decomposition_reconstruction(self):
        A, b, _ = generate_system(5, seed=123)
        L, U = lu_decomposition(A)
        # Check A = L @ U
        np.testing.assert_allclose(L @ U, A, atol=1e-12)

    def test_solve_lu_accuracy(self):
        A, b, x_exact = generate_system(8, seed=456)
        L, U = lu_decomposition(A)
        x = solve_lu(L, U, b)
        self.assertLess(vector_norm(x - x_exact), 1e-12)

    def test_iterative_refinement(self):
        A, b, x_exact = generate_system(6, seed=789)
        L, U = lu_decomposition(A)
        x_init = solve_lu(L, U, b) + 1e-4 # add perturbation
        x_refined, history = iterative_refinement(A, b, L, U, x_init, tol=1e-12)
        self.assertLess(vector_norm(x_refined - x_exact), 1e-12)
        self.assertLess(history[-1], 1e-12)

if __name__ == '__main__':
    unittest.main()
