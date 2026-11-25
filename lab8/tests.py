import unittest
from src.nonlinear_solvers import (
    newton_method,
    secant_method,
    chebyshev_method,
    horner_eval,
    newton_horner,
    lin_method_quadratic_factor,
)

class TestNonlinearSolvers(unittest.TestCase):
    def test_transcendental_roots(self):
        r_n, _, _ = newton_method(0.5)
        r_s, _, _ = secant_method(0.4, 0.5)
        r_c, _, _ = chebyshev_method(0.5)
        self.assertAlmostEqual(r_n, 0.58853274, places=6)
        self.assertAlmostEqual(r_s, 0.58853274, places=6)
        self.assertAlmostEqual(r_c, 0.58853274, places=6)

    def test_horner_evaluation(self):
        poly = [1.0, -3.0, 4.0, -12.0]
        val, q = horner_eval(poly, 3.0)
        self.assertAlmostEqual(val, 0.0, places=9)

    def test_lin_quadratic_factorization(self):
        poly = [1.0, -3.0, 4.0, -12.0]
        p, q, _ = lin_method_quadratic_factor(poly, p0=0.1, q0=3.9)
        self.assertAlmostEqual(p, 0.0, places=4)
        self.assertAlmostEqual(q, 4.0, places=4)

if __name__ == '__main__':
    unittest.main()
