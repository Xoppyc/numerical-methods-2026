import unittest
from src.integration import (
    server_load_function,
    exact_integral,
    simpson_rule,
    runge_romberg,
    aitken_extrapolation,
    adaptive_simpson,
)

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.a, self.b = 0.0, 24.0
        self.exact = exact_integral(self.a, self.b)

    def test_simpson_convergence_rate(self):
        err1 = abs(simpson_rule(self.a, self.b, 20) - self.exact)
        err2 = abs(simpson_rule(self.a, self.b, 40) - self.exact)
        ratio = err1 / err2
        self.assertAlmostEqual(ratio, 16.0, delta=0.5)

    def test_runge_romberg_improvement(self):
        i1 = simpson_rule(self.a, self.b, 10)
        i2 = simpson_rule(self.a, self.b, 20)
        rr = runge_romberg(i1, i2, p=4)
        err_rr = abs(rr - self.exact)
        err_raw = abs(i2 - self.exact)
        self.assertLess(err_rr, err_raw / 100.0)

    def test_aitken_order_estimation(self):
        i1 = simpson_rule(self.a, self.b, 10)
        i2 = simpson_rule(self.a, self.b, 20)
        i3 = simpson_rule(self.a, self.b, 40)
        aitken_val, p = aitken_extrapolation(i1, i2, i3)
        self.assertAlmostEqual(p, 4.0, delta=0.1)
        self.assertAlmostEqual(aitken_val, self.exact, places=6)

    def test_adaptive_simpson_accuracy(self):
        tol = 1e-10
        val, count = adaptive_simpson(self.a, self.b, tol=tol)
        self.assertLessEqual(abs(val - self.exact), tol * 10)

if __name__ == '__main__':
    unittest.main()
