import unittest
from src.differentiation import (
    moisture_function,
    exact_derivative,
    central_difference,
    runge_romberg,
    aitken_extrapolation,
)

class TestDifferentiation(unittest.TestCase):
    def test_exact_derivative_at_1(self):
        val = exact_derivative(1.0)
        self.assertAlmostEqual(val, -1.8226755608, places=7)

    def test_central_difference_order(self):
        exact = exact_derivative(1.0)
        err1 = abs(central_difference(1.0, 0.01) - exact)
        err2 = abs(central_difference(1.0, 0.005) - exact)
        ratio = err1 / err2
        self.assertAlmostEqual(ratio, 4.0, delta=0.05)

    def test_runge_romberg(self):
        exact = exact_derivative(1.0)
        d1 = central_difference(1.0, 0.01)
        d2 = central_difference(1.0, 0.005)
        rr = runge_romberg(d1, d2, p=2)
        self.assertAlmostEqual(rr, exact, places=9)

    def test_aitken(self):
        exact = exact_derivative(1.0)
        d1 = central_difference(1.0, 0.01)
        d2 = central_difference(1.0, 0.005)
        d3 = central_difference(1.0, 0.0025)
        aitken_val, p = aitken_extrapolation(d1, d2, d3)
        self.assertAlmostEqual(aitken_val, exact, places=10)
        self.assertAlmostEqual(p, 2.0, delta=0.01)

if __name__ == '__main__':
    unittest.main()
