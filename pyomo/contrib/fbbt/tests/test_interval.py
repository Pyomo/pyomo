# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import math
import pyomo.common.unittest as unittest
from pyomo.common.dependencies import numpy as np, numpy_available
from pyomo.common.errors import InfeasibleConstraintException
import pyomo.contrib.fbbt.interval as interval

try:
    isfinite = math.isfinite
except AttributeError:
    # isfinite() was added to math in Python 3.2
    def isfinite(x):
        return not (math.isnan(x) or math.isinf(x))


class IntervalTestBase:
    """
    These tests are set up weird, but it is for a good reason.
    The interval arithmetic code is duplicated in pyomo.contrib.appsi for
    improved performance. We want to keep this version because
    it does not require building an extension. However, when we
    fix a bug in one module, we want to ensure we fix that bug
    in the other module. Therefore, we use this base class
    for testing both modules. The only difference in the
    derived classes is in the self.add, self.sub,
    self.mul, etc. attributes.
    """

    def setUp(self):
        if numpy_available:
            np.random.seed(0)

    def test_add(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        xl = -2.5
        xu = 2.8
        yl = -3.2
        yu = 2.7
        zl, zu = self.add(xl, xu, yl, yu)
        x = np.linspace(xl, xu, 100)
        y = np.linspace(yl, yu, 100)
        for _x in x:
            _z = _x + y
            self.assertTrue(np.all(zl <= _z))
            self.assertTrue(np.all(zu >= _z))

    def test_sub(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        xl = -2.5
        xu = 2.8
        yl = -3.2
        yu = 2.7
        zl, zu = self.sub(xl, xu, yl, yu)
        x = np.linspace(xl, xu, 100)
        y = np.linspace(yl, yu, 100)
        for _x in x:
            _z = _x - y
            self.assertTrue(np.all(zl <= _z))
            self.assertTrue(np.all(zu >= _z))

    def test_mul(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        xl = -2.5
        xu = 2.8
        yl = -3.2
        yu = 2.7
        zl, zu = self.mul(xl, xu, yl, yu)
        x = np.linspace(xl, xu, 100)
        y = np.linspace(yl, yu, 100)
        for _x in x:
            _z = _x * y
            self.assertTrue(np.all(zl <= _z))
            self.assertTrue(np.all(zu >= _z))

    def test_inv(self):
        lb, ub = self.inv(0.1, 0.2, 1e-8)
        self.assertAlmostEqual(lb, 5)
        self.assertAlmostEqual(ub, 10)

        lb, ub = self.inv(0, 0.1, 1e-8)
        self.assertEqual(lb, 10)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.inv(0, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.inv(-0.1, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, -10)

        lb, ub = self.inv(-0.2, -0.1, 1e-8)
        self.assertAlmostEqual(lb, -10)
        self.assertAlmostEqual(ub, -5)

        lb, ub = self.inv(0, -1e-16, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.inv(1e-16, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.inv(-1, 1, 1e-8)
        self.assertAlmostEqual(lb, -interval.inf)
        self.assertAlmostEqual(ub, interval.inf)

    def test_div(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [(np.random.uniform(-5, -2), np.random.uniform(2, 5))]
        y_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (0, np.random.uniform(2, 5)),
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), 0),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
        ]
        for xl, xu in x_bounds:
            for yl, yu in y_bounds:
                zl, zu = self.div(xl, xu, yl, yu, 1e-8)
                x = np.linspace(xl, xu, 100)
                y = np.linspace(yl, yu, 100)
                for _x in x:
                    _z = _x / y
                    self.assertTrue(np.all(zl <= _z))
                    self.assertTrue(np.all(zu >= _z))

    def test_div_edge_cases(self):
        lb, ub = self.div(0, -1e-16, 0, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.div(0, 1e-16, 0, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.div(-1e-16, 0, 0, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

        lb, ub = self.div(1e-16, 0, 0, 0, 1e-8)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)

    def test_pow(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (0, np.random.uniform(2, 5)),
            (0, 0),
        ]
        y_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (0, np.random.uniform(2, 5)),
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), 0),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
        ]
        for xl, xu in x_bounds:
            for yl, yu in y_bounds:
                zl, zu = self.power(xl, xu, yl, yu, 1e-8)
                if xl == 0 and xu == 0 and yu < 0:
                    self.assertEqual(zl, -interval.inf)
                    self.assertEqual(zu, interval.inf)
                x = np.linspace(xl, xu, 100)
                y = np.linspace(yl, yu, 100)
                for _x in x:
                    _z = _x**y
                    self.assertTrue(np.all(zl - 1e-14 <= _z))
                    self.assertTrue(np.all(zu + 1e-14 >= _z))

        x_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
            (np.random.uniform(-5, -2), 0),
        ]
        y_bounds = list(range(-4, 4))
        for xl, xu in x_bounds:
            for yl in y_bounds:
                yu = yl
                zl, zu = self.power(xl, xu, yl, yu, 1e-8)
                x = np.linspace(xl, xu, 100, endpoint=False)
                y = yl
                _z = x**y
                self.assertTrue(np.all(zl <= _z))
                self.assertTrue(np.all(zu >= _z))

    def test_pow2(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        xl = np.linspace(-2, 2, 9)
        xu = np.linspace(-2, 2, 9)
        yl = np.linspace(-2, 2, 9)
        yu = np.linspace(-2, 2, 9)
        for _xl in xl:
            for _xu in xu:
                if _xl > _xu:
                    continue
                for _yl in yl:
                    for _yu in yu:
                        if _yl > _yu:
                            continue
                        if _xl == 0 and _xu == 0 and _yu < 0:
                            lb, ub = self.power(_xl, _xu, _yl, _yu, 1e-8)
                            self.assertEqual(lb, -interval.inf)
                            self.assertEqual(ub, interval.inf)
                        elif (
                            _yl == _yu
                            and _yl != round(_yl)
                            and (_xu < 0 or (_xu < 0 and _yu < 0))
                        ):
                            with self.assertRaises(
                                (
                                    InfeasibleConstraintException,
                                    interval.IntervalException,
                                )
                            ):
                                lb, ub = self.power(_xl, _xu, _yl, _yu, 1e-8)
                        else:
                            lb, ub = self.power(_xl, _xu, _yl, _yu, 1e-8)
                            if isfinite(lb) and isfinite(ub):
                                nan_fill = 0.5 * (lb + ub)
                            elif isfinite(lb):
                                nan_fill = lb + 1
                            elif isfinite(ub):
                                nan_fill = ub - 1
                            else:
                                nan_fill = 0
                            x = np.linspace(_xl, _xu, 30)
                            y = np.linspace(_yl, _yu, 30)
                            z = x ** np.split(y, len(y))
                            z[np.isnan(z)] = nan_fill
                            all_values = z
                            estimated_lb = all_values.min()
                            estimated_ub = all_values.max()
                            self.assertTrue(lb - 1e-8 <= estimated_lb)
                            self.assertTrue(ub + 1e-8 >= estimated_ub)

    def test_exp(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        xl = -2.5
        xu = 2.8
        zl, zu = self.exp(xl, xu)
        x = np.linspace(xl, xu, 100)
        _z = np.exp(x)
        self.assertTrue(np.all(zl <= _z))
        self.assertTrue(np.all(zu >= _z))

    def test_log(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (0, np.random.uniform(2, 5)),
            (0, 0),
        ]
        for xl, xu in x_bounds:
            zl, zu = self.log(xl, xu)
            x = np.linspace(xl, xu, 100)
            _z = np.log(x)
            self.assertTrue(np.all(zl <= _z))
            self.assertTrue(np.all(zu >= _z))

    def test_cos(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        lbs = np.linspace(-2 * math.pi, 2 * math.pi, 10)
        ubs = np.linspace(-2 * math.pi, 2 * math.pi, 10)
        for xl in lbs:
            for xu in ubs:
                if xu >= xl:
                    zl, zu = self.cos(xl, xu)
                    x = np.linspace(xl, xu, 100)
                    _z = np.cos(x)
                    self.assertTrue(np.all(zl <= _z + 1e-14))
                    self.assertTrue(np.all(zu >= _z - 1e-14))

    def test_sin(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        lbs = np.linspace(-2 * math.pi, 2 * math.pi, 10)
        ubs = np.linspace(-2 * math.pi, 2 * math.pi, 10)
        for xl in lbs:
            for xu in ubs:
                if xu >= xl:
                    zl, zu = self.sin(xl, xu)
                    x = np.linspace(xl, xu, 100)
                    _z = np.sin(x)
                    self.assertTrue(np.all(zl <= _z + 1e-14))
                    self.assertTrue(np.all(zu >= _z - 1e-14))

    def test_tan(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        lbs = np.linspace(-2 * math.pi, 2 * math.pi, 10)
        ubs = np.linspace(-2 * math.pi, 2 * math.pi, 10)
        for xl in lbs:
            for xu in ubs:
                if xu >= xl:
                    zl, zu = self.tan(xl, xu)
                    x = np.linspace(xl, xu, 100)
                    _z = np.tan(x)
                    self.assertTrue(np.all(zl <= _z + 1e-14))
                    self.assertTrue(np.all(zu >= _z - 1e-14))

    def test_asin(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        yl, yu = self.asin(-0.5, 0.5, -interval.inf, interval.inf, 1e-8)
        self.assertEqual(yl, -interval.inf)
        self.assertEqual(yu, interval.inf)
        yl, yu = self.asin(-0.5, 0.5, -math.pi, math.pi, 1e-8)
        self.assertAlmostEqual(yl, -math.pi, 12)
        self.assertAlmostEqual(yu, math.pi, 12)
        yl, yu = self.asin(-0.5, 0.5, -math.pi / 2, math.pi / 2, 1e-8)
        self.assertAlmostEqual(yl, math.asin(-0.5))
        self.assertAlmostEqual(yu, math.asin(0.5))
        yl, yu = self.asin(-0.5, 0.5, -math.pi / 2 - 0.1, math.pi / 2 + 0.1, 1e-8)
        self.assertAlmostEqual(yl, math.asin(-0.5))
        self.assertAlmostEqual(yu, math.asin(0.5))
        yl, yu = self.asin(-0.5, 0.5, -math.pi / 2 + 0.1, math.pi / 2 - 0.1, 1e-8)
        self.assertAlmostEqual(yl, math.asin(-0.5))
        self.assertAlmostEqual(yu, math.asin(0.5))
        yl, yu = self.asin(-0.5, 0.5, -1.5 * math.pi, 1.5 * math.pi, 1e-8)
        self.assertAlmostEqual(yl, -3.6651914291880920, 12)
        self.assertAlmostEqual(yu, 3.6651914291880920, 12)
        yl, yu = self.asin(-0.5, 0.5, -1.5 * math.pi - 0.1, 1.5 * math.pi + 0.1, 1e-8)
        self.assertAlmostEqual(yl, -3.6651914291880920, 12)
        self.assertAlmostEqual(yu, 3.6651914291880920, 12)
        yl, yu = self.asin(-0.5, 0.5, -1.5 * math.pi + 0.1, 1.5 * math.pi - 0.1, 1e-8)
        self.assertAlmostEqual(yl, -3.6651914291880920, 12)
        self.assertAlmostEqual(yu, 3.6651914291880920, 12)

    def test_acos(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        yl, yu = self.acos(-0.5, 0.5, -interval.inf, interval.inf, 1e-8)
        self.assertEqual(yl, -interval.inf)
        self.assertEqual(yu, interval.inf)
        yl, yu = self.acos(-0.5, 0.5, -0.5 * math.pi, 0.5 * math.pi, 1e-8)
        self.assertAlmostEqual(yl, -0.5 * math.pi, 12)
        self.assertAlmostEqual(yu, 0.5 * math.pi, 12)
        yl, yu = self.acos(-0.5, 0.5, 0, math.pi, 1e-8)
        self.assertAlmostEqual(yl, math.acos(0.5))
        self.assertAlmostEqual(yu, math.acos(-0.5))
        yl, yu = self.acos(-0.5, 0.5, 0 - 0.1, math.pi + 0.1, 1e-8)
        self.assertAlmostEqual(yl, math.acos(0.5))
        self.assertAlmostEqual(yu, math.acos(-0.5))
        yl, yu = self.acos(-0.5, 0.5, 0 + 0.1, math.pi - 0.1, 1e-8)
        self.assertAlmostEqual(yl, math.acos(0.5))
        self.assertAlmostEqual(yu, math.acos(-0.5))
        yl, yu = self.acos(-0.5, 0.5, -math.pi, 0, 1e-8)
        self.assertAlmostEqual(yl, -math.acos(-0.5), 12)
        self.assertAlmostEqual(yu, -math.acos(0.5), 12)
        yl, yu = self.acos(-0.5, 0.5, -math.pi - 0.1, 0 + 0.1, 1e-8)
        self.assertAlmostEqual(yl, -math.acos(-0.5), 12)
        self.assertAlmostEqual(yu, -math.acos(0.5), 12)
        yl, yu = self.acos(-0.5, 0.5, -math.pi + 0.1, 0 - 0.1, 1e-8)
        self.assertAlmostEqual(yl, -math.acos(-0.5), 12)
        self.assertAlmostEqual(yu, -math.acos(0.5), 12)

    def test_atan(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        yl, yu = self.atan(-0.5, 0.5, -interval.inf, interval.inf)
        self.assertEqual(yl, -interval.inf)
        self.assertEqual(yu, interval.inf)
        yl, yu = self.atan(-0.5, 0.5, -0.1, 0.1)
        self.assertAlmostEqual(yl, -0.1, 12)
        self.assertAlmostEqual(yu, 0.1, 12)
        yl, yu = self.atan(-0.5, 0.5, -0.5 * math.pi + 0.1, math.pi / 2 - 0.1)
        self.assertAlmostEqual(yl, math.atan(-0.5), 12)
        self.assertAlmostEqual(yu, math.atan(0.5), 12)
        yl, yu = self.atan(-0.5, 0.5, -1.5 * math.pi + 0.1, 1.5 * math.pi - 0.1)
        self.assertAlmostEqual(yl, math.atan(-0.5) - math.pi, 12)
        self.assertAlmostEqual(yu, math.atan(0.5) + math.pi, 12)

    def test_encountered_bugs(self):
        lb, ub = self._inverse_power1(
            88893.4225, 88893.4225, 2, 2, 298.15, 298.15, 1e-8
        )
        self.assertAlmostEqual(lb, 298.15)
        self.assertAlmostEqual(ub, 298.15)

        lb, ub = self._inverse_power1(2.56e-6, 2.56e-6, 2, 2, -0.0016, -0.0016, 1e-12)
        self.assertAlmostEqual(lb, -0.0016)
        self.assertAlmostEqual(ub, -0.0016)

        lb, ub = self._inverse_power1(
            -1, -1e-12, 2, 2, -interval.inf, interval.inf, 1e-8
        )
        self.assertAlmostEqual(lb, 0)
        self.assertAlmostEqual(ub, 0)

        lb, ub = self.mul(0, 0, -interval.inf, interval.inf)
        self.assertEqual(lb, -interval.inf)
        self.assertEqual(ub, interval.inf)


class TestInterval(IntervalTestBase, unittest.TestCase):
    def setUp(self):
        super(TestInterval, self).setUp()
        self.add = interval.add
        self.sub = interval.sub
        self.mul = interval.mul
        self.inv = interval.inv
        self.div = interval.div
        self.power = interval.power
        self.exp = interval.exp
        self.log = interval.log
        self.log10 = interval.log10
        self.sin = interval.sin
        self.cos = interval.cos
        self.tan = interval.tan
        self.asin = interval.asin
        self.acos = interval.acos
        self.atan = interval.atan
        self._inverse_power1 = interval._inverse_power1
        self._inverse_power2 = interval._inverse_power2

    # The tests below cover functions that are not implemented in the
    # appsi cmodel, so they are not part of IntervalTestBase

    def _check_bounds(self, f, xl, xu, zl, zu):
        x = np.linspace(xl, xu, 100)
        if xl <= 0 <= xu:
            x = np.append(x, 0)
        _z = f(x)
        self.assertTrue(np.all(zl <= _z + 1e-14 * np.maximum(1, abs(_z))))
        self.assertTrue(np.all(zu >= _z - 1e-14 * np.maximum(1, abs(_z))))
        # the bounds should be attained (up to roundoff error)
        self.assertAlmostEqual(zl, min(_z), 12)
        self.assertAlmostEqual(zu, max(_z), 12)

    def test_sinh(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (1.5, 1.5),
        ]
        for xl, xu in x_bounds:
            zl, zu = interval.sinh(xl, xu)
            self._check_bounds(np.sinh, xl, xu, zl, zu)
        inf = interval.inf
        self.assertEqual(interval.sinh(-inf, inf), (-inf, inf))
        self.assertEqual(interval.sinh(-inf, 0), (-inf, 0))
        self.assertEqual(interval.sinh(0, inf), (0, inf))
        # math.sinh raises an OverflowError for these values
        self.assertEqual(interval.sinh(-1000, 1000), (-inf, inf))
        self.assertEqual(interval.sinh(1000, 2000), (inf, inf))
        self.assertEqual(interval.sinh(-2000, -1000), (-inf, -inf))

    def test_cosh(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), np.random.uniform(0, 2)),
            (np.random.uniform(-2, 0), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (-2, 0),
            (0, 2),
            (1.5, 1.5),
        ]
        for xl, xu in x_bounds:
            zl, zu = interval.cosh(xl, xu)
            self._check_bounds(np.cosh, xl, xu, zl, zu)
            if xl <= 0 <= xu:
                self.assertEqual(zl, 1)
        inf = interval.inf
        self.assertEqual(interval.cosh(-inf, inf), (1, inf))
        self.assertEqual(interval.cosh(-inf, -1), (math.cosh(1), inf))
        self.assertEqual(interval.cosh(2, inf), (math.cosh(2), inf))
        # math.cosh raises an OverflowError for these values
        self.assertEqual(interval.cosh(-1000, 1), (1, inf))
        self.assertEqual(interval.cosh(1000, 2000), (inf, inf))

    def test_tanh(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (1.5, 1.5),
        ]
        for xl, xu in x_bounds:
            zl, zu = interval.tanh(xl, xu)
            self._check_bounds(np.tanh, xl, xu, zl, zu)
        inf = interval.inf
        self.assertEqual(interval.tanh(-inf, inf), (-1, 1))
        self.assertEqual(interval.tanh(-inf, 0), (-1, 0))
        self.assertEqual(interval.tanh(0, inf), (0, 1))

    def test_asinh(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(-5, -2), np.random.uniform(2, 5)),
            (np.random.uniform(-5, -2), np.random.uniform(-2, 0)),
            (np.random.uniform(0, 2), np.random.uniform(2, 5)),
            (1.5, 1.5),
        ]
        for xl, xu in x_bounds:
            zl, zu = interval.asinh(xl, xu)
            self._check_bounds(np.arcsinh, xl, xu, zl, zu)
        inf = interval.inf
        self.assertEqual(interval.asinh(-inf, inf), (-inf, inf))
        self.assertEqual(interval.asinh(-inf, 0), (-inf, 0))
        self.assertEqual(interval.asinh(0, inf), (0, inf))

    def test_acosh(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(1, 2), np.random.uniform(2, 5)),
            (1, np.random.uniform(2, 5)),
            (1.5, 1.5),
        ]
        for xl, xu in x_bounds:
            zl, zu = interval.acosh(xl, xu)
            self._check_bounds(np.arccosh, xl, xu, zl, zu)
        inf = interval.inf
        self.assertEqual(interval.acosh(1, inf), (0, inf))
        self.assertEqual(interval.acosh(-inf, inf), (0, inf))
        # the part of the bounds outside the domain [1, inf) is ignored
        self.assertEqual(interval.acosh(-2, 3), (0, math.acosh(3)))
        self.assertEqual(interval.acosh(0.5, 3), (0, math.acosh(3)))
        self.assertEqual(interval.acosh(-2, 0.5), (0, 0))

    def test_atanh(self):
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        x_bounds = [
            (np.random.uniform(-0.9, -0.5), np.random.uniform(0.5, 0.9)),
            (np.random.uniform(-0.9, -0.5), np.random.uniform(-0.5, 0)),
            (np.random.uniform(0, 0.5), np.random.uniform(0.5, 0.9)),
            (0.5, 0.5),
        ]
        for xl, xu in x_bounds:
            zl, zu = interval.atanh(xl, xu)
            self._check_bounds(np.arctanh, xl, xu, zl, zu)
        inf = interval.inf
        self.assertEqual(interval.atanh(-1, 1), (-inf, inf))
        self.assertEqual(interval.atanh(-inf, inf), (-inf, inf))
        # the part of the bounds outside the domain (-1, 1) is ignored
        self.assertEqual(interval.atanh(-2, 0.5), (-inf, math.atanh(0.5)))
        self.assertEqual(interval.atanh(-0.5, 2), (math.atanh(-0.5), inf))
        self.assertEqual(interval.atanh(-3, -2), (-inf, -inf))
        self.assertEqual(interval.atanh(2, 3), (inf, inf))

    def test_inverse_cosh(self):
        inf = interval.inf
        zl, zu = math.cosh(1), math.cosh(2)
        lb, ub = interval._inverse_cosh(zl, zu, -inf, inf, 1e-8)
        self.assertAlmostEqual(lb, -2)
        self.assertAlmostEqual(ub, 2)
        # the original bounds on x exclude one of the two branches
        lb, ub = interval._inverse_cosh(zl, zu, 0, inf, 1e-8)
        self.assertAlmostEqual(lb, 1)
        self.assertAlmostEqual(ub, 2)
        lb, ub = interval._inverse_cosh(zl, zu, -0.5, 5, 1e-8)
        self.assertAlmostEqual(lb, 1)
        self.assertAlmostEqual(ub, 2)
        lb, ub = interval._inverse_cosh(zl, zu, -inf, 0, 1e-8)
        self.assertAlmostEqual(lb, -2)
        self.assertAlmostEqual(ub, -1)
        lb, ub = interval._inverse_cosh(zl, zu, -5, 0.5, 1e-8)
        self.assertAlmostEqual(lb, -2)
        self.assertAlmostEqual(ub, -1)
        # neither branch is excluded
        lb, ub = interval._inverse_cosh(zl, zu, -1.5, 1.5, 1e-8)
        self.assertAlmostEqual(lb, -2)
        self.assertAlmostEqual(ub, 2)
        # cosh(x) <= 1 only at x = 0, but the bounds on cosh(x) are
        # relaxed by feasibility_tol
        lb, ub = interval._inverse_cosh(0, 1, -inf, inf, 1e-8)
        self.assertAlmostEqual(lb, -math.acosh(1 + 1e-8), 12)
        self.assertAlmostEqual(ub, math.acosh(1 + 1e-8), 12)
        self.assertLess(ub, 2e-4)
        self.assertEqual(interval._inverse_cosh(1, inf, -inf, inf, 1e-8), (-inf, inf))
        self.assertEqual(interval._inverse_cosh(1, inf, 0.5, inf, 1e-8), (0, inf))
        with self.assertRaises(InfeasibleConstraintException):
            interval._inverse_cosh(0, 0.5, -inf, inf, 1e-8)

    def test_floor(self):
        inf = interval.inf
        tol = 1e-8
        self.assertEqual(interval.floor(-2.5, 2.8, tol), (-3, 2))
        self.assertEqual(interval.floor(-2, 3, tol), (-2, 3))
        self.assertEqual(interval.floor(0.2, 0.8, tol), (0, 0))
        self.assertEqual(interval.floor(-inf, 2.5, tol), (-inf, 2))
        self.assertEqual(interval.floor(-2.5, inf, tol), (-3, inf))
        self.assertEqual(interval.floor(-inf, inf, tol), (-inf, inf))
        # roundoff error just below an integer upper bound is ignored
        self.assertEqual(interval.floor(0.5, 2.9999999999999996, tol), (0, 3))
        # but not for the lower bound, where it only loosens the bounds
        self.assertEqual(interval.floor(2.9999999999999996, 5, tol), (2, 5))

    def test_ceil(self):
        inf = interval.inf
        tol = 1e-8
        self.assertEqual(interval.ceil(-2.5, 2.8, tol), (-2, 3))
        self.assertEqual(interval.ceil(-2, 3, tol), (-2, 3))
        self.assertEqual(interval.ceil(0.2, 0.8, tol), (1, 1))
        self.assertEqual(interval.ceil(-inf, 2.5, tol), (-inf, 3))
        self.assertEqual(interval.ceil(-2.5, inf, tol), (-2, inf))
        self.assertEqual(interval.ceil(-inf, inf, tol), (-inf, inf))
        # roundoff error just above an integer lower bound is ignored
        self.assertEqual(interval.ceil(3.0000000000000004, 5.5, tol), (3, 6))
        # but not for the upper bound, where it only loosens the bounds
        self.assertEqual(interval.ceil(0.5, 3.0000000000000004, tol), (1, 4))

    def test_inverse_floor(self):
        inf = interval.inf
        self.assertEqual(interval._inverse_floor(1, 3, 1e-8), (1, 4))
        self.assertEqual(interval._inverse_floor(0.5, 2.5, 1e-8), (1, 3))
        self.assertEqual(interval._inverse_floor(-2.5, -0.5, 1e-8), (-2, 0))
        # roundoff error in the bounds on floor(x) is ignored
        self.assertEqual(interval._inverse_floor(1 + 1e-12, 3 - 1e-12, 1e-8), (1, 4))
        self.assertEqual(interval._inverse_floor(-inf, 2.5, 1e-8), (-inf, 3))
        self.assertEqual(interval._inverse_floor(0.5, inf, 1e-8), (1, inf))
        self.assertEqual(interval._inverse_floor(-inf, inf, 1e-8), (-inf, inf))
        with self.assertRaises(InfeasibleConstraintException):
            interval._inverse_floor(0.2, 0.8, 1e-8)

    def test_inverse_ceil(self):
        inf = interval.inf
        self.assertEqual(interval._inverse_ceil(1, 3, 1e-8), (0, 3))
        self.assertEqual(interval._inverse_ceil(0.5, 2.5, 1e-8), (0, 2))
        self.assertEqual(interval._inverse_ceil(-2.5, -0.5, 1e-8), (-3, -1))
        # roundoff error in the bounds on ceil(x) is ignored
        self.assertEqual(interval._inverse_ceil(1 + 1e-12, 3 - 1e-12, 1e-8), (0, 3))
        self.assertEqual(interval._inverse_ceil(-inf, 2.5, 1e-8), (-inf, 2))
        self.assertEqual(interval._inverse_ceil(0.5, inf, 1e-8), (0, inf))
        self.assertEqual(interval._inverse_ceil(-inf, inf, 1e-8), (-inf, inf))
        with self.assertRaises(InfeasibleConstraintException):
            interval._inverse_ceil(0.2, 0.8, 1e-8)

    def test_inverse_unary_sampled(self):
        # The bounds returned by the inverse functions must contain
        # every x in the original bounds that maps into [zl, zu]
        if not numpy_available:
            raise unittest.SkipTest('Numpy is not available.')
        cases = [
            (np.cosh, interval._inverse_cosh, True),
            (np.floor, interval._inverse_floor, False),
            (np.ceil, interval._inverse_ceil, False),
        ]
        for f, inv_f, uses_orig_bounds in cases:
            for _ in range(100):
                orig_xl, orig_xu = sorted(np.random.uniform(-5, 5, 2))
                zl, zu = sorted(np.random.uniform(-2, 30, 2))
                x = np.linspace(orig_xl, orig_xu, 200)
                x = x[(zl <= f(x)) & (f(x) <= zu)]
                try:
                    if uses_orig_bounds:
                        xl, xu = inv_f(zl, zu, orig_xl, orig_xu, 1e-8)
                    else:
                        xl, xu = inv_f(zl, zu, 1e-8)
                except InfeasibleConstraintException:
                    self.assertEqual(len(x), 0)
                    continue
                self.assertTrue(np.all(xl <= x + 1e-12))
                self.assertTrue(np.all(xu >= x - 1e-12))
