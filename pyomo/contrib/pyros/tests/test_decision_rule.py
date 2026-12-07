# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""
Tests for interface to decision rules.
"""

from pyomo.common import unittest
from pyomo.contrib.pyros.util import PolynomialDecisionRule, _ScalarDRPolynomial
from pyomo.core.base import ComponentUID, ConcreteModel, Param, Var
from pyomo.core.expr import SumExpression


class TestScalarDRPolynomial(unittest.TestCase):
    def test_scalar_dr_polynomial(self):
        dr_poly = _ScalarDRPolynomial(
            num_uncertain_params=3,
            terms={
                (): 1.0,
                (0,): 0.0,
                (1,): 1e-4,
                (2,): 2.0,
                (0, 0): 1e-3,
                (0, 1): 1e-2,
                (0, 2): 100,
                (1, 1): 20,
                (1, 2): 2000,
                (2, 2): 3.5,
            },
        )

        m = ConcreteModel()
        m.p = Param(range(3), initialize=0, mutable=True)
        self.assertExpressionsEqual(
            dr_poly.to_pyomo_expression(list(m.p.values())),
            SumExpression(
                [
                    1.0,
                    0.0 * m.p[0],
                    1e-4 * m.p[1],
                    2.0 * m.p[2],
                    1e-3 * (m.p[0] * m.p[0]),
                    1e-2 * (m.p[0] * m.p[1]),
                    100 * (m.p[0] * m.p[2]),
                    20 * (m.p[1] * m.p[1]),
                    2000 * (m.p[1] * m.p[2]),
                    3.5 * (m.p[2] * m.p[2]),
                ]
            ),
        )

        exc_str = "Argument `uncertain_params`.*length 3 to match.*length 2"
        with self.assertRaisesRegex(ValueError, exc_str):
            dr_poly.to_pyomo_expression([m.p[0], m.p[1]])


class TestPolynomialDecisionRule(unittest.TestCase):
    def test_scalar_dr_polynomial(self):
        dr_poly_1 = _ScalarDRPolynomial(
            num_uncertain_params=3,
            terms={
                (): 1.0,
                (0,): 0.0,
                (1,): 1e-4,
                (2,): 2.0,
                (0, 0): 1e-3,
                (0, 1): 1e-2,
                (0, 2): 100,
                (1, 1): 20,
                (1, 2): 2000,
                (2, 2): 3.5,
            },
        )
        dr_poly_2 = _ScalarDRPolynomial(
            num_uncertain_params=3,
            terms={
                (): 1.5,
                (0,): 0.5,
                (1,): 1.3,
                (2,): 1000,
                (0, 0): 1,
                (0, 1): 2,
                (0, 2): 3.5,
                (1, 1): 4,
                (1, 2): 5,
                (2, 2): 6,
            },
        )

        m = ConcreteModel()
        m.z1 = Var()
        m.z2 = Var()
        m.p = Param(range(3), initialize=1, mutable=True)

        exc_str = "Length.*`scalar_rules`.*2.*does not match length 1"
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                # mismatch in number of recourse variables
                recourse_var_order=[ComponentUID(m.z1)],
                uncertain_param_order=[ComponentUID(p) for p in m.p.values()],
                scalar_rules=[dr_poly_1, dr_poly_2],
            )
        exc_str = "Number of.*parameters.*3.*match length 1"
        with self.assertRaisesRegex(ValueError, exc_str):
            PolynomialDecisionRule(
                recourse_var_order=[ComponentUID(m.z1), ComponentUID(m.z2)],
                # mismatch in number of uncertain parameters
                uncertain_param_order=[ComponentUID(m.p[0])],
                scalar_rules=[dr_poly_1, dr_poly_2],
            )

        decision_rule = PolynomialDecisionRule(
            recourse_var_order=[ComponentUID(m.z1), ComponentUID(m.z2)],
            uncertain_param_order=[ComponentUID(p) for p in m.p.values()],
            scalar_rules=[dr_poly_1, dr_poly_2],
        )
        self.assertEqual(
            decision_rule._recourse_var_order, (ComponentUID(m.z1), ComponentUID(m.z2))
        )
        self.assertEqual(
            decision_rule._uncertain_param_order,
            tuple(ComponentUID(p) for p in m.p.values()),
        )

        dr_exprs = decision_rule.to_pyomo_expressions(m)
        self.assertEqual(len(dr_exprs), 2)
        self.assertExpressionsEqual(
            dr_exprs[m.z1],
            SumExpression(
                [
                    1.0,
                    0.0 * m.p[0],
                    1e-4 * m.p[1],
                    2.0 * m.p[2],
                    1e-3 * (m.p[0] * m.p[0]),
                    1e-2 * (m.p[0] * m.p[1]),
                    100 * (m.p[0] * m.p[2]),
                    20 * (m.p[1] * m.p[1]),
                    2000 * (m.p[1] * m.p[2]),
                    3.5 * (m.p[2] * m.p[2]),
                ]
            ),
        )
        self.assertExpressionsEqual(
            dr_exprs[m.z2],
            SumExpression(
                [
                    1.5,
                    0.5 * m.p[0],
                    1.3 * m.p[1],
                    1000 * m.p[2],
                    1 * (m.p[0] * m.p[0]),
                    2 * (m.p[0] * m.p[1]),
                    3.5 * (m.p[0] * m.p[2]),
                    4 * (m.p[1] * m.p[1]),
                    5 * (m.p[1] * m.p[2]),
                    6 * (m.p[2] * m.p[2]),
                ]
            ),
        )


if __name__ == "__main__":
    unittest.main()
