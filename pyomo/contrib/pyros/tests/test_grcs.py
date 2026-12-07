# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""
Tests for the PyROS solver.
"""

import logging
import math
import os
import textwrap
import time

import pyomo.common.unittest as unittest
from pyomo.common.collections import Bunch, ComponentMap
from pyomo.common.errors import InvalidValueError
from pyomo.common.gc_manager import PauseGC
from pyomo.common.log import LoggingIntercept
from pyomo.common.tee import capture_output
from pyomo.core.base.set_types import NonNegativeIntegers
from pyomo.core.base.units_container import pint_available
from pyomo.repn.plugins import nl_writer as pyomo_nl_writer
import pyomo.repn.ampl as pyomo_ampl_repn
from pyomo.common.dependencies import (
    attempt_import,
    numpy as np,
    numpy_available,
    scipy_available,
)
from pyomo.common.errors import ApplicationError, InfeasibleConstraintException
from pyomo.common.tempfiles import TempfileManager
from pyomo.core.expr import replace_expressions
from pyomo.environ import assert_optimal_termination, maximize as pyo_max
from pyomo.opt import (
    SolverResults,
    SolverStatus,
    SolutionStatus,
    TerminationCondition,
    Solution,
)
from pyomo.environ import (
    Reals,
    Set,
    Block,
    ComponentUID,
    ConcreteModel,
    Constraint,
    Expression,
    Objective,
    Param,
    SolverFactory,
    Suffix,
    Var,
    exp,
    log,
    sqrt,
    value,
    maximize,
    minimize,
    units,
)

from pyomo.contrib.pyros.solve_data import ROSolveResults
from pyomo.contrib.pyros.uncertainty_sets import (
    _setup_standard_uncertainty_set_constraint_block,
    AxisAlignedEllipsoidalSet,
    BoxSet,
    CardinalitySet,
    CartesianProductSet,
    DiscreteScenarioSet,
    FactorModelSet,
    Geometry,
    IntersectionSet,
    PolyhedralSet,
    UncertaintyQuantification,
    UncertaintySet,
)
from pyomo.contrib.pyros.util import (
    IterationLogRecord,
    ObjectiveType,
    pyrosTerminationCondition,
    log_original_model_statistics,
    ModelData,
    PolynomialDecisionRule,
    _ScalarDRPolynomial,
    VariablePartitioning,
)

logger = logging.getLogger(__name__)

parameterized, param_available = attempt_import('parameterized')

if not (numpy_available and scipy_available and param_available):
    raise unittest.SkipTest('PyROS unit tests require parameterized, numpy, and scipy')

parameterized = parameterized.parameterized

# === Config args for testing
nlp_solver = 'ipopt'
global_solver = 'baron'
global_solver_args = dict()
nlp_solver_args = dict()

_baron = SolverFactory('baron')
baron_available = _baron.available(exception_flag=False)
if baron_available:
    baron_license_is_valid = _baron.license_is_valid()
    baron_version = _baron.version()
else:
    baron_license_is_valid = False
    baron_version = (0, 0, 0)

_scip = SolverFactory('scip')
scip_available = _scip.available(exception_flag=False)
if scip_available:
    scip_license_is_valid = _scip.license_is_valid()
    scip_version = _scip.version()
else:
    scip_license_is_valid = False
    scip_version = (0, 0, 0)

_ipopt = SolverFactory("ipopt")
ipopt_available = _ipopt.available(exception_flag=False)


# @SolverFactory.register("time_delay_solver")
class TimeDelaySolver:
    """
    Solver which puts program to sleep for a specified
    duration after having been invoked a specified number
    of times.
    """

    def __init__(self, calls_to_sleep, max_time, sub_solver):
        self.max_time = max_time
        self.calls_to_sleep = calls_to_sleep
        self.sub_solver = sub_solver

        self.num_calls = 0
        self.options = Bunch()

    def available(self, exception_flag=True):
        return True

    def license_is_valid(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        pass

    def solve(self, model, **kwargs):
        """
        'Solve' a model.

        Parameters
        ----------
        model : ConcreteModel
            Model of interest.

        Returns
        -------
        results : SolverResults
            Solver results.
        """

        # ensure only one active objective
        active_objs = [
            obj for obj in model.component_data_objects(Objective, active=True)
        ]
        assert len(active_objs) == 1

        if self.num_calls < self.calls_to_sleep:
            # invoke subsolver
            results = self.sub_solver.solve(model, **kwargs)
            self.num_calls += 1
        else:
            # trigger time delay
            time.sleep(self.max_time)
            results = SolverResults()

            # reset number of calls
            self.num_calls = 0

            # generate solution (current model variable values)
            sol = Solution()
            sol.variable = {
                var.name: {"Value": value(var)}
                for var in model.component_data_objects(Var, active=True)
            }
            sol._cuid = False
            sol.status = SolutionStatus.stoppedByLimit
            results.solution.insert(sol)

            # set up results.solver
            results.solver.time = self.max_time
            results.solver.termination_condition = TerminationCondition.maxTimeLimit
            results.solver.status = SolverStatus.warning

        return results


def build_leyffer():
    """
    Build original Leyffer two-variable test problem.
    """
    m = ConcreteModel()

    m.u = Param(initialize=1.125, mutable=True)

    m.x1 = Var(initialize=0, bounds=(0, None))
    m.x2 = Var(initialize=0, bounds=(0, None))

    m.con = Constraint(expr=m.x1 * sqrt(m.u) - m.u * m.x2 <= 2)
    m.obj = Objective(expr=(m.x1 - 4) ** 2 + (m.x2 - 1) ** 2)

    return m


def build_leyffer_two_cons():
    """
    Build extended Leyffer problem with single uncertain parameter.
    """
    m = ConcreteModel()

    m.u = Param(initialize=1.125, mutable=True)

    m.x1 = Var(initialize=0, bounds=(0, None))
    m.x2 = Var(initialize=0, bounds=(0, None))
    m.x3 = Var(initialize=0, bounds=(None, None))

    m.con1 = Constraint(expr=m.x1 * sqrt(m.u) - m.x2 * m.u <= 2)
    m.con2 = Constraint(expr=m.x1**2 - m.x2**2 * m.u == m.x3)

    m.obj = Objective(expr=(m.x1 - 4) ** 2 + (m.x2 - 1) ** 2)

    return m


def build_leyffer_two_cons_two_params():
    """
    Build extended Leyffer problem with two uncertain parameters.
    """
    m = ConcreteModel()

    m.u1 = Param(initialize=1.125, mutable=True)
    m.u2 = Param(initialize=1, mutable=True)

    m.x1 = Var(initialize=0, bounds=(0, None))
    m.x2 = Var(initialize=0, bounds=(0, None))
    m.x3 = Var(initialize=0, bounds=(None, None))

    m.con1 = Constraint(expr=m.x1 * sqrt(m.u1) - m.x2 * m.u1 <= 2)
    m.con2 = Constraint(expr=m.x1**2 - m.x2**2 * m.u1 == m.x3)

    m.obj = Objective(expr=(m.x1 - 4) ** 2 + (m.x2 - m.u2) ** 2)

    return m


def assert_decision_rules_almost_equal(
    test: unittest.TestCase, dr1: PolynomialDecisionRule, dr2: PolynomialDecisionRule
):
    """
    Assert two polynomial decision rule objects are nearly equal to each other.

    Parameters
    ----------
    test : unittest.TestCase
        Test for which to make the assertion.
    dr1 : PolynomialDecisionRule
        First decision rule.
    cm2 : ComponentMap
        Second decision rule.
    """
    standard_msg = "Decision rules not almost equal"
    if dr1._recourse_var_order != dr2._recourse_var_order:
        test.fail(
            f"{standard_msg}: Recourse variable orders do not match. "
            f"{dr1._recourse_var_order=}; "
            f"{dr2._recourse_var_order=}; "
        )
    if dr1._uncertain_param_order != dr2._uncertain_param_order:
        test.fail(
            f"{standard_msg}: Uncertain parameter orders do not match. "
            f"{dr1._uncertain_param_order=}; "
            f"{dr2._uncertain_param_order=}; "
        )
    for idx, (poly1, poly2) in enumerate(zip(dr1._scalar_rules, dr2._scalar_rules)):
        if poly1._terms.keys() != poly2._terms.keys():
            test.fail(
                f"{standard_msg}: At index {idx}, polynomial term coefficient "
                "dict index tuples do not match. "
                f"Tuples for first decision rule: {poly1._terms.keys()}\n"
                f"Tuples for second decision rule: {poly2._terms.keys()}\n"
            )
        if not np.allclose(list(poly1._terms.values()), list(poly2._terms.values())):
            test.fail(
                f"{standard_msg}: At index {idx}, polynomial term coefficients "
                "do not match. "
                f"Coefficients for first decision rule: {poly1._terms}\n"
                f"Coefficients for second decision rule: {poly2._terms}\n"
            )


def assert_component_to_float_map_almost_equal(test, cm1, cm2, rtol=0.0, atol=1e-7):
    """
    Assert two component maps whose values are numeric types
    match each other, i.e., that the keys match and that the
    numeric values are close up to specified tolerances.

    Parameters
    ----------
    test : unittest.TestCase
        Test for which to make the assertion.
    cm1 : ComponentMap
        First component map.
    cm2 : ComponentMap
        Second component map.
    rtol : float, optional
        Relative tolerance for comparison of mapped values.
    atol : float, optional
        Absolute tolerance for comparison of mapped values.
    """
    standard_msg = "Component maps not almost equal"
    if cm1.keys() != cm2.keys():
        test.fail(
            f"{standard_msg} : Keys of component maps don't match.\n"
            f"First map: {cm1}\n"
            f"Second map: {cm2}"
        )
    if not np.allclose(
        [cm1[key] for key in cm1], [cm2[key] for key in cm1], rtol=rtol, atol=atol
    ):
        test.fail(
            f"{standard_msg} : Values of component maps "
            f"don't match within {atol=}, {rtol=}.\n"
            f"First map: {cm1}\n"
            f"Second map: {cm2}"
        )


class TestAssertDecisionRulesAlmostEqual(unittest.TestCase):
    def test_decision_rules_equal(self):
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
        m.z = Var(range(2))
        m.p = Param(range(3), initialize=1, mutable=True)
        dr = PolynomialDecisionRule(
            recourse_var_order=[ComponentUID(z) for z in m.z.values()],
            uncertain_param_order=[ComponentUID(p) for p in m.p.values()],
            scalar_rules=[dr_poly_1, dr_poly_2],
        )
        assert_decision_rules_almost_equal(self, dr, dr)

        exc_str = "Recourse variable orders do not match"
        with self.assertRaisesRegex(self.failureException, exc_str):
            assert_decision_rules_almost_equal(
                self,
                dr,
                PolynomialDecisionRule(
                    recourse_var_order=reversed(
                        [ComponentUID(z) for z in m.z.values()]
                    ),
                    uncertain_param_order=[ComponentUID(p) for p in m.p.values()],
                    scalar_rules=[dr_poly_1, dr_poly_2],
                ),
            )
        exc_str = "Uncertain parameter orders do not match"
        with self.assertRaisesRegex(self.failureException, exc_str):
            assert_decision_rules_almost_equal(
                self,
                dr,
                PolynomialDecisionRule(
                    recourse_var_order=[ComponentUID(z) for z in m.z.values()],
                    uncertain_param_order=reversed(
                        [ComponentUID(p) for p in m.p.values()]
                    ),
                    scalar_rules=[dr_poly_1, dr_poly_2],
                ),
            )

        exc_str = "At index 1,.*do not match"
        with self.assertRaisesRegex(self.failureException, exc_str):
            assert_decision_rules_almost_equal(
                self,
                dr,
                PolynomialDecisionRule(
                    recourse_var_order=[ComponentUID(z) for z in m.z.values()],
                    uncertain_param_order=[ComponentUID(p) for p in m.p.values()],
                    scalar_rules=[dr_poly_1, _ScalarDRPolynomial(len(m.p), {(): 0})],
                ),
            )

        exc_str = "At index 1,.*do not match"
        with self.assertRaisesRegex(self.failureException, exc_str):
            assert_decision_rules_almost_equal(
                self,
                dr,
                PolynomialDecisionRule(
                    recourse_var_order=[ComponentUID(z) for z in m.z.values()],
                    uncertain_param_order=[ComponentUID(p) for p in m.p.values()],
                    scalar_rules=[
                        dr_poly_1,
                        _ScalarDRPolynomial(
                            len(m.p),
                            terms={
                                (): 1.5,
                                (0,): 0.5,
                                (1,): 1.3,
                                (2,): 1000,
                                # (0, 0) term altered slightly
                                (0, 0): 1.001,
                                (0, 1): 2,
                                (0, 2): 3.5,
                                (1, 1): 4,
                                (1, 2): 5,
                                (2, 2): 6,
                            },
                        ),
                    ],
                ),
            )


class TestAssertComponentToFloatMapAlmostEqual(unittest.TestCase):
    def test_assert_component_to_float_map_almost_equal(self):
        m = ConcreteModel()
        m.v = Var(range(3))
        cm1 = ComponentMap([(m.v[0], 1), (m.v[1], 1.5), (m.v[2], 2)])
        assert_component_to_float_map_almost_equal(self, cm1, cm1)
        cm2 = ComponentMap(
            [(m.v[0], 1 + 1e-9), (m.v[1], 1.5 + 1e-9), (m.v[2], 2 + 1e-9)]
        )
        assert_component_to_float_map_almost_equal(self, cm1, cm2)
        cm3 = ComponentMap(
            [(m.v[0], 1 + 1e-3), (m.v[1], 1.5 + 1e-3), (m.v[2], 2 + 1e-3)]
        )
        assert_component_to_float_map_almost_equal(self, cm1, cm3, atol=1e-3)
        assert_component_to_float_map_almost_equal(self, cm1, cm3, atol=0.0, rtol=1e-3)
        with self.assertRaisesRegex(self.failureException, ""):
            assert_component_to_float_map_almost_equal(self, cm1, cm3)

        # remove last entry of cm1 to get key mismatch
        cm4 = ComponentMap(list(cm1.items())[:-1])
        with self.assertRaisesRegex(self.failureException, ""):
            assert_component_to_float_map_almost_equal(self, cm1, cm4)


class TestPyROSSolveCardinalitySet(unittest.TestCase):
    """
    Test PyROS successfully solves model with cardinality-constrained
    uncertainty set.
    """

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_cardinality_set_solve(self):
        m = ConcreteModel()
        m.q = Param(range(4), initialize=1, mutable=True)
        m.x = Var(initialize=0, bounds=(0, None))
        m.obj = Objective(expr=m.x)
        m.ineq_con = Constraint(expr=m.x >= m.q[0] + m.q[1] - m.q[2] - m.q[3])

        cset = CardinalitySet(
            origin=[1] * 4, gamma=2, positive_deviation=[1, 0, 2, 0.5]
        )
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=cset,
            local_solver="ipopt",
            global_solver="ipopt",
            objective_focus="worst_case",
            solve_master_globally=True,
        )
        self.assertEqual(res.iterations, 2)
        # worst-case objective is just maximum sum of uncertain
        # parameters (per cardinality constraints)
        self.assertAlmostEqual(res.final_objective_value, 1)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap((q, 1) for q in m.q.values())
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(q) for q in m.q.values()),
                scalar_rules=(),
            ),
        )

        cset.negative_deviation = [0, 4.5, 0.5, 3]
        res2 = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=cset,
            local_solver="ipopt",
            global_solver="ipopt",
            objective_focus="worst_case",
            solve_master_globally=True,
        )
        self.assertEqual(res2.iterations, 2)
        # worst-case objective changes due to
        # change of maximum negative deviations
        self.assertAlmostEqual(res2.final_objective_value, 4)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        assert_component_to_float_map_almost_equal(
            self, res2.worst_case_param_vals, ComponentMap((q, 1) for q in m.q.values())
        )
        assert_decision_rules_almost_equal(
            self,
            res2.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(q) for q in m.q.values()),
                scalar_rules=(),
            ),
        )


class TestPyROSSolveFactorModelSet(unittest.TestCase):
    """
    Test PyROS successfully solves model with factor model uncertainty.
    """

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_two_stg_mod_with_factor_model_set(self):
        """
        Test two-stage model with `FactorModelSet`
        as the uncertainty set.
        """
        m = build_leyffer_two_cons_two_params()

        # Define the uncertainty set
        # we take the parameter `u2` to be 'fixed'
        fset = FactorModelSet(
            origin=[1.125, 1], beta=1, number_of_factors=1, psi_mat=[[0.5], [0.5]]
        )

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('baron')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=fset,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        # check successful termination
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.u1), ComponentUID(m.u2)),
                scalar_rules=(),
            ),
        )


class TestPyROSSolveAxisAlignedEllipsoidalSet(unittest.TestCase):
    """
    Unit tests for the AxisAlignedEllipsoidalSet.
    """

    @unittest.skipUnless(
        scip_available and scip_license_is_valid, "SCIP is not available and licensed"
    )
    def test_two_stg_mod_with_axis_aligned_set(self):
        """
        Test two-stage model with `AxisAlignedEllipsoidalSet`
        as the uncertainty set.
        """
        # define model
        m = build_leyffer_two_cons_two_params()

        # Define the uncertainty set
        # we take the parameter `u2` to be 'fixed'
        ellipsoid = AxisAlignedEllipsoidalSet(center=[1.125, 1], half_lengths=[1, 0])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("scip")
        global_subsolver = SolverFactory("scip")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=ellipsoid,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        # check successful termination
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        self.assertGreater(
            results.iterations,
            0,
            msg="Robust infeasible model terminated in 0 iterations (nominal case).",
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=[],
                uncertain_param_order=[ComponentUID(m.u1), ComponentUID(m.u2)],
                scalar_rules=[],
            ),
        )


class TestPyROSSolveDiscreteSet(unittest.TestCase):
    """
    Test PyROS solves models with discrete uncertainty sets.
    """

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_two_stg_model_discrete_set_single_scenario(self):
        """
        Test two-stage model under discrete uncertainty with
        a single scenario.
        """
        m = build_leyffer_two_cons_two_params()

        # uncertainty set
        discrete_set = DiscreteScenarioSet(scenarios=[(1.125, 1)])

        # Instantiate PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('baron')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=discrete_set,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        # check successful termination
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Did not identify robust optimal solution to problem instance.",
        )

        # only one iteration required
        self.assertEqual(
            results.iterations,
            1,
            msg=(
                "PyROS was unable to solve a singleton discrete set instance "
                " successfully within a single iteration."
            ),
        )
        self.assertEqual(
            results.decision_rule._recourse_var_order, (ComponentUID(m.x2),)
        )
        self.assertEqual(
            results.decision_rule._uncertain_param_order,
            (ComponentUID(m.u1), ComponentUID(m.u2)),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_two_stg_model_discrete_set(self):
        """
        Test PyROS successfully solves two-stage model with
        multiple scenarios.
        """
        m = build_leyffer()

        discrete_set = DiscreteScenarioSet(scenarios=[[0.25], [1.125], [2]])

        global_solver = SolverFactory("baron")
        pyros_solver = SolverFactory("pyros")

        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=discrete_set,
            local_solver=global_solver,
            global_solver=global_solver,
            decision_rule_order=0,
            solve_master_globally=True,
            objective_focus=ObjectiveType.worst_case,
        )

        self.assertEqual(
            res.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg=(
                "Failed to solve discrete set multiple scenarios instance to "
                "robust optimality"
            ),
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        self.assertEqual(res.decision_rule._recourse_var_order, (ComponentUID(m.x2),))
        self.assertEqual(res.decision_rule._uncertain_param_order, (ComponentUID(m.u),))


@unittest.skipUnless(ipopt_available, "IPOPT is not available.")
class TestPyROSSolveCartesianProductSet(unittest.TestCase):
    """
    Test PyROS successfully solves model with cartesian product uncertainty.
    """

    def build_model(self):
        m = ConcreteModel()
        m.q = Param(range(4), initialize=0, mutable=True)
        m.x = Var(initialize=0, bounds=(0, 100))
        m.obj = Objective(expr=m.x, sense=minimize)
        m.con = Constraint(expr=m.x >= sum(m.q.values()))
        return m

    def test_solve_with_cartesian_product_set(self):
        """
        Test solve with cartesian product uncertainty.
        """
        m = self.build_model()
        cpset = CartesianProductSet(
            BoxSet([[0, 1]]),
            FactorModelSet(
                origin=[0, 0], number_of_factors=1, beta=1, psi_mat=[[1], [3]]
            ),
            CardinalitySet(origin=[0], gamma=1, positive_deviation=[0.5]),
        )
        results = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=cpset,
            local_solver=SolverFactory("ipopt"),
            global_solver=SolverFactory("ipopt"),
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        # check successful termination
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        # need only 2 iterations:
        # - first gives nominally optimal x, which is robust infeasible
        # - second gives robust optimal x
        self.assertEqual(results.iterations, 2)
        # final objective is just sum of the parameter values
        # that cause maximal violation of the inequality constraint
        self.assertAlmostEqual(results.final_objective_value, 5.5, places=6)
        self.assertAlmostEqual(m.x.value, 5.5, places=6)
        assert_component_to_float_map_almost_equal(
            self,
            results.worst_case_param_vals,
            ComponentMap([(q, 0) for q in m.q.values()]),
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(q) for q in m.q.values()),
                scalar_rules=(),
            ),
        )

    def test_solve_invalid_cartesian_product_set(self):
        """
        Test PyROS solver cartesian product set validation failure.
        """
        m = self.build_model()
        cpset = CartesianProductSet(
            BoxSet([[0, 1]]), DiscreteScenarioSet([(0, 1, 3), (0, 0, 0)])
        )
        # exception raised during set validation due to involvement
        # of discrete uncertainty in the cartesian product
        disc_exc_str = r"CartesianProductSet.*entry.*with a discrete geometry"
        with self.assertRaisesRegex(ValueError, disc_exc_str):
            SolverFactory("pyros").solve(
                model=m,
                first_stage_variables=[m.x],
                second_stage_variables=[],
                uncertain_params=m.q,
                uncertainty_set=cpset,
                local_solver=SolverFactory("ipopt"),
                global_solver=SolverFactory("ipopt"),
                options={
                    "objective_focus": ObjectiveType.worst_case,
                    "solve_master_globally": True,
                },
            )


class TestPyROSRobustInfeasible(unittest.TestCase):
    @unittest.skipUnless(baron_available, "BARON is not available and licensed")
    def test_pyros_robust_infeasible(self):
        """
        Test PyROS behavior when robust infeasibility detected
        from a master problem.
        """
        m = ConcreteModel()
        m.q = Param(initialize=0.5, mutable=True)
        m.x = Var(bounds=(m.q, 1))
        # makes model infeasible since 2 is outside bounds
        m.con1 = Constraint(expr=m.x == 2)
        m.obj = Objective(expr=m.x)
        baron = SolverFactory("baron")
        pyros = SolverFactory("pyros")
        results = pyros.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
        )
        self.assertEqual(results.iterations, 1)
        # since x was not initialized
        self.assertEqual(results.final_objective_value, None)
        self.assertIsNone(results.decision_rule)
        self.assertIsNone(results.worst_case_param_vals)


global_solver = "baron"


# === regression test for the solver
@unittest.skipUnless(baron_available, "Global NLP solver is not available.")
class RegressionTest(unittest.TestCase):
    """
    Collection of regression tests.
    """

    def build_regression_test_model(self):
        """
        Create model used for regression tests.
        """
        m = ConcreteModel()
        m.name = "s381"

        m.set_params = Set(initialize=list(range(4)))
        m.p = Param(m.set_params, initialize=2, mutable=True)

        m.x1 = Var(within=Reals, bounds=(0, None), initialize=0.1)
        m.x2 = Var(within=Reals, bounds=(0, None), initialize=0.1)
        m.x3 = Var(within=Reals, bounds=(0, None), initialize=0.1)

        m.con1 = Constraint(expr=m.p[1] * m.x1 + m.x2 + m.x3 <= 2)

        m.obj = Objective(expr=(m.x1 - 1) * 2, sense=minimize)

        m.decision_vars = [m.x1, m.x2, m.x3]

        m.uncertain_params = [m.p]

        return m

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_regression_constant_drs(self):
        m = self.build_regression_test_model()

        box_set = BoxSet(bounds=[(1.8, 2.2)])
        solver = SolverFactory("baron")
        pyros = SolverFactory("pyros")
        results = pyros.solve(
            model=m,
            first_stage_variables=m.decision_vars,
            second_stage_variables=[],
            uncertain_params=[m.p[1]],
            uncertainty_set=box_set,
            local_solver=solver,
            global_solver=solver,
            options={"objective_focus": ObjectiveType.nominal},
        )
        self.assertTrue(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.p[1], 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.p[1]),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_regression_affine_drs(self):
        m = self.build_regression_test_model()

        box_set = BoxSet(bounds=[(1.8, 2.2)])
        solver = SolverFactory("baron")
        pyros = SolverFactory("pyros")
        results = pyros.solve(
            model=m,
            first_stage_variables=m.decision_vars,
            second_stage_variables=[],
            uncertain_params=[m.p[1]],
            uncertainty_set=box_set,
            local_solver=solver,
            global_solver=solver,
            options={
                "objective_focus": ObjectiveType.nominal,
                "decision_rule_order": 1,
            },
        )
        self.assertTrue(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.p[1], 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.p[1]),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_regression_quadratic_drs(self):
        m = self.build_regression_test_model()

        box_set = BoxSet(bounds=[(1.8, 2.2)])
        solver = SolverFactory("baron")
        pyros = SolverFactory("pyros")
        results = pyros.solve(
            model=m,
            first_stage_variables=m.decision_vars,
            second_stage_variables=[],
            uncertain_params=[m.p[1]],
            uncertainty_set=box_set,
            local_solver=solver,
            global_solver=solver,
            options={
                "objective_focus": ObjectiveType.nominal,
                "decision_rule_order": 2,
            },
        )
        self.assertTrue(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.p[1], 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.p[1]),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_solver_robust_feas_tol(self):
        m = ConcreteModel()
        m.q = Param(initialize=0, mutable=True)
        m.x = Var(bounds=(0, 20 - m.q * (20 + 1e-3)))
        m.obj = Objective(expr=m.x)
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver="ipopt",
            global_solver="ipopt",
            robust_feasibility_tolerance=1e-4,
        )

        # NOTE:
        # nominally optimal solution x = 0 is within bounds (0, 20).
        # however, upper bound is most stringent at q = 1,
        # becomes -1e-3.
        # relative PyROS tolerance of 1e-4 should allow it, since
        # nominally, constraint violation is -20,
        # so scaled violation is 1e-3 / 20 = 5e-5 < 1e-4
        # so PyROS should say robust feasible after 1 iteration
        self.assertEqual(res.iterations, 1)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        self.assertAlmostEqual(res.final_objective_value, 0)
        self.assertAlmostEqual(m.x.value, 0)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 0),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_identifying_violating_param_realization(self):
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('baron')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        self.assertGreater(
            results.iterations,
            0,
            msg="Robust infeasible model terminated in 0 iterations (nominal case).",
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.u),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(ipopt_available, "IPOPT not available.")
    def test_terminate_with_max_iter(self):
        m = ConcreteModel()
        m.q = Param(initialize=0, mutable=True)
        m.x = Var(initialize=None, bounds=[-2, 2])
        m.con = Constraint(expr=m.x >= m.q)
        m.obj = Objective(expr=m.x)

        ipopt = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")
        pyros_args = dict(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=[m.q],
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver=ipopt,
            global_solver=ipopt,
            decision_rule_order=2,
        )

        # should require more than one iteration to solve,
        # so max_iter status expected
        res1 = pyros_solver.solve(**pyros_args, max_iter=1)
        self.assertEqual(
            res1.pyros_termination_condition, pyrosTerminationCondition.max_iter
        )
        self.assertEqual(res1.iterations, 1)
        self.assertAlmostEqual(res1.final_objective_value, 0)
        self.assertEqual(m.x.value, None)
        self.assertIsNone(res1.decision_rule)
        self.assertIsNone(res1.worst_case_param_vals)

        # should require only 2 iterations to solve,
        # so robust feasible solution expected
        res2 = pyros_solver.solve(**pyros_args, max_iter=2)
        self.assertEqual(
            res2.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        self.assertEqual(res2.iterations, 2)
        self.assertAlmostEqual(res2.final_objective_value, 1)
        self.assertAlmostEqual(m.x.value, 1)
        assert_component_to_float_map_almost_equal(
            self, res2.worst_case_param_vals, ComponentMap(((m.q, 0),))
        )
        assert_decision_rules_almost_equal(
            self,
            res2.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_terminate_with_time_limit(self):
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('baron')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus=ObjectiveType.worst_case,
            solve_master_globally=True,
            time_limit=0.001,
        )

        # validate termination condition
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.time_out,
            msg="Returned termination condition is not return time_out.",
        )
        self.assertIsNone(results.decision_rule)
        self.assertIsNone(results.worst_case_param_vals)

        # verify subsolver options are unchanged
        subsolvers = [local_subsolver, global_subsolver]
        for slvr, desc in zip(subsolvers, ["Local", "Global"]):
            self.assertEqual(
                len(list(slvr.options.keys())),
                0,
                msg=f"{desc} subsolver options were changed by PyROS",
            )
            self.assertIs(
                getattr(slvr.options, "MaxTime", None),
                None,
                msg=(
                    f"{desc} subsolver (BARON) MaxTime setting was added "
                    "by PyROS, but not reverted"
                ),
            )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_pyros_backup_solvers(self):
        m = ConcreteModel()
        m.name = "s381"

        class BadSolver:
            def __init__(self, max_num_calls):
                self.max_num_calls = max_num_calls
                self.num_calls = 0

            def available(self, exception_flag=True):
                return True

            def solve(self, *args, **kwargs):
                if self.num_calls < self.max_num_calls:
                    self.num_calls += 1
                    return SolverFactory("baron").solve(*args, **kwargs)
                res = SolverResults()
                res.solver.termination_condition = TerminationCondition.maxIterations
                res.solver.status = SolverStatus.warning
                return res

        m.x1 = Var(within=Reals, bounds=(0, None), initialize=0.1)
        m.x2 = Var(within=Reals, bounds=(0, None), initialize=0.1)
        m.x3 = Var(within=Reals, bounds=(0, None), initialize=0.1)

        # === State Vars = [x13]
        # === Decision Vars ===
        m.decision_vars = [m.x1, m.x2, m.x3]

        # === Uncertain Params ===
        m.set_params = Set(initialize=list(range(4)))
        m.p = Param(m.set_params, initialize=2, mutable=True)
        m.uncertain_params = [m.p]

        m.obj = Objective(expr=(m.x1 - 1) * 2, sense=minimize)
        m.con1 = Constraint(expr=m.p[1] * m.x1 + m.x2 + m.x3 <= 2)

        box_set = BoxSet(bounds=[(1.8, 2.2)])
        pyros = SolverFactory("pyros")
        results = pyros.solve(
            model=m,
            first_stage_variables=m.decision_vars,
            second_stage_variables=[],
            uncertain_params=[m.p[1]],
            uncertainty_set=box_set,
            # note: allow 4 calls to work normally
            #       to permit successful solution of uncertainty
            #       bounding problems
            local_solver=BadSolver(4),
            global_solver=BadSolver(4),
            backup_local_solvers=[SolverFactory("baron")],
            backup_global_solvers=[SolverFactory("baron")],
            options={"objective_focus": ObjectiveType.nominal},
            solve_master_globally=True,
        )
        self.assertTrue(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.p[1], 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.p[1]),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        SolverFactory('baron').license_is_valid(),
        "Global NLP solver is not available and licensed.",
    )
    def test_separation_terminate_time_limit(self):
        """
        Test PyROS time limit status returned in event
        separation problem times out.
        """
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = TimeDelaySolver(
            calls_to_sleep=0, sub_solver=SolverFactory("baron"), max_time=1
        )
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus=ObjectiveType.worst_case,
            solve_master_globally=True,
            time_limit=1,
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.time_out,
            msg="Returned termination condition is not return time_out.",
        )
        self.assertIsNone(results.worst_case_param_vals)
        self.assertIsNone(results.decision_rule)

    @unittest.skipUnless(
        ipopt_available
        and SolverFactory('gams').license_is_valid()
        and SolverFactory('baron').license_is_valid()
        and SolverFactory("scip").license_is_valid(),
        "IPOPT not available or one of GAMS/BARON/SCIP not licensed",
    )
    def test_pyros_subsolver_time_limit_adjustment(self):
        """
        Check that PyROS does not ultimately alter state of
        subordinate solver options due to time limit adjustments.
        """
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # subordinate solvers to test.
        # for testing, we pass each as the 'local' solver,
        # and the BARON solver without custom options
        # as the 'global' solver
        baron_no_options = SolverFactory("baron")
        local_subsolvers = [
            SolverFactory("gams:conopt"),
            SolverFactory("gams:conopt"),
            SolverFactory("ipopt"),
            SolverFactory("ipopt", options={"max_cpu_time": 300}),
            SolverFactory("scip"),
            SolverFactory("scip", options={"limits/time": 300}),
            baron_no_options,
            SolverFactory("baron", options={"MaxTime": 300}),
        ]
        local_subsolvers[0].options["add_options"] = ["option reslim=100;"]

        # Call the PyROS solver
        for idx, opt in enumerate(local_subsolvers):
            original_solver_options = opt.options.copy()
            results = pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1, m.x2],
                second_stage_variables=[],
                uncertain_params=[m.u],
                uncertainty_set=interval,
                local_solver=opt,
                global_solver=baron_no_options,
                objective_focus=ObjectiveType.worst_case,
                solve_master_globally=True,
                time_limit=100,
            )
            self.assertEqual(
                results.pyros_termination_condition,
                pyrosTerminationCondition.robust_optimal,
                msg=(
                    "Returned termination condition with local "
                    f"subsolver {idx + 1} of 2 is not robust_optimal."
                ),
            )
            assert_component_to_float_map_almost_equal(
                self, results.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
            )
            assert_decision_rules_almost_equal(
                self,
                results.decision_rule,
                PolynomialDecisionRule(
                    recourse_var_order=(),
                    uncertain_param_order=(ComponentUID(m.u),),
                    scalar_rules=(),
                ),
            )
            self.assertEqual(
                opt.options,
                original_solver_options,
                msg=(
                    f"Options for subordinate solver {opt} were changed "
                    "by PyROS, and the changes wee not properly reverted."
                ),
            )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_terminate_with_application_error(self):
        """
        Check that PyROS correctly raises ApplicationError
        in event of abnormal IPOPT termination.
        """
        m = ConcreteModel()
        m.p = Param(mutable=True, initialize=1.5)
        m.x1 = Var(initialize=-1)
        m.obj = Objective(expr=log(m.x1) * m.p)
        m.con = Constraint(expr=m.x1 * m.p >= -2)

        solver = SolverFactory("ipopt")
        solver.options["halt_on_ampl_error"] = "yes"
        baron = SolverFactory("baron")

        box_set = BoxSet(bounds=[(1, 2)])
        pyros_solver = SolverFactory("pyros")
        with self.assertRaisesRegex(
            ApplicationError, r"Solver \(ipopt\) did not exit normally"
        ):
            pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[],
                uncertain_params=[m.p],
                uncertainty_set=box_set,
                local_solver=solver,
                global_solver=baron,
                objective_focus=ObjectiveType.nominal,
                time_limit=1000,
            )

        # check solver settings are unchanged
        self.assertEqual(
            len(list(solver.options.keys())),
            1,
            msg=(f"Local subsolver {solver} options were changed by PyROS"),
        )
        self.assertEqual(
            solver.options["halt_on_ampl_error"],
            "yes",
            msg=(
                f"Local subsolver {solver} option "
                "'halt_on_ampl_error' was changed by PyROS"
            ),
        )
        self.assertEqual(
            len(list(baron.options.keys())),
            0,
            msg=(f"Global subsolver {baron} options were changed by PyROS"),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_master_subsolver_error(self):
        """
        Test PyROS on a two-stage problem with a subsolver error
        termination in the initial master problem.
        """
        m = ConcreteModel()

        m.q = Param(initialize=1, mutable=True)

        m.x1 = Var(initialize=1, bounds=(0, 1))

        # source of subsolver error: can't converge to log(0)
        # in separation problem (make x2 second-stage var)
        m.x2 = Var(initialize=2, bounds=(0, m.q))

        m.obj = Objective(expr=log(m.x1) + m.x2)

        box_set = BoxSet(bounds=[(0, 1)])

        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("baron")
        pyros_solver = SolverFactory("pyros")

        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.q],
            uncertainty_set=box_set,
            local_solver=local_solver,
            global_solver=global_solver,
            decision_rule_order=1,
            tee=True,
        )
        self.assertEqual(
            res.pyros_termination_condition,
            pyrosTerminationCondition.subsolver_error,
            msg=(
                f"Returned termination condition for separation error"
                "test is not {pyrosTerminationCondition.subsolver_error}.",
            ),
        )
        self.assertIsNone(res.worst_case_param_vals)
        self.assertIsNone(res.decision_rule)

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_separation_subsolver_error(self):
        """
        Test PyROS on a two-stage problem with a subsolver error
        termination in separation.
        """
        m = ConcreteModel()

        m.q = Param(initialize=1, mutable=True)

        m.x1 = Var(initialize=1, bounds=(0, 1))

        # source of subsolver error: can't converge to log(0)
        # in separation problem (make x2 second-stage var)
        m.x2 = Var(initialize=2, bounds=(0, log(m.q)))

        m.obj = Objective(expr=m.x1 + m.x2)

        box_set = BoxSet(bounds=[(0, 1)])

        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("baron")
        pyros_solver = SolverFactory("pyros")

        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.q],
            uncertainty_set=box_set,
            local_solver=local_solver,
            global_solver=global_solver,
            decision_rule_order=1,
            tee=True,
        )
        self.assertEqual(
            res.pyros_termination_condition,
            pyrosTerminationCondition.subsolver_error,
            msg=(
                "Returned termination condition for separation error"
                f"test is not {pyrosTerminationCondition.subsolver_error}."
            ),
        )
        self.assertIsNone(res.worst_case_param_vals)
        self.assertIsNone(res.decision_rule)

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    @unittest.skipUnless(baron_license_is_valid, "BARON is not available and licensed.")
    def test_discrete_separation_subsolver_error(self):
        """
        Test PyROS for two-stage problem with discrete type set,
        subsolver error status.
        """

        class BadSeparationSolver:
            def __init__(self, solver):
                self.solver = solver

            def available(self, exception_flag=False):
                return self.solver.available(exception_flag=exception_flag)

            def solve(self, model, *args, **kwargs):
                is_separation = hasattr(model, "uncertainty")
                if is_separation:
                    res = SolverResults()
                    res.solver.termination_condition = TerminationCondition.unknown
                else:
                    res = self.solver.solve(model, *args, **kwargs)
                return res

        m = ConcreteModel()

        m.q = Param(initialize=1, mutable=True)
        m.x1 = Var(initialize=1, bounds=(0, 1))
        m.x2 = Var(initialize=2, bounds=(0, m.q))
        m.obj = Objective(expr=m.x1 + m.x2, sense=maximize)

        discrete_set = DiscreteScenarioSet(scenarios=[(1,), (0,)])

        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("baron")
        pyros_solver = SolverFactory("pyros")

        with LoggingIntercept(level=logging.WARNING) as LOG:
            res = pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.q],
                uncertainty_set=discrete_set,
                local_solver=BadSeparationSolver(local_solver),
                global_solver=BadSeparationSolver(global_solver),
                decision_rule_order=1,
                tee=True,
            )

        self.assertRegex(LOG.getvalue(), "Could not.*separation.*iteration 0.*")
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.subsolver_error
        )
        self.assertEqual(res.iterations, 1)
        self.assertIsNone(res.worst_case_param_vals)
        self.assertIsNone(res.decision_rule)

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_discrete_separation_invalid_value_error(self):
        """
        Test PyROS properly handles InvalidValueError.
        """
        m = ConcreteModel()

        m.q = Param(initialize=1, mutable=True)
        m.x1 = Var(initialize=1, bounds=(0, 1))

        # upper bound induces invalid value error: separation
        # max(x2 - log(m.q)) will force subsolver to q = 0
        m.x2 = Var(initialize=2, bounds=(None, log(m.q)))

        m.obj = Objective(expr=m.x1 + m.x2, sense=maximize)

        discrete_set = DiscreteScenarioSet(scenarios=[(1,), (0,)])

        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("baron")
        pyros_solver = SolverFactory("pyros")

        with LoggingIntercept(level=logging.ERROR) as LOG:
            with self.assertRaises(InvalidValueError):
                pyros_solver.solve(
                    model=m,
                    first_stage_variables=[m.x1],
                    second_stage_variables=[m.x2],
                    uncertain_params=[m.q],
                    uncertainty_set=discrete_set,
                    local_solver=local_solver,
                    global_solver=global_solver,
                    decision_rule_order=1,
                    tee=True,
                )

        err_str = LOG.getvalue()
        self.assertRegex(
            err_str, "Optimizer.*exception.*separation problem.*iteration 0"
        )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_nl_and_ampl_writer_tol(self):
        """
        Test PyROS subsolver call routine behavior
        with respect to the NL and AMPL writer tolerances is as
        expected.
        """
        m = ConcreteModel()
        m.q = Param(initialize=1, mutable=True)
        m.x1 = Var(initialize=1, bounds=(0, 1))
        m.x2 = Var(initialize=2, bounds=(0, m.q))
        m.obj = Objective(expr=m.x1 + m.x2)

        # fixed just inside the PyROS-specified NL writer tolerance.
        m.x1.fix(m.x1.upper + 9.9e-5)

        current_nl_writer_tol = pyomo_nl_writer.TOL, pyomo_ampl_repn.TOL
        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")

        pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.q],
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver=ipopt_solver,
            global_solver=ipopt_solver,
            decision_rule_order=0,
            solve_master_globally=False,
            bypass_global_separation=True,
        )

        self.assertEqual(
            (pyomo_nl_writer.TOL, pyomo_ampl_repn.TOL),
            current_nl_writer_tol,
            msg="Pyomo writer tolerances not restored as expected.",
        )

        # fixed just outside the PyROS-specified writer tolerances.
        # this should be exceptional.
        m.x1.fix(m.x1.upper + 1.01e-4)

        err_msg = (
            "model contains a trivially infeasible variable.*x1"
            ".*fixed.*outside bounds"
        )
        with self.assertRaisesRegex(InfeasibleConstraintException, err_msg):
            pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.q],
                uncertainty_set=BoxSet([[0, 1]]),
                local_solver=ipopt_solver,
                global_solver=ipopt_solver,
                decision_rule_order=0,
                solve_master_globally=False,
                bypass_global_separation=True,
            )

        self.assertEqual(
            (pyomo_nl_writer.TOL, pyomo_ampl_repn.TOL),
            current_nl_writer_tol,
            msg=(
                "Pyomo writer tolerances not restored as expected "
                "after exceptional test."
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_pyros_math_domain_error(self):
        """
        Test PyROS behavior is as expected when there are errors
        encountered while evaluating separation problem objectives.
        """
        m = ConcreteModel()
        m.q = Param(initialize=1, mutable=True)
        m.x1 = Var(initialize=1, bounds=(0, 1))
        m.x2 = Var(initialize=2, bounds=(-m.q, log(m.q)))
        m.obj = Objective(expr=m.x1 + m.x2)

        box_set = BoxSet(bounds=[[0, 1]])

        local_solver = SolverFactory("baron")
        global_solver = SolverFactory("baron")
        pyros_solver = SolverFactory("pyros")

        with self.assertRaisesRegex(
            expected_exception=ValueError,
            expected_regex="(math domain error)|(expected a positive input)",
            msg="Exception arising from math domain error not raised",
        ):
            # should raise math domain error:
            # (1) lower bounding constraint on x2 solved first
            #     in separation. Solution has q = 0
            # (2) upon solution of the first separation problem,
            #     evaluation of x2 - log(q) at q = 0
            #     results in exception
            pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.q],
                uncertainty_set=box_set,
                local_solver=local_solver,
                global_solver=global_solver,
                decision_rule_order=1,
                tee=True,
            )

        # this should result in error stemming from division by zero
        m.x2.setub(1 / m.q)
        with self.assertRaisesRegex(
            expected_exception=ZeroDivisionError,
            expected_regex="division by zero",
            msg="Exception arising from math domain error not raised",
        ):
            pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.q],
                uncertainty_set=box_set,
                local_solver=local_solver,
                global_solver=global_solver,
                decision_rule_order=1,
                tee=True,
            )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_pyros_no_perf_cons(self):
        """
        Ensure PyROS properly accommodates models with no
        second-stage inequality constraints
        (such as effectively deterministic models).
        """
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.q = Param(mutable=True, initialize=1)

        m.obj = Objective(expr=m.x * m.q)

        pyros_solver = SolverFactory("pyros")
        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=[m.q],
            uncertainty_set=BoxSet(bounds=[[0, 1]]),
            local_solver=SolverFactory("ipopt"),
            global_solver=SolverFactory("ipopt"),
            solve_master_globally=True,
        )
        self.assertEqual(
            res.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg=(
                f"Returned termination condition for separation error"
                "test is not {pyrosTerminationCondition.subsolver_error}.",
            ),
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 1),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_nominal_focus_robust_feasible(self):
        """
        Test problem under nominal objective focus terminates
        successfully.
        """
        m = build_leyffer_two_cons()

        # singleton set, guaranteed robust feasibility
        discrete_scenarios = DiscreteScenarioSet(scenarios=[[1.125]])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('baron')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=discrete_scenarios,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            solve_master_globally=False,
            bypass_local_separation=True,
            options={
                "objective_focus": ObjectiveType.nominal,
                "solve_master_globally": True,
            },
        )
        # check for robust feasible termination
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg="Returned termination condition is not return robust_optimal.",
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.u),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_discrete_separation(self):
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        discrete_scenarios = DiscreteScenarioSet(scenarios=[[0.25], [2.0], [1.125]])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('baron')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=discrete_scenarios,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Returned termination condition is not return robust_optimal.",
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.u),),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(
        scip_available and scip_license_is_valid, "SCIP is not available and licensed."
    )
    def test_higher_order_decision_rules(self):
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("scip")
        global_subsolver = SolverFactory("scip")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
                "decision_rule_order": 2,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Returned termination condition is not return robust_optimal.",
        )
        self.assertEqual(len(results.worst_case_param_vals), 1)
        self.assertEqual(len(results.decision_rule._recourse_var_order), 1)
        self.assertEqual(len(results.decision_rule._uncertain_param_order), 1)

    @unittest.skipUnless(scip_available, "Global NLP solver is not available.")
    def test_coefficient_matching_solve(self):
        # Write the deterministic Pyomo model
        m = build_leyffer()
        m.eq_con = Constraint(
            expr=m.u**2 * (m.x2 - 1)
            + m.u * (m.x1**3 + 0.5)
            - 5 * m.u * m.x1 * m.x2
            + m.u * (m.x1 + 2)
            == 0
        )

        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('scip')
        global_subsolver = SolverFactory("scip")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg=(
                "Non-optimal termination condition from robust"
                "feasible coefficient matching problem."
            ),
        )
        self.assertAlmostEqual(
            results.final_objective_value,
            6.0394,
            2,
            msg="Incorrect objective function value.",
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.u),),
                scalar_rules=(),
            ),
        )

    def build_mitsos_4_3(self):
        """
        Create instance of Problem 4_3 from Mitsos (2011)'s
        Test Set of semi-infinite programs.
        """
        # construct the deterministic model
        m = ConcreteModel()
        m.u = Param(initialize=0.5, mutable=True)
        m.x1 = Var(bounds=[-1000, 1000])
        m.x2 = Var(bounds=[-1000, 1000])
        m.x3 = Var(bounds=[-1000, 1000])
        m.con = Constraint(expr=exp(m.u - 1) - m.x1 - m.x2 * m.u - m.x3 * m.u**2 <= 0)
        m.eq_con = Constraint(
            expr=(
                m.u**2 * (m.x2 - 1)
                + m.u * (m.x1**3 + 0.5)
                - 5 * m.u * m.x1 * m.x2
                + m.u * (m.x1 + 2)
                == 0
            )
        )
        m.obj = Objective(expr=m.x1 + m.x2 / 2 + m.x3 / 3)

        return m

    @unittest.skipUnless(
        baron_license_is_valid and scip_available and scip_license_is_valid,
        "Global solvers BARON and SCIP not both available and licensed",
    )
    @unittest.skipIf(
        (24, 1, 5) <= baron_version and baron_version <= (24, 5, 8),
        f"Test expected to fail for BARON version {baron_version}",
    )
    def test_coeff_matching_solver_insensitive(self):
        """
        Check that result for instance with constraint subject to
        coefficient matching is insensitive to subsolver settings. Based
        on Mitsos (2011) semi-infinite programming instance 4_3.
        """
        m = self.build_mitsos_4_3()

        # instantiate BARON subsolver and PyROS solver
        baron = SolverFactory("baron")
        scip = SolverFactory("scip")
        pyros_solver = SolverFactory("pyros")

        # solve with PyROS
        solver_names = {"baron": baron, "scip": scip}
        for name, solver in solver_names.items():
            res = pyros_solver.solve(
                model=m,
                first_stage_variables=[],
                second_stage_variables=[m.x1, m.x2, m.x3],
                uncertain_params=[m.u],
                uncertainty_set=BoxSet(bounds=[[0, 1]]),
                local_solver=solver,
                global_solver=solver,
                objective_focus=ObjectiveType.worst_case,
                solve_master_globally=True,
                bypass_local_separation=True,
                robust_feasibility_tolerance=1e-4,
            )
            self.assertEqual(
                first=res.iterations,
                second=2,
                msg=(
                    "Iterations for Watson 43 instance solved with "
                    f"subsolver {name} not as expected"
                ),
            )
            np.testing.assert_allclose(
                actual=res.final_objective_value,
                # this value can be hand-calculated by analyzing the
                # initial master problem
                desired=0.9781633,
                rtol=0,
                atol=5e-3,
                err_msg=(
                    "Final objective for Watson 43 instance solved with "
                    f"subsolver {name} not as expected"
                ),
            )
            assert_component_to_float_map_almost_equal(
                self, res.worst_case_param_vals, ComponentMap(((m.u, 0.5),))
            )
            assert_decision_rules_almost_equal(
                self,
                res.decision_rule,
                PolynomialDecisionRule(
                    recourse_var_order=(ComponentUID(x) for x in (m.x1, m.x2, m.x3)),
                    uncertain_param_order=(ComponentUID(m.u),),
                    scalar_rules=tuple(
                        _ScalarDRPolynomial(1, {(): x.value})
                        for x in (m.x1, m.x2, m.x3)
                    ),
                ),
            )

    @unittest.skipUnless(
        scip_available and scip_license_is_valid, "SCIP is not available and licensed."
    )
    def test_coefficient_matching_partitioning_insensitive(self):
        """
        Check that result for instance with constraint subject to
        coefficient matching is insensitive to DOF partitioning. Model
        is based on Mitsos (2011) semi-infinite programming instance
        4_3.
        """
        m = self.build_mitsos_4_3()

        global_solver = SolverFactory("scip")
        pyros_solver = SolverFactory("pyros")

        # solve with PyROS
        partitionings = [
            {"fsv": [m.x1, m.x2, m.x3], "ssv": []},
            {"fsv": [], "ssv": [m.x1, m.x2, m.x3]},
        ]
        for partitioning in partitionings:
            res = pyros_solver.solve(
                model=m,
                first_stage_variables=partitioning["fsv"],
                second_stage_variables=partitioning["ssv"],
                uncertain_params=[m.u],
                uncertainty_set=BoxSet(bounds=[[0, 1]]),
                local_solver=global_solver,
                global_solver=global_solver,
                objective_focus=ObjectiveType.worst_case,
                solve_master_globally=True,
                bypass_local_separation=True,
                robust_feasibility_tolerance=1e-4,
            )
            self.assertEqual(
                first=res.iterations,
                second=2,
                msg=(
                    "Iterations for Watson 43 instance solved with "
                    f"first-stage vars {[fsv.name for fsv in partitioning['fsv']]} "
                    f"second-stage vars {[ssv.name for ssv in partitioning['ssv']]} "
                    "not as expected"
                ),
            )
            np.testing.assert_allclose(
                actual=res.final_objective_value,
                desired=0.9781633,
                rtol=0,
                atol=5e-3,
                err_msg=(
                    "Final objective for Watson 43 instance solved with "
                    f"first-stage vars {[fsv.name for fsv in partitioning['fsv']]} "
                    f"second-stage vars {[ssv.name for ssv in partitioning['ssv']]} "
                    "not as expected"
                ),
            )
            assert_component_to_float_map_almost_equal(
                self, res.worst_case_param_vals, ComponentMap(((m.u, 0.5),))
            )
            assert_decision_rules_almost_equal(
                self,
                res.decision_rule,
                PolynomialDecisionRule(
                    recourse_var_order=(ComponentUID(x) for x in partitioning["ssv"]),
                    uncertain_param_order=(ComponentUID(m.u),),
                    scalar_rules=tuple(
                        _ScalarDRPolynomial(1, {(): x.value})
                        for x in partitioning["ssv"]
                    ),
                ),
            )

    @unittest.skipUnless(baron_available, "BARON is not available.")
    def test_coefficient_matching_robust_infeasible_proof_in_pyros(self):
        # Write the deterministic Pyomo model
        m = build_leyffer()
        m.eq_con = Constraint(
            expr=m.u * (m.x1**3 + 0.5)
            - 5 * m.u * m.x1 * m.x2
            + m.u * (m.x1 + 2)
            + m.u**2
            == 0
        )

        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("baron")
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver

        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
            msg="Robust infeasible problem not identified via coefficient matching.",
        )
        self.assertEqual(
            results.iterations, 0, msg="Number of PyROS iterations not as expected."
        )
        self.assertIsNone(results.worst_case_param_vals)
        self.assertIsNone(results.decision_rule)

    @unittest.skipUnless(ipopt_available, "IPOPT not available")
    def test_coefficient_matching_robust_infeasible_param_only_con(self):
        """
        Test robust infeasibility reported due to equality
        constraint depending only on uncertain params.
        """
        m = build_leyffer()
        m.robust_infeasible_eq_con = Constraint(expr=m.u == 1)

        box_set = BoxSet(bounds=[(0.25, 2)])

        ipopt = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")

        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=box_set,
            local_solver=ipopt,
            global_solver=ipopt,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
            msg="Robust infeasible problem not identified via coefficient matching.",
        )
        self.assertEqual(
            results.iterations, 0, msg="Number of PyROS iterations not as expected."
        )
        self.assertIsNone(results.worst_case_param_vals)
        self.assertIsNone(results.decision_rule)

    @unittest.skipUnless(ipopt_available, "IPOPT not available.")
    def test_coefficient_matching_nonlinear_expr(self):
        """
        Test behavior of PyROS solver for model with
        equality constraint that cannot be reformulated via
        coefficient matching due to nonlinearity.
        """
        m = build_leyffer()
        m.eq_con = Constraint(expr=m.u**2 * (m.x2 - 1) == 0)

        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("ipopt")
        global_subsolver = SolverFactory("ipopt")

        # Call the PyROS solver
        with LoggingIntercept(module="pyomo.contrib.pyros", level=logging.DEBUG) as LOG:
            results = pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.u],
                uncertainty_set=interval,
                local_solver=local_subsolver,
                global_solver=global_subsolver,
                options={
                    "objective_focus": ObjectiveType.worst_case,
                    "solve_master_globally": False,
                    "bypass_global_separation": True,
                    "decision_rule_order": 1,
                },
            )

        pyros_log = LOG.getvalue()
        self.assertRegex(
            pyros_log, r".*Equality constraint '.*eq_con.*'.*cannot be written.*"
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.x2),),
                uncertain_param_order=(ComponentUID(m.u),),
                # coefficient matching says x2 == 1,
                # effectively forcing slope of decision rule to 0
                scalar_rules=(_ScalarDRPolynomial(1, {(): 1, (0,): 0}),),
            ),
        )

    @unittest.skipUnless(ipopt_available, "IPOPT not available.")
    def test_coefficient_matching_certain_param(self):
        m = ConcreteModel()
        m.q1 = Param(mutable=True, initialize=1)
        m.q2 = Param(mutable=True, initialize=1)
        m.x1 = Var(bounds=[0, 1])
        m.x2 = Var(bounds=[0, 1])
        m.eq_con = Constraint(expr=m.q1 * m.x1 - m.x2 + m.q2 == 0)
        m.obj = Objective(expr=m.x1 + m.x2)

        pyros_solver = SolverFactory("pyros")
        ipopt = SolverFactory("ipopt")
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.q1, m.q2],
            # makes q2 a certain param
            # so the equality constraint should be coefficient matched
            # with respect to q1 only
            uncertainty_set=BoxSet([[1, 2], [1, 1]]),
            local_solver=ipopt,
            global_solver=ipopt,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
        )
        self.assertEqual(results.iterations, 1)
        self.assertAlmostEqual(first=results.final_objective_value, second=1, places=2)
        self.assertEqual(m.x1.value, 0)
        self.assertEqual(m.x2.value, 1)
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.q1, 1), (m.q2, 1)))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q1), ComponentUID(m.q2)),
                scalar_rules=(),
            ),
        )

        results2 = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.q1, m.q2],
            # now both parameters are truly uncertain;
            # problem should be robust infeasible
            uncertainty_set=BoxSet([[1, 2], [1, 2]]),
            local_solver=ipopt,
            global_solver=ipopt,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )
        self.assertEqual(
            results2.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
        )
        # robust infeasibility detected in coefficient matching
        self.assertEqual(results2.iterations, 0)
        self.assertIsNone(results2.worst_case_param_vals)
        self.assertIsNone(results2.decision_rule)

    @unittest.skipUnless(ipopt_available, "IPOPT not available.")
    def test_coefficient_matching_single_certain_param(self):
        m = ConcreteModel()
        m.q = Param(initialize=1, mutable=True)
        m.x1 = Var(bounds=[1, 2])
        m.x2 = Var(bounds=[1, 2])
        # unless the uncertain parameter q is fixed to a single value,
        # this constraint is subject to coefficient matching
        m.con = Constraint(expr=m.q * m.x1 - m.x2 == 0)
        m.obj = Objective(expr=m.x1 + m.x2)

        ipopt = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")

        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=BoxSet([[1, 1]]),
            local_solver=ipopt,
            global_solver=ipopt,
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 2)
        self.assertAlmostEqual(m.x1.value, 1)
        self.assertAlmostEqual(m.x2.value, 1)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 1),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(),
            ),
        )

        res2 = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=BoxSet([[1, 2]]),
            local_solver=ipopt,
            global_solver=ipopt,
        )
        self.assertEqual(
            res2.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
        )
        self.assertEqual(res2.iterations, 1)
        self.assertIsNone(res2.worst_case_param_vals)
        self.assertIsNone(res2.decision_rule)

        # when q constrained to 0, still robust infeasible,
        # as the equality constraint fixes x2 to 0 (out of bounds)
        res3 = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=BoxSet([[0, 0]]),
            local_solver=ipopt,
            global_solver=ipopt,
            nominal_uncertain_param_vals=[0],
        )
        self.assertEqual(
            res3.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
        )
        self.assertEqual(res3.iterations, 1)
        self.assertIsNone(res3.worst_case_param_vals)
        self.assertIsNone(res3.decision_rule)

    @unittest.skipUnless(scip_available, "Global NLP solver is not available.")
    def test_coefficient_matching_singleton_set(self):
        m = build_leyffer()
        # when uncertainty set is singleton,
        # this constraint should not be coefficient matched;
        # otherwise problem is reported robust infeasible
        m.eq_con = Constraint(
            expr=m.u * (m.x1**3 + 0.5)
            - 5 * m.u * m.x1 * m.x2
            + m.u * (m.x1 + 2)
            + m.u**2
            == 0
        )

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('scip')
        global_subsolver = SolverFactory("scip")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=BoxSet(bounds=[(value(m.u), value(m.u))]),
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
        )
        self.assertEqual(results.iterations, 1)
        self.assertAlmostEqual(
            first=results.final_objective_value,
            second=2.4864,
            places=2,
            msg="Incorrect objective function value.",
        )
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.u),),
                scalar_rules=(),
            ),
        )

        results2 = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u],
            uncertainty_set=BoxSet(bounds=[(value(m.u), 1e-3 + value(m.u))]),
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )
        self.assertEqual(
            results2.pyros_termination_condition,
            pyrosTerminationCondition.robust_infeasible,
        )
        self.assertEqual(results2.iterations, 0)
        self.assertEqual(results2.final_objective_value, None)
        self.assertIsNone(results2.worst_case_param_vals)
        self.assertIsNone(results2.decision_rule)

    @unittest.skipUnless(ipopt_available, "IPOPT not available")
    def test_pyros_certain_params_ipopt_degrees_of_freedom(self):
        """
        Test PyROS with IPOPT as subsolver does not run into
        subproblems not solved successfully due to too few
        degrees of freedom.
        """
        # choose a value of 2 or more
        num_uncertain_params = 5

        m = ConcreteModel()
        m.x = Var(bounds=[1, 2])
        m.q = Param(range(num_uncertain_params), initialize=1, mutable=True)
        m.obj = Objective(expr=m.x + sum(m.q.values()))

        # only the first uncertain parameter is effectively uncertain
        box_set = BoxSet([[1, 2]] + [[1, 1]] * (num_uncertain_params - 1))

        pyros_solver = SolverFactory("pyros")

        # IPOPT is sensitive to models with too few degrees of freedom
        ipopt = SolverFactory('ipopt')

        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=box_set,
            local_solver=ipopt,
            global_solver=ipopt,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "bypass_local_separation": True,
            },
        )

        # if treatment of uncertainty set constraints that
        # depend only on singleton uncertain parameters is not
        # appropriate, then subsolver error termination may occur
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
        )
        self.assertEqual(results.iterations, 2)
        self.assertAlmostEqual(
            first=results.final_objective_value,
            second=2 + num_uncertain_params,
            places=2,
        )
        self.assertEqual(m.x.value, 1)
        assert_component_to_float_map_almost_equal(
            self,
            results.worst_case_param_vals,
            ComponentMap(((q, 2 if idx == 0 else 1) for idx, q in m.q.items())),
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=[ComponentUID(q) for q in m.q.values()],
                scalar_rules=(),
            ),
        )

    @parameterized.expand([[True, 1], [True, 2], [False, 1], [False, 2]])
    def test_two_stage_set_nonstatic_dr_robust_opt(self, use_discrete_set, dr_order):
        """
        Test problems that are sensitive to the DR order efficiency.

        If the efficiency is not switched off properly, then
        PyROS may terminate prematurely with a(n inaccurate)
        robust infeasibility status.
        """
        m = ConcreteModel()
        m.x = Var(bounds=[-2, 2], initialize=0)
        m.z = Var(bounds=[-10, 10], initialize=0)
        m.q = Param(initialize=2, mutable=True)
        m.obj = Objective(expr=m.x + m.z, sense=maximize)
        # when uncertainty set is discrete, the
        # preprocessor should write out this constraint for
        # each scenario as a first-stage constraint
        # otherwise, coefficient matching constraint
        # requires only the affine DR coefficient be nonzero
        m.xz_con = Constraint(expr=m.z == m.q)

        uncertainty_set = (
            DiscreteScenarioSet([[2], [3]]) if use_discrete_set else BoxSet([[2, 3]])
        )
        baron = SolverFactory("baron")
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=m.z,
            uncertain_params=m.q,
            uncertainty_set=uncertainty_set,
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
            bypass_local_separation=True,
            decision_rule_order=dr_order,
            objective_focus="worst_case",
        )
        self.assertEqual(
            # DR efficiency should have been switched off due to
            # DR-dependent equalities, so robust optimal
            # if the DR efficiency was not switched off, then
            # robust infeasibililty would have been prematurely reported
            res.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
        )
        self.assertEqual(res.iterations, 1)
        # optimal solution evaluated under worst-case scenario
        self.assertAlmostEqual(res.final_objective_value, 4, places=4)
        self.assertAlmostEqual(m.x.value, 2, places=4)
        self.assertAlmostEqual(m.z.value, 2, places=4)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.z),),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(
                    _ScalarDRPolynomial(
                        num_uncertain_params=1,
                        terms={
                            (): 0,
                            (0,): 1,
                            **({(0, 0): 0} if dr_order == 2 else {}),
                        },
                    ),
                ),
            ),
        )

    @unittest.skipUnless(baron_available, "BARON is not available.")
    def test_pyros_discrete_intersection(self):
        """
        Test PyROS properly supports intersection set involving
        discrete set.
        """
        m = ConcreteModel()
        m.q1 = Param(initialize=0.5, mutable=True)
        m.q2 = Param(initialize=0.5, mutable=True)
        m.x1 = Var(bounds=[0, 1])
        m.x2 = Var(bounds=[0, 1])
        m.obj = Objective(expr=m.x1 + m.x2)
        m.con1 = Constraint(expr=m.x1 >= m.q1)
        m.con2 = Constraint(expr=m.x2 >= m.q2)
        iset = IntersectionSet(
            BoxSet(bounds=[[0, 2]] * 2),
            DiscreteScenarioSet([[0, 0], [0.5, 0.5], [1, 1], [3, 3]]),
        )
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.q1, m.q2],
            uncertainty_set=iset,
            # note: using BARON instead of IPOPT.
            #       when IPOPT is used, this test will fail,
            #       as the discrete separation routine does not
            #       account for the case where there are no
            #       adjustable variables in the model
            #       (i.e. separation models without any variables).
            #       will be addressed later when the subproblem
            #       solve routines are refactored
            local_solver="baron",
            global_solver="baron",
            solve_master_globally=True,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 2)
        # check worst-case optimal solution
        self.assertAlmostEqual(res.final_objective_value, 2)
        self.assertAlmostEqual(m.x1.value, 1)
        self.assertAlmostEqual(m.x2.value, 1)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q1, 0.5), (m.q2, 0.5)))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q1), ComponentUID(m.q2)),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_intersection_aux_vars(self):
        """
        Test PyROS properly supports intersection set
        in which at least one of the intersected sets
        is defined with auxiliary variables.
        """
        m = ConcreteModel()
        m.q1 = Param(initialize=0.5, mutable=True)
        m.q2 = Param(initialize=0.5, mutable=True)
        m.x1 = Var(bounds=[0, 1])
        m.x2 = Var(bounds=[0, 1])
        m.obj = Objective(expr=m.x1 + m.x2)
        m.con1 = Constraint(expr=m.x1 >= m.q1)
        m.con2 = Constraint(expr=m.x2 >= m.q2)
        iset = IntersectionSet(
            AxisAlignedEllipsoidalSet(center=(0, 0), half_lengths=(1, 1)),
            # factor model set requires auxiliary variables
            FactorModelSet(
                origin=[0, 0], psi_mat=np.eye(2), number_of_factors=2, beta=0.5
            ),
        )
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.q1, m.q2],
            uncertainty_set=iset,
            local_solver="ipopt",
            global_solver="ipopt",
            solve_master_globally=True,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 3)
        # check worst-case optimal solution
        self.assertAlmostEqual(res.final_objective_value, 2, places=5)
        self.assertAlmostEqual(m.x1.value, 1)
        self.assertAlmostEqual(m.x2.value, 1)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q1, 0.5), (m.q2, 0.5)))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q1), ComponentUID(m.q2)),
                scalar_rules=(),
            ),
        )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_dr_interface_ordering(self):
        """
        Test PyROS DR interface returns coefficients in expected order.
        """
        m = ConcreteModel()
        m.q1 = Param(initialize=0.5, mutable=True)
        m.q2 = Param(initialize=0.5, mutable=True)
        m.x1 = Var(bounds=[1, 1])
        m.x2 = Var(bounds=[m.q1, m.q1])
        x3_bound_expr = 3 + m.q1 * m.q2
        m.x3 = Var(bounds=[x3_bound_expr, x3_bound_expr])
        m.obj = Objective(expr=m.x1 + m.x2 + m.x3 + m.q2)
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=[],
            second_stage_variables=[m.x1, m.x2, m.x3],
            uncertain_params=[m.q1, m.q2],
            uncertainty_set=BoxSet([[0, 1]] * 2),
            local_solver="ipopt",
            global_solver="ipopt",
            decision_rule_order=2,
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        self.assertEqual(m.x1.value, 1)
        self.assertAlmostEqual(m.x2.value, 0.5)  # nominal realization
        self.assertAlmostEqual(m.x3.value, 3.25)
        # nominal objective
        self.assertAlmostEqual(res.final_objective_value, 5.25)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q1, 0.5), (m.q2, 0.5)))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(x) for x in (m.x1, m.x2, m.x3)),
                uncertain_param_order=(ComponentUID(m.q1), ComponentUID(m.q2)),
                scalar_rules=(
                    # only the static term for x1,
                    # since x1 is effectively first-stage
                    _ScalarDRPolynomial(2, {(): 1}),
                    # for x2 and x3, the DRs follow from coefficient
                    # matching
                    _ScalarDRPolynomial(
                        2, {(): 0, (0,): 1, (1,): 0, (0, 0): 0, (0, 1): 0, (1, 1): 0}
                    ),
                    _ScalarDRPolynomial(
                        2, {(): 3, (0,): 0, (1,): 0, (0, 0): 0, (0, 1): 1, (1, 1): 0}
                    ),
                ),
            ),
        )


@unittest.skipUnless(ipopt_available, "IPOPT not available.")
class TestPyROSSeparationPriorityOrder(unittest.TestCase):
    """
    Test PyROS solver behavior with respect to specification
    of separation priorities.
    """

    def test_priority_nominal_only_eq(self):
        m = ConcreteModel()
        m.q = Param(initialize=0, mutable=True)
        m.x = Var(bounds=[-2, 2])
        m.z = Var(bounds=(None, m.q))
        m.eq_con = Constraint(expr=m.z == m.q**2)
        m.obj = Objective(expr=m.x + m.z, sense=minimize)
        m.pyros_separation_priority = Suffix()
        # enforce equality  only nominally, or else model would be
        # robust infeasible with [0, 1] interval uncertainty set
        # due to coefficient matching of the equality
        m.pyros_separation_priority[m.eq_con] = None
        pyros_solver = SolverFactory("pyros")
        ipopt = SolverFactory("ipopt")
        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[m.z],
            uncertain_params=[m.q],
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver=ipopt,
            global_solver=ipopt,
            objective_focus="worst_case",
            bypass_global_separation=True,
            solve_master_globally=True,
            decision_rule_order=0,
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(m.x.value, -2)
        self.assertEqual(m.z.value, 0)
        self.assertAlmostEqual(res.final_objective_value, -2, places=4)
        # z is essentially fixed due to the equality,
        # and x not involved in any constraints, so:
        self.assertEqual(res.iterations, 1)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 0),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.z),),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(_ScalarDRPolynomial(1, {(): 0}),),
            ),
        )

    def test_priority_nominal_only_var_bounds(self):
        m = ConcreteModel()
        m.q = Param(initialize=0, mutable=True)
        m.x = Var(bounds=[-2, 2])
        m.y = Var(bounds=(m.q, None))
        m.eq_con = Constraint(expr=m.y == m.q**2)
        m.obj = Objective(expr=m.x + m.y, sense=minimize)
        m.pyros_separation_priority = Suffix()
        # enforce bounds only nominally, or else model is robust
        # infeasible with [0, 1] interval uncertainty set
        m.pyros_separation_priority[m.y] = None
        pyros_solver = SolverFactory("pyros")
        ipopt = SolverFactory("ipopt")
        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=[m.q],
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver=ipopt,
            global_solver=ipopt,
            objective_focus="worst_case",
            bypass_global_separation=True,
            solve_master_globally=True,
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(m.x.value, -2)
        self.assertEqual(m.y.value, 1)
        # epigraph constraint is separated (due to worst-case focus),
        # need only one more iteration to achieve robustness
        self.assertEqual(res.iterations, 2)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 1),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(),
            ),
        )

    def test_priority_nominal_only_ineq(self):
        m = ConcreteModel()
        m.q = Param(initialize=0, mutable=True)
        m.x = Var(bounds=[-2, 2])
        m.y = Var()
        m.con = Constraint(expr=m.y >= m.q)
        m.eq_con = Constraint(expr=m.y == m.q**2)
        m.obj = Objective(expr=m.x + m.y, sense=minimize)
        m.pyros_separation_priority = Suffix()
        # enforce inequality only nominally, or else model is robust
        # infeasible with [0, 1] interval uncertainty set
        m.pyros_separation_priority[m.con] = None
        pyros_solver = SolverFactory("pyros")
        ipopt = SolverFactory("ipopt")
        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[],
            uncertain_params=[m.q],
            uncertainty_set=BoxSet([[0, 1]]),
            local_solver=ipopt,
            global_solver=ipopt,
            objective_focus="worst_case",
            bypass_global_separation=True,
            solve_master_globally=True,
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(m.x.value, -2)
        self.assertEqual(m.y.value, 1)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 1),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(),
            ),
        )

    def test_priority_skip_all_separation(self):
        m = build_leyffer_two_cons()
        m_det = m.clone()
        m.pyros_separation_priority = Suffix()
        m.pyros_separation_priority[None] = None
        interval = BoxSet(bounds=[(0.25, 2)])
        pyros_solver = SolverFactory("pyros")
        local_subsolver = SolverFactory('ipopt')
        global_subsolver = SolverFactory("ipopt")

        res = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus="worst_case",
            bypass_global_separation=True,
            # note: this gets overridden by the priority suffix,
            #       and is therefore ignored
            separation_priority_order={"con1": 2},
            decision_rule_order=1,
        )

        self.assertEqual(
            res.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg="Returned termination condition is not return robust_optimal.",
        )
        self.assertEqual(res.iterations, 1)
        assert_optimal_termination(local_subsolver.solve(m_det))
        # when all separation problems bypassed, PyROS reduces to a
        # solving the deterministic model
        self.assertAlmostEqual(m.x1.value, m_det.x1.value, places=4)
        self.assertAlmostEqual(m.x2.value, m_det.x2.value, places=4)
        self.assertAlmostEqual(m.x3.value, m_det.x3.value, places=4)
        self.assertAlmostEqual(value(m.obj), value(m_det.obj), places=4)
        self.assertAlmostEqual(res.final_objective_value, value(m_det.obj), places=4)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.u, 1.125),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.x2),),
                uncertain_param_order=(ComponentUID(m.u),),
                scalar_rules=(_ScalarDRPolynomial(1, {(): m.x2.value, (0,): 0}),),
            ),
        )

    def test_priority_order_invariant(self):
        m = build_leyffer_two_cons()
        m2 = m.clone()
        interval = BoxSet(bounds=[(0.25, 2)])
        pyros_solver = SolverFactory("pyros")
        local_subsolver = SolverFactory('ipopt')
        global_subsolver = SolverFactory("ipopt")
        res1 = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus="worst_case",
            bypass_global_separation=True,
            separation_priority_order={"con1": 2},
        )
        self.assertEqual(
            res1.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg="Returned termination condition is not return robust_optimal.",
        )

        m2.pyros_separation_priority = Suffix()
        m2.pyros_separation_priority[m2.con1] = 2
        res2 = pyros_solver.solve(
            model=m2,
            first_stage_variables=[m2.x1],
            second_stage_variables=[m2.x2],
            uncertain_params=[m2.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus="worst_case",
            bypass_global_separation=True,
        )
        self.assertEqual(
            res2.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg="Returned termination condition is not return robust_optimal.",
        )

        # confirm results are identical
        self.assertEqual(res2.iterations, res1.iterations)
        self.assertEqual(res2.final_objective_value, res1.final_objective_value)
        self.assertEqual(m.x1.value, m2.x1.value)
        self.assertEqual(m.x2.value, m2.x2.value)
        self.assertEqual(m.x3.value, m2.x3.value)
        self.assertAlmostEqual(
            res1.worst_case_param_vals[m.u], res2.worst_case_param_vals[m2.u]
        )
        assert_decision_rules_almost_equal(self, res1.decision_rule, res2.decision_rule)


@unittest.skipUnless(baron_available, "BARON not available")
class TestReformulateSecondStageEqualitiesDiscrete(unittest.TestCase):
    """
    Test behavior of PyROS solver when the uncertainty set is
    discrete and there are second-stage
    equality constraints that are state-variable independent,
    and therefore, subject to reformulation.
    """

    def build_single_stage_model(self):
        m = ConcreteModel()
        m.x = Var(range(3), bounds=[-2, 2], initialize=0)
        m.q = Param(range(3), initialize=0, mutable=True)
        m.c = Param(range(3), initialize={0: 1, 1: 0, 2: 1})
        m.obj = Objective(expr=sum(m.x[i] * m.c[i] for i in m.x), sense=maximize)
        # when uncertainty set is discrete, the
        # preprocessor should write out this constraint for
        # each scenario as a first-stage constraint
        m.xq_con = Constraint(expr=sum(m.x[i] * m.q[i] for i in m.x) == 0)
        return m

    def build_two_stage_model(self):
        m = ConcreteModel()
        m.x = Var(bounds=[None, None], initialize=0)
        m.z = Var(bounds=[-2, 2], initialize=0)
        m.q = Param(initialize=2, mutable=True)
        m.obj = Objective(expr=m.x + m.z, sense=maximize)
        # when uncertainty set is discrete, the
        # preprocessor should write out this constraint for
        # each scenario as a first-stage constraint
        m.xz_con = Constraint(expr=m.x + m.q * m.z == 0)
        return m

    def test_single_stage_discrete_set_fullrank(self):
        m = self.build_single_stage_model()
        uncertainty_set = DiscreteScenarioSet(
            # reformulating second-stage equality for these scenarios
            # should result in first-stage equalities finally being
            # (full-column-rank matrix) @ (x) == 0
            # so x=0 is sole robust feasible solution
            scenarios=[
                [0] * len(m.q),
                [1] * len(m.q),
                list(range(1, len(m.q) + 1)),
                [(idx + 1) ** 2 for idx in m.q],
            ]
        )
        baron = SolverFactory("baron")
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=uncertainty_set,
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
            bypass_local_separation=True,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 0, places=4)
        self.assertAlmostEqual(m.x[0].value, 0, places=4)
        self.assertAlmostEqual(m.x[1].value, 0, places=4)
        self.assertAlmostEqual(m.x[2].value, 0, places=4)
        assert_component_to_float_map_almost_equal(
            self,
            res.worst_case_param_vals,
            ComponentMap([(q, 0) for q in m.q.values()]),
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(q) for q in m.q.values()),
                scalar_rules=(),
            ),
        )

    def test_single_stage_discrete_set_rank2(self):
        m = self.build_single_stage_model()
        uncertainty_set = DiscreteScenarioSet(
            # reformulating second-stage equality for these scenarios
            # should make the optimal solution unique
            scenarios=[[0] * len(m.q), [1] * len(m.q), [(idx + 1) ** 2 for idx in m.q]]
        )
        baron = SolverFactory("baron")
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=uncertainty_set,
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
            bypass_local_separation=True,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 2, places=4)
        # optimal solution is unique
        self.assertAlmostEqual(m.x[0].value, 5 / 4, places=4)
        self.assertAlmostEqual(m.x[1].value, -2, places=4)
        self.assertAlmostEqual(m.x[2].value, 3 / 4, places=4)
        assert_component_to_float_map_almost_equal(
            self,
            res.worst_case_param_vals,
            ComponentMap([(q, 0) for q in m.q.values()]),
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(q) for q in m.q.values()),
                scalar_rules=(),
            ),
        )

    def test_single_stage_discrete_set_rank1(self):
        m = self.build_single_stage_model()
        uncertainty_set = DiscreteScenarioSet(
            scenarios=[[0] * len(m.q), [2] * len(m.q), [3] * len(m.q)]
        )
        baron = SolverFactory("baron")
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=uncertainty_set,
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
            bypass_local_separation=True,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 2, places=4)
        # subject to these scenarios, the optimal solution is non-unique,
        # but should satisfy this check
        self.assertAlmostEqual(m.x[1].value, -2, places=4)
        assert_component_to_float_map_almost_equal(
            self,
            res.worst_case_param_vals,
            ComponentMap([(q, 0) for q in m.q.values()]),
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(),
                uncertain_param_order=(ComponentUID(q) for q in m.q.values()),
                scalar_rules=(),
            ),
        )

    def test_two_stage_discrete_set_rank2_affine_dr(self):
        m = self.build_two_stage_model()
        uncertainty_set = DiscreteScenarioSet([[2], [3]])
        baron = SolverFactory("baron")
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=m.z,
            uncertain_params=m.q,
            uncertainty_set=uncertainty_set,
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
            bypass_local_separation=True,
            decision_rule_order=1,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 2, places=4)
        self.assertAlmostEqual(m.x.value, 4, places=4)
        self.assertAlmostEqual(m.z.value, -2, places=4)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.z),),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(_ScalarDRPolynomial(1, {(): -10 / 3, (0,): 2 / 3}),),
            ),
        )

    def test_two_stage_discrete_set_fullrank_affine_dr(self):
        m = self.build_two_stage_model()
        uncertainty_set = DiscreteScenarioSet([[2], [3], [4]])
        baron = SolverFactory("baron")
        res = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=m.z,
            uncertain_params=m.q,
            uncertainty_set=uncertainty_set,
            local_solver=baron,
            global_solver=baron,
            solve_master_globally=True,
            bypass_local_separation=True,
            decision_rule_order=1,
            objective_focus="worst_case",
        )
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 0, places=4)
        # the second-stage equalities are a full rank linear system
        # in x and the DR variables, with RHS 0, so all
        # variables must be 0
        self.assertAlmostEqual(m.x.value, 0, places=4)
        self.assertAlmostEqual(m.z.value, 0, places=4)
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((m.q, 2),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.z),),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(_ScalarDRPolynomial(1, {(): 0, (0,): 0}),),
            ),
        )


@unittest.skipUnless(ipopt_available, "IPOPT not available.")
class TestPyROSVarsAsUncertainParams(unittest.TestCase):
    """
    Test PyROS solver treatment of Var/VarData
    objects passed as uncertain parameters.
    """

    def build_model_objects(self):
        mdl1 = build_leyffer_two_cons_two_params()

        # clone: use a Var to represent the uncertain parameter.
        #        to ensure Var is out of scope of all subproblems
        #        as viewed by the subsolvers,
        #        let's make the bounds exclude the nominal value;
        #        PyROS should ignore these bounds as well
        mdl2 = mdl1.clone()
        mdl2.uvar = Var(
            [1, 2], initialize={1: mdl2.u1.value, 2: mdl2.u2.value}, bounds=(-1, 0)
        )

        # want to test replacement of named expressions
        # in preprocessing as well,
        # so we add a simple placeholder expression
        mdl2.uvar2_expr = Expression(expr=mdl2.uvar[2])

        for comp in [mdl2.con1, mdl2.con2, mdl2.obj]:
            comp.set_value(
                replace_expressions(
                    expr=comp.expr,
                    substitution_map={
                        id(mdl2.u1): mdl2.uvar[1],
                        id(mdl2.u2): mdl2.uvar2_expr,
                    },
                )
            )
        box_set = BoxSet([[0.25, 2], [0.5, 1.5]])

        return mdl1, mdl2, box_set

    def test_pyros_unfixed_vars_as_uncertain_params(self):
        """
        Test PyROS raises exception if unfixed Vars are
        passed to the argument `uncertain_params`.
        """
        _, mdl2, box_set = self.build_model_objects()
        mdl2.uvar.unfix()

        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")

        err_str_1 = r".*VarData object with name 'uvar\[1\]' is not fixed"
        with self.assertRaisesRegex(ValueError, err_str_1):
            pyros_solver.solve(
                model=mdl2,
                first_stage_variables=[mdl2.x1, mdl2.x2],
                second_stage_variables=[],
                uncertain_params=mdl2.uvar,
                uncertainty_set=box_set,
                local_solver=ipopt_solver,
                global_solver=ipopt_solver,
            )
        with self.assertRaisesRegex(ValueError, err_str_1):
            pyros_solver.solve(
                model=mdl2,
                first_stage_variables=[mdl2.x1, mdl2.x2],
                second_stage_variables=[],
                uncertain_params=[mdl2.uvar[1], mdl2.uvar[2]],
                uncertainty_set=box_set,
                local_solver=ipopt_solver,
                global_solver=ipopt_solver,
            )

        mdl2.uvar[1].fix()
        err_str_2 = r".*VarData object with name 'uvar\[2\]' is not fixed"
        with self.assertRaisesRegex(ValueError, err_str_2):
            pyros_solver.solve(
                model=mdl2,
                first_stage_variables=[mdl2.x1, mdl2.x2],
                second_stage_variables=[],
                uncertain_params=mdl2.uvar,
                uncertainty_set=box_set,
                local_solver=ipopt_solver,
                global_solver=ipopt_solver,
            )
        with self.assertRaisesRegex(ValueError, err_str_2):
            pyros_solver.solve(
                model=mdl2,
                first_stage_variables=[mdl2.x1, mdl2.x2],
                second_stage_variables=[],
                uncertain_params=[mdl2.uvar[1], mdl2.uvar[2]],
                uncertainty_set=box_set,
                local_solver=ipopt_solver,
                global_solver=ipopt_solver,
            )

    def test_pyros_vars_as_uncertain_params_correct(self):
        """
        Test PyROS solver result is invariant to the type used
        in argument `uncertain_params`.
        """
        mdl1, mdl2, box_set = self.build_model_objects()

        # explicitly fixed
        mdl2.uvar.fix()

        # fixed by bounds that are literal constants
        mdl3 = mdl2.clone()
        mdl3.uvar.unfix()
        mdl3.uvar[1].setlb(mdl3.uvar[1].value)
        mdl3.uvar[1].setub(mdl3.uvar[1].value)
        mdl3.uvar[2].setlb(mdl3.uvar[2].value)
        mdl3.uvar[2].setub(mdl3.uvar[2].value)

        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")

        res1 = pyros_solver.solve(
            model=mdl1,
            first_stage_variables=[mdl1.x1, mdl1.x2],
            second_stage_variables=[],
            uncertain_params=[mdl1.u1, mdl1.u2],
            uncertainty_set=box_set,
            local_solver=ipopt_solver,
            global_solver=ipopt_solver,
        )
        self.assertEqual(
            res1.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )

        for model, adverb in zip([mdl2, mdl3], ["explicitly", "by bounds"]):
            res = pyros_solver.solve(
                model=model,
                first_stage_variables=[model.x1, model.x2],
                second_stage_variables=[],
                uncertain_params=model.uvar,
                uncertainty_set=box_set,
                local_solver=ipopt_solver,
                global_solver=ipopt_solver,
            )
            self.assertEqual(
                res.pyros_termination_condition,
                res1.pyros_termination_condition,
                msg=(
                    "PyROS termination condition "
                    "is sensitive to uncertain parameter component type "
                    f"when uncertain parameter is a Var fixed {adverb}."
                ),
            )
            self.assertEqual(
                res1.final_objective_value,
                res.final_objective_value,
                msg=(
                    "PyROS termination condition "
                    "is sensitive to uncertain parameter component type "
                    f"when uncertain parameter is a Var fixed {adverb}."
                ),
            )
            self.assertEqual(
                res1.iterations,
                res.iterations,
                msg=(
                    "PyROS iteration count "
                    "is sensitive to uncertain parameter component type "
                    f"when uncertain parameter is a Var fixed {adverb}."
                ),
            )
            assert_component_to_float_map_almost_equal(
                self,
                res.worst_case_param_vals,
                ComponentMap(
                    [
                        (param, nomval)
                        for param, nomval in zip(
                            res.config.uncertain_params,
                            res.config.nominal_uncertain_param_vals,
                        )
                    ]
                ),
            )
            assert_decision_rules_almost_equal(
                self,
                res.decision_rule,
                PolynomialDecisionRule(
                    recourse_var_order=(),
                    uncertain_param_order=(
                        ComponentUID(p) for p in model.uvar.values()
                    ),
                    scalar_rules=(),
                ),
            )


@unittest.skipUnless(scip_available, "Global NLP solver is not available.")
class testBypassingSeparation(unittest.TestCase):
    @unittest.skipUnless(scip_available, "SCIP is not available.")
    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_bypass_global_separation(self):
        """Test bypassing of global separation solve calls."""
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('ipopt')
        global_subsolver = SolverFactory("scip")

        # Call the PyROS solver
        with LoggingIntercept(level=logging.WARNING) as LOG:
            results = pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.u],
                uncertainty_set=interval,
                local_solver=local_subsolver,
                global_solver=global_subsolver,
                options={
                    "objective_focus": ObjectiveType.worst_case,
                    "solve_master_globally": True,
                    "decision_rule_order": 0,
                    "bypass_global_separation": True,
                },
            )

        # check termination robust optimal
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Returned termination condition is not return robust_optimal.",
        )

        # since robust optimal, we also expect warning-level logger
        # message about bypassing of global separation subproblems
        warning_msgs = LOG.getvalue()
        self.assertRegex(
            warning_msgs,
            (
                r".*Option to bypass global separation was chosen\. "
                r"Robust feasibility and optimality of the reported "
                r"solution are not guaranteed\."
            ),
        )


@unittest.skipUnless(
    baron_available and baron_license_is_valid,
    "Global NLP solver is not available and licensed.",
)
class testUninitializedVars(unittest.TestCase):
    def test_uninitialized_vars(self):
        """
        Test a simple PyROS model instance with uninitialized
        first-stage and second-stage variables.
        """
        m = ConcreteModel()

        # parameters
        m.ell0 = Param(initialize=1)
        m.u0 = Param(initialize=3)
        m.ell = Param(initialize=1)
        m.u = Param(initialize=5)
        m.p = Param(initialize=m.u0, mutable=True)
        m.r = Param(initialize=0.1)

        # variables
        m.x = Var(bounds=(m.ell0, m.u0))
        m.z = Var(bounds=(m.ell0, m.p))
        m.t = Var(initialize=1, bounds=(0, m.r))
        m.w = Var(bounds=(0, 1))

        # objectives
        m.obj = Objective(expr=-m.x**2 + m.z**2)

        # auxiliary constraints
        m.t_lb_con = Constraint(expr=m.x - m.z <= m.t)
        m.t_ub_con = Constraint(expr=-m.t <= m.x - m.z)

        # other constraints
        m.con1 = Constraint(expr=m.x - m.z >= 0.1)
        m.eq_con = Constraint(expr=m.w == 0.5 * m.t)

        box_set = BoxSet(bounds=((value(m.ell), value(m.u)),))

        # solvers
        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("baron")

        # pyros setup
        pyros_solver = SolverFactory("pyros")

        # solve for different decision rule orders
        for dr_order in [0, 1, 2]:
            model = m.clone()

            # degree of freedom partitioning
            fsv = [model.x]
            ssv = [model.z, model.t]
            uncertain_params = [model.p]

            res = pyros_solver.solve(
                model=model,
                first_stage_variables=fsv,
                second_stage_variables=ssv,
                uncertain_params=uncertain_params,
                uncertainty_set=box_set,
                local_solver=local_solver,
                global_solver=global_solver,
                objective_focus=ObjectiveType.worst_case,
                decision_rule_order=2,
                solve_master_globally=True,
            )

            self.assertEqual(
                res.pyros_termination_condition,
                pyrosTerminationCondition.robust_optimal,
                msg=(
                    "Returned termination condition for solve with"
                    f"decision rule order {dr_order} is not return "
                    "robust_optimal."
                ),
            )


@unittest.skipUnless(scip_available, "Global NLP solver is not available.")
class testModelMultipleObjectives(unittest.TestCase):
    """
    This class contains tests for models with multiple
    Objective attributes.
    """

    def test_multiple_objs(self):
        """Test bypassing of global separation solve calls."""
        m = build_leyffer_two_cons()
        m.obj2 = Objective(expr=m.obj.expr / 2)

        # add block, with another objective
        m.b = Block()
        m.b.obj = Objective(expr=m.obj.expr / 2)

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('ipopt')
        global_subsolver = SolverFactory("scip")

        solve_kwargs = dict(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
                "decision_rule_order": 0,
            },
        )

        # check validation error raised due to multiple objectives
        with self.assertRaisesRegex(
            ValueError, r"Expected model with exactly 1 active objective.*has 3"
        ):
            pyros_solver.solve(**solve_kwargs)

        # check validation error raised due to multiple objectives
        m.b.obj.deactivate()
        with self.assertRaisesRegex(
            ValueError, r"Expected model with exactly 1 active objective.*has 2"
        ):
            pyros_solver.solve(**solve_kwargs)

        # now solve with only one active obj,
        # check successful termination
        m.obj2.deactivate()
        res = pyros_solver.solve(**solve_kwargs)
        self.assertIs(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_optimal
        )

        # check active objectives
        self.assertEqual(len(list(m.component_data_objects(Objective, active=True))), 1)
        self.assertTrue(m.obj.active)

        # swap to maximization objective.
        # and solve again
        m.obj_max = Objective(expr=-m.obj.expr, sense=pyo_max)
        m.obj.deactivate()
        max_obj_res = pyros_solver.solve(**solve_kwargs)

        # check active objectives
        self.assertEqual(len(list(m.component_data_objects(Objective, active=True))), 1)
        self.assertTrue(m.obj_max.active)

        self.assertTrue(
            math.isclose(
                res.final_objective_value,
                -max_obj_res.final_objective_value,
                abs_tol=2e-4,  # 2x the default robust feasibility tolerance
            ),
            msg=(
                f"Robust optimal objective value {res.final_objective_value} "
                "for problem with minimization objective not close to "
                f"negative of value {max_obj_res.final_objective_value} "
                "of equivalent maximization objective."
            ),
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, max_obj_res.worst_case_param_vals
        )
        assert_decision_rules_almost_equal(
            self, res.decision_rule, max_obj_res.decision_rule
        )


class TestAvoidUnitConsistencyChecks(unittest.TestCase):
    """
    Test cases for models with unit-laden model components.
    """

    @parameterized.expand([[True], [False]])
    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    @unittest.skipUnless(pint_available, "Package 'pint' is not available")
    def test_avoid_unit_consistency_checks(self, use_discrete):
        m = ConcreteModel()
        m.q = Param(initialize=0, mutable=True, units=units.s)
        m.x = Var(bounds=[-2, 2], units=units.m)
        m.z = Var(bounds=[-2, 2])
        m.y = Var(units=units.m**2)
        # notice: units/dimensions in the objective and constraint
        #         expressions are inconsistent
        m.eq = Constraint(expr=m.y == m.x + m.z + m.q)
        m.con = Constraint(expr=m.x >= m.q)
        m.obj = Objective(expr=m.x + m.z)

        ipopt = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")

        # separate tests for discrete and non-discrete
        # to ensure discrete separation is also covered
        uncertainty_set = (
            DiscreteScenarioSet([[0], [1]]) if use_discrete else BoxSet([[0, 1]])
        )
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x],
            second_stage_variables=[m.z],
            uncertain_params=[m.q],
            uncertainty_set=uncertainty_set,
            # choose nonstatic DR to cover DR polishing problem
            decision_rule_order=1,
            local_solver=ipopt,
            global_solver=ipopt,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
        )
        self.assertEqual(results.iterations, 2)
        self.assertAlmostEqual(results.final_objective_value, -1)
        self.assertAlmostEqual(m.x.value, 1)
        self.assertAlmostEqual(m.z.value, -2)
        # note: worst-case realization is q=0, so expect
        #       y = 1 + (-2) + 0 = -1
        #       due to the equality constraint
        self.assertAlmostEqual(m.y.value, -1)
        assert_component_to_float_map_almost_equal(
            self, results.worst_case_param_vals, ComponentMap(((m.q, 0),))
        )
        assert_decision_rules_almost_equal(
            self,
            results.decision_rule,
            PolynomialDecisionRule(
                recourse_var_order=(ComponentUID(m.z),),
                uncertain_param_order=(ComponentUID(m.q),),
                scalar_rules=(_ScalarDRPolynomial(1, {(): -2, (0,): 0}),),
            ),
        )


class TestSubsolverTiming(unittest.TestCase):
    """
    Tests to confirm that the PyROS subsolver timing routines
    work appropriately.
    """

    def simple_nlp_model(self):
        """
        Create simple NLP for the unit tests defined
        within this class
        """
        return build_leyffer_two_cons_two_params()

    @unittest.skipUnless(
        SolverFactory('appsi_ipopt').available(exception_flag=False),
        "Local NLP solver is not available.",
    )
    def test_pyros_appsi_ipopt(self):
        """
        Test PyROS usage with solver appsi ipopt
        works without exceptions.
        """
        m = self.simple_nlp_model()

        # Define the uncertainty set
        # we take the parameter `u2` to be 'fixed'
        ellipsoid = AxisAlignedEllipsoidalSet(center=[1.125, 1], half_lengths=[1, 0])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('appsi_ipopt')
        global_subsolver = SolverFactory("appsi_ipopt")

        # Call the PyROS solver
        # note: second-stage variable and uncertain params have units
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=ellipsoid,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus=ObjectiveType.worst_case,
            solve_master_globally=False,
            bypass_global_separation=True,
        )
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        self.assertFalse(
            math.isnan(results.time),
            msg=(
                "PyROS solve time is nan (expected otherwise since subsolver"
                "time estimates are made using TicTocTimer"
            ),
        )

    @unittest.skipUnless(
        SolverFactory('gams:ipopt').available(exception_flag=False),
        "Local NLP solver GAMS/IPOPT is not available.",
    )
    def test_pyros_gams_ipopt(self):
        """
        Test PyROS usage with solver GAMS ipopt
        works without exceptions.
        """
        m = self.simple_nlp_model()

        # Define the uncertainty set
        # we take the parameter `u2` to be 'fixed'
        ellipsoid = AxisAlignedEllipsoidalSet(center=[1.125, 1], half_lengths=[1, 0])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('gams:ipopt')
        global_subsolver = SolverFactory("gams:ipopt")

        # Call the PyROS solver
        # note: second-stage variable and uncertain params have units
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=ellipsoid,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            objective_focus=ObjectiveType.worst_case,
            solve_master_globally=False,
            bypass_global_separation=True,
        )
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_feasible,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        self.assertFalse(
            math.isnan(results.time),
            msg=(
                "PyROS solve time is nan (expected otherwise since subsolver"
                "time estimates are made using TicTocTimer"
            ),
        )

    @unittest.skipUnless(
        scip_available and scip_license_is_valid, "SCIP is not available and licensed."
    )
    def test_two_stg_mod_with_intersection_set(self):
        """
        Test two-stage model with `AxisAlignedEllipsoidalSet`
        as the uncertainty set.
        """
        m = self.simple_nlp_model()

        # construct the IntersectionSet
        ellipsoid = AxisAlignedEllipsoidalSet(center=[1.125, 1], half_lengths=[1, 0])
        bset = BoxSet(bounds=[[1, 2], [0.5, 1.5]])
        iset = IntersectionSet(ellipsoid, bset)

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("scip")
        global_subsolver = SolverFactory("scip")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=iset,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        # check successful termination
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.robust_optimal,
            msg="Did not identify robust optimal solution to problem instance.",
        )
        self.assertGreater(
            results.iterations,
            0,
            msg="Robust infeasible model terminated in 0 iterations (nominal case).",
        )


class TestLogOriginalModelStatistics(unittest.TestCase):
    """
    Test logging of model statistics (before preprocessing).
    """

    def test_log_model_statistics(self):
        m = ConcreteModel()
        m.q = Param(initialize=1, mutable=True)
        m.x1 = Var(bounds=[0, 10])
        m.x2 = Var(bounds=[0, 10])
        m.y = Var()
        m.c1 = Constraint(expr=(1, m.x1 + m.x2, 2))
        m.c2 = Constraint(expr=m.x1 * m.y <= 10)
        m.c3 = Constraint(expr=(m.q, m.x1 + m.y, m.q))

        # set up arguments to log function
        model_data = ModelData(
            original_model=m,
            timing=None,
            config=Bunch(
                progress_logger=logger,
                uncertainty_set=BoxSet([[1, 2]]),
                uncertain_params=[m.q],
            ),
        )
        user_var_partitioning = VariablePartitioning(
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            state_variables=[m.y],
        )

        expected_log_str = textwrap.dedent("""
            Model Statistics (before preprocessing):
              Number of variables : 3
                First-stage variables : 2
                Second-stage variables : 0
                State variables : 1
              Number of uncertain parameters : 1
              Number of constraints : 3
                Equality constraints : 1
                Inequality constraints : 2
            """)

        with LoggingIntercept(module=__name__, level=logging.DEBUG) as LOG:
            log_original_model_statistics(model_data, user_var_partitioning)

        log_str = LOG.getvalue()
        log_lines = log_str.splitlines()
        expected_log_lines = expected_log_str.splitlines()[1:]

        self.assertEqual(len(log_lines), len(expected_log_lines))
        for line, expected_line in zip(log_lines, expected_log_lines):
            self.assertEqual(line, expected_line)


class TestIterationLogRecord(unittest.TestCase):
    """
    Test the PyROS `IterationLogRecord` class.
    """

    def test_log_header(self):
        """Test method for logging iteration log table header."""
        ans = (
            "------------------------------------------------------------------------------\n"
            "Itn  Objective    1-Stg Shift  2-Stg Shift  #CViol  Max Viol     Wall Time (s)\n"
            "------------------------------------------------------------------------------\n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            IterationLogRecord.log_header(logger.info)

        self.assertEqual(
            LOG.getvalue(),
            ans,
            msg="Messages logged for iteration table header do not match expected result",
        )

    def test_log_standard_iter_record(self):
        """Test logging function for PyROS IterationLogRecord."""

        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=True,
            global_separation=False,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00  2.3457e-08   3.4568e-07   10      7.6543e-03   "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_log_iter_record_master_feasibility_failed(self):
        """
        Test iteration log record in event of master feasibility
        problem failure.
        """
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=True,
            global_separation=False,
            master_backup_solver=False,
            master_feasibility_success=False,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00  2.3457e-08*  3.4568e-07   10      7.6543e-03   "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_log_iter_record_polishing_failed(self):
        """Test iteration log record in event of polishing failure."""
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=False,
            all_sep_problems_solved=True,
            global_separation=False,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00  2.3457e-08   3.4568e-07*  10      7.6543e-03   "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_log_iter_record_global_separation(self):
        """
        Test iteration log record in event global separation performed.
        In this case, a 'g' should be appended to the max violation
        reported. Useful in the event neither local nor global separation
        was bypassed.
        """
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=True,
            global_separation=True,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00  2.3457e-08   3.4568e-07   10      7.6543e-03g  "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_iter_log_record_master_backup(self):
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=True,
            global_separation=False,
            master_backup_solver=True,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00^ 2.3457e-08   3.4568e-07   10      7.6543e-03   "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_iter_log_record_separation_backup(self):
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=True,
            global_separation=False,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=True,
            separation_backup_global_solver=False,
        )

        # backup solver for local separation only
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()
        self.assertEqual(
            "4     1.2346e+00  2.3457e-08   3.4568e-07   10^     7.6543e-03   "
            "21.200       \n",
            result,
            msg="Iteration log record message does not match expected result",
        )

        # backup solver for global separation only
        iter_record.separation_backup_global_solver = True
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result2 = LOG.getvalue()
        self.assertEqual(
            "4     1.2346e+00  2.3457e-08   3.4568e-07   10^     7.6543e-03   "
            "21.200       \n",
            result2,
            msg="Iteration log record message does not match expected result",
        )

        # backup solver for local and global separation
        iter_record.separation_backup_local_solver = False
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result3 = LOG.getvalue()
        self.assertEqual(
            "4     1.2346e+00  2.3457e-08   3.4568e-07   10^     7.6543e-03   "
            "21.200       \n",
            result3,
            msg="Iteration log record message does not match expected result",
        )

    def test_log_iter_record_not_all_sep_solved(self):
        """
        Test iteration log record in event not all separation problems
        were solved successfully. This may have occurred if the PyROS
        solver time limit was reached, or the user-provides subordinate
        optimizer(s) were unable to solve a separation subproblem
        to an acceptable level.
        A '+' should be appended to the number of second-stage
        inequality constraints found to be violated.
        """
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=False,
            global_separation=False,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00  2.3457e-08   3.4568e-07   10+     7.6543e-03   "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_log_iter_record_all_special(self):
        """
        Test iteration log record in event DR polishing and global
        separation failed.
        """
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=4,
            objective=1.234567,
            first_stage_var_shift=2.3456789e-8,
            second_stage_var_shift=3.456789e-7,
            dr_var_shift=1.234567e-7,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=False,
            all_sep_problems_solved=False,
            global_separation=True,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "4     1.2346e+00  2.3457e-08   3.4568e-07*  10+     7.6543e-03g  "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )

    def test_log_iter_record_attrs_none(self):
        """
        Test logging of iteration record in event some
        attributes are of value `None`. In this case, a '-'
        should be printed in lieu of a numerical value.
        Example where this occurs: the first iteration,
        in which there is no first-stage shift or DR shift.
        """
        # for some fields, we choose floats with more than four
        # decimal points to ensure rounding also matches
        iter_record = IterationLogRecord(
            iteration=0,
            objective=-1.234567,
            first_stage_var_shift=None,
            second_stage_var_shift=None,
            dr_var_shift=None,
            num_violated_cons=10,
            max_violation=7.654321e-3,
            elapsed_time=21.2,
            dr_polishing_success=True,
            all_sep_problems_solved=False,
            global_separation=True,
            master_backup_solver=False,
            master_feasibility_success=True,
            separation_backup_local_solver=False,
            separation_backup_global_solver=False,
        )

        # now check record logged as expected
        ans = (
            "0    -1.2346e+00  -            -            10+     7.6543e-03g  "
            "21.200       \n"
        )
        with LoggingIntercept(level=logging.INFO) as LOG:
            iter_record.log(logger.info)
        result = LOG.getvalue()

        self.assertEqual(
            ans,
            result,
            msg="Iteration log record message does not match expected result",
        )


class TestROSolveResults(unittest.TestCase):
    """
    Test PyROS solver results object.
    """

    def test_ro_solve_results_str(self):
        """
        Test string representation of RO solve results object.
        """
        res = ROSolveResults(
            config=SolverFactory("pyros").CONFIG(),
            iterations=4,
            final_objective_value=123.456789,
            time=300.34567,
            pyros_termination_condition=pyrosTerminationCondition.robust_optimal,
        )
        ans = (
            "Termination stats:\n"
            " Iterations            : 4\n"
            " Solve time (wall s)   : 300.346\n"
            " Final objective value : 1.2346e+02\n"
            " Termination condition : pyrosTerminationCondition.robust_optimal"
        )
        self.assertEqual(
            str(res),
            ans,
            msg=(
                "String representation of PyROS results object does not "
                "match expected value"
            ),
        )

    def test_ro_solve_results_str_attrs_none(self):
        """
        Test string representation of PyROS solve results in event
        one of the printed attributes is of value `None`.
        This may occur at instantiation or, for example,
        whenever the PyROS solver confirms robust infeasibility through
        coefficient matching.
        """
        res = ROSolveResults(
            config=SolverFactory("pyros").CONFIG(),
            iterations=0,
            final_objective_value=None,
            time=300.34567,
            pyros_termination_condition=pyrosTerminationCondition.robust_optimal,
        )
        ans = (
            "Termination stats:\n"
            " Iterations            : 0\n"
            " Solve time (wall s)   : 300.346\n"
            " Final objective value : None\n"
            " Termination condition : pyrosTerminationCondition.robust_optimal"
        )
        self.assertEqual(
            str(res),
            ans,
            msg=(
                "String representation of PyROS results object does not "
                "match expected value"
            ),
        )


class TestPyROSSolverLogIntros(unittest.TestCase):
    """
    Test logging of introductory information by PyROS solver.
    """

    def test_log_config_user_values_all_default(self):
        """
        Test that the method for logging the user-specified
        optional PyROS solver arguments logs nothing if
        there are no such arguments.
        """
        pyros_solver = SolverFactory("pyros")
        config = pyros_solver.CONFIG(
            dict(
                # mandatory arguments to PyROS solver.
                # by default, these should be excluded from the printout
                first_stage_variables=[],
                second_stage_variables=[],
                uncertain_params=[],
                uncertainty_set=BoxSet([[1, 2]]),
                local_solver=SimpleTestSolver(),
                global_solver=SimpleTestSolver(),
                # no optional arguments
            )
        )
        with LoggingIntercept(logger=logger, level=logging.INFO) as LOG:
            pyros_solver._log_config_user_values(
                logger=logger, config=config, level=logging.INFO
            )
        self.assertEqual(LOG.getvalue(), "")

    def test_log_config_user_values(self):
        """
        Test method for logging config user values.
        """
        pyros_solver = SolverFactory("pyros")
        config = pyros_solver.CONFIG(
            dict(
                # mandatory arguments to PyROS solver.
                # by default, these should be excluded from the printout
                first_stage_variables=[],
                second_stage_variables=[],
                uncertain_params=[],
                uncertainty_set=BoxSet([[1, 2]]),
                local_solver=SimpleTestSolver(),
                global_solver=SimpleTestSolver(),
                # optional arguments. these should be included
                decision_rule_order=1,
                objective_focus="worst_case",
            )
        )
        with LoggingIntercept(logger=logger, level=logging.INFO) as LOG:
            pyros_solver._log_config_user_values(
                logger=logger, config=config, level=logging.INFO
            )

        ans = (
            "User-provided solver options:\n"
            f" objective_focus={ObjectiveType.worst_case!r}\n"
            " decision_rule_order=1\n" + "-" * 78 + "\n"
        )
        logged_str = LOG.getvalue()
        self.assertEqual(
            logged_str,
            ans,
            msg=(
                "Logger output for PyROS solver config (default case) "
                "does not match expected result."
            ),
        )

    def test_log_config(self):
        """
        Test method for logging PyROS solver config dict.
        """
        pyros_solver = SolverFactory("pyros")
        config = pyros_solver.CONFIG(dict(nominal_uncertain_param_vals=[0.5]))
        with LoggingIntercept(logger=logger, level=logging.DEBUG) as LOG:
            pyros_solver._log_config(logger=logger, config=config, level=logging.DEBUG)

        ans = (
            "Full solver options:\n"
            " time_limit=None\n"
            " keepfiles=False\n"
            " tee=False\n"
            " load_solution=True\n"
            " symbolic_solver_labels=False\n"
            " objective_focus=<ObjectiveType.nominal: 2>\n"
            " nominal_uncertain_param_vals=[0.5]\n"
            " decision_rule_order=0\n"
            " solve_master_globally=False\n"
            " max_iter=-1\n"
            " robust_feasibility_tolerance=0.0001\n"
            " separation_priority_order={}\n"
            " progress_logger=<PreformattedLogger pyomo.contrib.pyros (INFO)>\n"
            " backup_local_solvers=[]\n"
            " backup_global_solvers=[]\n"
            " subproblem_file_directory=None\n"
            " subproblem_format_options={'bar': {'symbolic_solver_labels': True}}\n"
            " bypass_local_separation=False\n"
            " bypass_global_separation=False\n"
            " p_robustness={}\n" + "-" * 78 + "\n"
        )

        logged_str = LOG.getvalue()
        self.assertEqual(
            logged_str,
            ans,
            msg=(
                "Logger output for PyROS solver config (default case) "
                "does not match expected result."
            ),
        )

    def test_log_intro(self):
        """
        Test logging of PyROS solver introductory messages.
        """
        pyros_solver = SolverFactory("pyros")
        with capture_output(capture_fd=True) as OUT:
            with LoggingIntercept(level=logging.INFO) as LOG:
                pyros_solver._log_intro(logger=logger, level=logging.INFO)

        # ensure git repo commit check error messages suppressed
        err_msgs = OUT.getvalue()
        self.assertEqual(err_msgs, "")

        intro_msgs = LOG.getvalue()

        # last character should be newline; disregard it
        intro_msg_lines = intro_msgs.split("\n")[:-1]

        # check number of lines is as expected
        self.assertEqual(
            len(intro_msg_lines),
            15,
            msg=(
                "PyROS solver introductory message does not contain"
                "the expected number of lines."
            ),
        )

        # first and last lines of the introductory section
        self.assertEqual(intro_msg_lines[0], "=" * 78)
        self.assertEqual(intro_msg_lines[-1], "=" * 78)

        # check regex main text
        self.assertRegex(
            " ".join(intro_msg_lines[1:-1]),
            r"PyROS: The Pyomo Robust Optimization Solver, v.* \(CCSI2\) "
            r"projects\.",
        )

    def test_log_feedback_ref(self):
        """
        Test logging of PyROS solver guidance on providing feedback.
        """
        pyros_solver = SolverFactory("pyros")
        with LoggingIntercept(level=logging.INFO) as LOG:
            pyros_solver._log_feedback_guidance(logger=logger, level=logging.INFO)

        disclaimer_msgs = LOG.getvalue()

        # last character should be newline; disregard it
        disclaimer_msg_lines = disclaimer_msgs.split("\n")[:-1]

        # check number of lines is as expected
        self.assertEqual(
            len(disclaimer_msg_lines),
            3,
            msg=(
                "PyROS solver disclaimer message does not contain "
                "the expected number of lines."
            ),
        )

        # regex first line of disclaimer section
        # check last line of disclaimer section
        # check regex main text
        self.assertRegex(
            " ".join(disclaimer_msg_lines[0:-1]),
            r"Please provide feedback.*ticket at.*",
        )
        self.assertEqual(disclaimer_msg_lines[-1], "=" * 78)


class UnavailableSolver:
    def available(self, exception_flag=True):
        if exception_flag:
            raise ApplicationError(f"Solver {self.__class__} not available")
        return False

    def solve(self, model, *args, **kwargs):
        return SolverResults()


class TestPyROSUnavailableSubsolvers(unittest.TestCase):
    """
    Check that appropriate exceptions are raised if
    PyROS is invoked with unavailable subsolvers.
    """

    def test_pyros_unavailable_subsolver(self):
        """
        Test PyROS raises expected error message when
        unavailable subsolver is passed.
        """
        m = ConcreteModel()
        m.p = Param(range(3), initialize=0, mutable=True)
        m.z = Var([0, 1], initialize=0)
        m.con = Constraint(expr=m.z[0] + m.z[1] >= m.p[0])
        m.obj = Objective(expr=m.z[0] + m.z[1])

        pyros_solver = SolverFactory("pyros")

        exc_str = r".*Solver.*UnavailableSolver.*not available"
        with self.assertRaisesRegex(ValueError, exc_str):
            # note: ConfigDict interface raises ValueError
            #       once any exception is triggered,
            #       so we check for that instead of ApplicationError
            with LoggingIntercept(level=logging.ERROR) as LOG:
                pyros_solver.solve(
                    model=m,
                    first_stage_variables=[m.z[0]],
                    second_stage_variables=[m.z[1]],
                    uncertain_params=[m.p[0]],
                    uncertainty_set=BoxSet([[0, 1]]),
                    local_solver=SimpleTestSolver(),
                    global_solver=UnavailableSolver(),
                )

        error_msgs = LOG.getvalue()[:-1]
        self.assertRegex(
            error_msgs, r"Output of `available\(\)` method.*global solver.*"
        )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_unavailable_backup_subsolver(self):
        """
        Test PyROS raises expected error message when
        unavailable backup subsolver is passed.
        """
        m = ConcreteModel()
        m.p = Param(range(3), initialize=0, mutable=True)
        m.z = Var([0, 1], initialize=0)
        m.con = Constraint(expr=m.z[0] + m.z[1] >= m.p[0])
        m.obj = Objective(expr=m.z[0] + m.z[1])

        pyros_solver = SolverFactory("pyros")

        # note: ConfigDict interface raises ValueError
        #       once any exception is triggered,
        #       so we check for that instead of ApplicationError
        with LoggingIntercept(level=logging.WARNING) as LOG:
            pyros_solver.solve(
                model=m,
                first_stage_variables=[m.z[0]],
                second_stage_variables=[m.z[1]],
                uncertain_params=[m.p[0]],
                uncertainty_set=BoxSet([[0, 1]]),
                local_solver=SolverFactory("ipopt"),
                global_solver=SolverFactory("ipopt"),
                backup_global_solvers=[UnavailableSolver()],
                bypass_global_separation=True,
            )

        error_msgs = LOG.getvalue()[:-1]
        self.assertRegex(
            error_msgs,
            r"Output of `available\(\)` method.*backup global solver.*"
            r"Removing from list.*",
        )


class TestPyROSResolveKwargs(unittest.TestCase):
    """
    Test PyROS resolves kwargs as expected.
    """

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    @unittest.skipUnless(
        baron_license_is_valid, "Global NLP solver is not available and licensed."
    )
    def test_pyros_kwargs_with_overlap(self):
        """
        Test PyROS works as expected when there is overlap between
        keyword arguments passed explicitly and implicitly
        through `options`.
        """
        m = build_leyffer_two_cons_two_params()

        # Define the uncertainty set
        # we take the parameter `u2` to be 'fixed'
        ellipsoid = AxisAlignedEllipsoidalSet(center=[1.125, 1], half_lengths=[1, 0])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory('ipopt')
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1, m.x2],
            second_stage_variables=[],
            uncertain_params=[m.u1, m.u2],
            uncertainty_set=ellipsoid,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            bypass_local_separation=True,
            solve_master_globally=True,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": False,
                "max_iter": 1,
                "time_limit": 1000,
            },
        )

        # check termination status as expected
        self.assertEqual(
            results.pyros_termination_condition,
            pyrosTerminationCondition.max_iter,
            msg="Termination condition not as expected",
        )
        self.assertEqual(
            results.iterations, 1, msg="Number of iterations not as expected"
        )
        self.assertIsNone(results.worst_case_param_vals)
        self.assertIsNone(results.decision_rule)

        # check config resolved as expected
        config = results.config
        self.assertEqual(
            config.bypass_local_separation,
            True,
            msg="Resolved value of kwarg `bypass_local_separation` not as expected.",
        )
        self.assertEqual(
            config.solve_master_globally,
            True,
            msg="Resolved value of kwarg `solve_master_globally` not as expected.",
        )
        self.assertEqual(
            config.max_iter,
            1,
            msg="Resolved value of kwarg `max_iter` not as expected.",
        )
        self.assertEqual(
            config.objective_focus,
            ObjectiveType.worst_case,
            msg="Resolved value of kwarg `objective_focus` not as expected.",
        )
        self.assertEqual(
            config.time_limit,
            1e3,
            msg="Resolved value of kwarg `time_limit` not as expected.",
        )


class SimpleTestSolver:
    """
    Simple test solver class with no actual solve()
    functionality. Written to test unrelated aspects
    of PyROS functionality.
    """

    def available(self, exception_flag=False):
        """
        Check solver available.
        """
        return True

    def solve(self, model, **kwds):
        """
        Return SolverResults object with 'unknown' termination
        condition. Model remains unchanged.
        """
        res = SolverResults()
        res.solver.termination_condition = TerminationCondition.unknown

        return res


class TestPyROSSubproblemWriter(unittest.TestCase):
    """
    Test PyROS subproblem writers behave as expected when
    solution of a subproblem fails.
    """

    @unittest.skipUnless(baron_available, "BARON not available.")
    def test_pyros_write_master_problem(self):
        m = build_leyffer()

        with TempfileManager.new_context() as TMP:
            tmpdir = TMP.create_tempdir()
            res = SolverFactory("pyros").solve(
                model=m,
                first_stage_variables=[m.x1, m.x2],
                second_stage_variables=[],
                uncertain_params=[m.u],
                uncertainty_set=BoxSet([[1, 2]]),
                local_solver=SimpleTestSolver(),
                global_solver=SolverFactory("baron"),
                solve_master_globally=False,
                keepfiles=True,
                subproblem_file_directory=tmpdir,
                subproblem_format_options={
                    "bar": {},
                    "gams": {"symbolic_solver_labels": True},
                },
            )
            expected_subproblem_file = os.path.join(tmpdir, "box_unknown_master_0")
            format_files_exist_dict = {
                "bar": os.path.exists(f"{expected_subproblem_file}.bar"),
                "gams": os.path.exists(f"{expected_subproblem_file}.gams"),
            }

        self.assertTrue(format_files_exist_dict["bar"])
        self.assertTrue(format_files_exist_dict["gams"])
        self.assertEqual(res.iterations, 1)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.subsolver_error
        )
        self.assertIsNone(res.worst_case_param_vals)
        self.assertIsNone(res.decision_rule)

    @unittest.skipUnless(baron_available, "BARON not available.")
    def test_pyros_write_separation_problem(self):
        m = build_leyffer()
        subproblem_format_options = {
            "bar": {},
            "gams": {"symbolic_solver_labels": True},
        }

        with TempfileManager.new_context() as TMP:
            tmpdir = TMP.create_tempdir()
            expected_subproblem_filenames = [
                os.path.join(
                    tmpdir, f"box_unknown_separation_0_obj_separation_obj_0.{fmt}"
                )
                for fmt in subproblem_format_options.keys()
            ]

            res = SolverFactory("pyros").solve(
                model=m,
                first_stage_variables=[m.x1, m.x2],
                second_stage_variables=[],
                uncertain_params=[m.u],
                uncertainty_set=BoxSet([[1, 2]]),
                local_solver=SimpleTestSolver(),
                global_solver=SolverFactory("baron"),
                solve_master_globally=True,
                bypass_global_separation=True,
                keepfiles=True,
                subproblem_file_directory=tmpdir,
                subproblem_format_options=subproblem_format_options,
            )

            subproblem_files_created = {
                fname: os.path.exists(fname) for fname in expected_subproblem_filenames
            }

        for fname, file_created in subproblem_files_created.items():
            self.assertTrue(
                file_created, msg=f"Subproblem was not written to file {fname}."
            )
        self.assertEqual(res.iterations, 1)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.subsolver_error
        )
        self.assertIsNone(res.worst_case_param_vals)
        self.assertIsNone(res.decision_rule)


class ZeroDimensionalSet(UncertaintySet):
    @property
    def geometry(self):
        return Geometry.LINEAR

    @property
    def parameter_bounds(self):
        return []

    @property
    def dim(self):
        return 0

    @property
    def type(self):
        return "zero-d"

    def validate(self, config):
        pass

    def point_in_set(self, point):
        if list(point):
            raise ValueError
        return True

    def set_as_constraint(self, uncertain_params=None, block=None):
        block, params, cons, auxvars = _setup_standard_uncertainty_set_constraint_block(
            block=block,
            uncertain_param_vars=uncertain_params,
            num_auxiliary_vars=None,
            dim=0,
        )
        return UncertaintyQuantification(
            block=block,
            uncertain_param_vars=params,
            auxiliary_vars=auxvars,
            uncertainty_cons=list(cons.values()),
        )


class TestPyROSNoVarsParams(unittest.TestCase):
    """
    Test PyROS is capable of solving models without variables
    or uncertain parameters.
    """

    @unittest.skipUnless(ipopt_available, "IPOPT is not available")
    def test_pyros_trivial_block(self):
        """
        Test PyROS solver successfully operates on a model
        with no variables, constraints, or uncertain parameters.
        """
        mdl = ConcreteModel()
        mdl.obj = Objective(expr=0)

        # prepare solvers
        ipopt = SolverFactory("ipopt")
        pyros = SolverFactory("pyros")

        with LoggingIntercept(level=logging.WARNING) as LOG:
            res = pyros.solve(
                model=mdl,
                first_stage_variables=[],
                second_stage_variables=[],
                uncertain_params=[],
                uncertainty_set=ZeroDimensionalSet(),
                local_solver=ipopt,
                global_solver=ipopt,
                objective_focus="worst_case",
            )

        log_msg = LOG.getvalue()
        self.assertRegex(
            log_msg,
            "NOTE: No variables.*appear in the active model objective.*constraints",
        )
        # need 2 iterations to satisfy epigraph constraint
        # due to worst-case objective focus
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 0)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap()
        )
        assert_decision_rules_almost_equal(
            self, res.decision_rule, PolynomialDecisionRule((), (), ())
        )

    @parameterized.expand([[True], [False]])
    @unittest.skipUnless(ipopt_available, "IPOPT is not available")
    def test_pyros_only_state_vars(self, add_x_out_of_scope):
        """
        Test PyROS solver successfully operates on a model with
        no first-stage variables or second-stage variables in
        the problem scope.
        """
        mdl = ConcreteModel()
        mdl.q = Param(initialize=0.5, mutable=True)
        if add_x_out_of_scope:
            mdl.x = Var(bounds=[1, 2])
        mdl.y = Var(initialize=0.5)
        mdl.eq = Constraint(expr=mdl.y == mdl.q)
        mdl.obj = Objective(expr=mdl.y)

        # prepare solvers
        ipopt = SolverFactory("ipopt")
        pyros = SolverFactory("pyros")

        with LoggingIntercept(level=logging.WARNING) as LOG:
            res = pyros.solve(
                model=mdl,
                # note: if 'x' was declared, then it is out of scope,
                #       (not in active objective or constraints)
                #       so still no DOF variables in scope
                first_stage_variables=mdl.x if add_x_out_of_scope else [],
                second_stage_variables=[],
                uncertain_params=[mdl.q],
                uncertainty_set=BoxSet([[0, 1]]),
                local_solver=ipopt,
                global_solver=ipopt,
                objective_focus="worst_case",
            )

        log_msg = LOG.getvalue()
        self.assertRegex(
            log_msg, "NOTE: No user-provided first-stage variables or second-stage.*"
        )
        # need 2 iterations to satisfy epigraph constraint
        # due to worst-case objective focus
        self.assertEqual(res.iterations, 2)
        self.assertAlmostEqual(res.final_objective_value, 1)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((mdl.q, 1),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule((), (ComponentUID(mdl.q),), ()),
        )

    @parameterized.expand([[True], [False]])
    @unittest.skipUnless(ipopt_available, "IPOPT is not available")
    def test_pyros_no_vars(self, add_var_out_of_scope):
        """
        Test PyROS solver successfully operates on a model with
        no variables appearing in the active model objective
        or constraints.
        """
        mdl = ConcreteModel()
        mdl.q = Param(initialize=0.5, mutable=True)
        if add_var_out_of_scope:
            # note: if declared, does not appear in active
            #       objective/constraints, so out of scope
            mdl.x = Var(bounds=[1, mdl.q])
        mdl.obj = Objective(expr=mdl.q)

        # prepare solvers
        ipopt = SolverFactory("ipopt")
        pyros = SolverFactory("pyros")

        with LoggingIntercept(level=logging.WARNING) as LOG:
            res = pyros.solve(
                model=mdl,
                first_stage_variables=[],
                second_stage_variables=[],
                uncertain_params=[mdl.q],
                uncertainty_set=BoxSet([[0, 1]]),
                local_solver=ipopt,
                global_solver=ipopt,
            )

        log_msg = LOG.getvalue()
        self.assertRegex(
            log_msg,
            "NOTE: No variables.*appear in the active model objective.*constraints",
        )
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 0.5)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap(((mdl.q, 0.5),))
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule((), (ComponentUID(mdl.q),), ()),
        )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available")
    def test_pyros_no_uncertain_params(self):
        """
        Test PyROS successfully operates on a model with no uncertain
        parameters (zero-dimensional uncertainty set).
        """

        m = ConcreteModel()
        m.x = Var(bounds=(1, 2))
        m.z = Var(bounds=(1, 2))
        m.y = Var(bounds=(1, 2))
        m.obj = Objective(expr=m.x**2 + m.z**2 + m.y**2)

        ipopt = SolverFactory("ipopt")
        pyros = SolverFactory("pyros")

        res = pyros.solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=m.z,
            uncertain_params=[],
            uncertainty_set=ZeroDimensionalSet(),
            local_solver=ipopt,
            global_solver=ipopt,
            decision_rule_order=1,
        )

        # check results
        self.assertEqual(res.iterations, 1)
        self.assertAlmostEqual(res.final_objective_value, 3, places=6)
        self.assertAlmostEqual(m.x.value, 1)
        self.assertAlmostEqual(m.z.value, 1)
        self.assertAlmostEqual(m.y.value, 1)
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_feasible
        )
        assert_component_to_float_map_almost_equal(
            self, res.worst_case_param_vals, ComponentMap()
        )
        assert_decision_rules_almost_equal(
            self,
            res.decision_rule,
            PolynomialDecisionRule(
                (ComponentUID(m.z),), (), (_ScalarDRPolynomial(0, {(): 1}),)
            ),
        )


class TestPyROSSolverAdvancedValidation(unittest.TestCase):
    """
    Test PyROS solver validation routines result in
    expected normal or exceptional solver behavior
    depending on the arguments.
    """

    def build_simple_test_model(self):
        """
        Build simple valid test model.
        """
        return build_leyffer()

    def test_pyros_invalid_model_type(self):
        """
        Test PyROS fails if model is not of correct class.
        """
        mdl = self.build_simple_test_model()

        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()

        pyros = SolverFactory("pyros")

        exc_str = "Model should be of type.*but is of type.*"
        with self.assertRaisesRegex(TypeError, exc_str):
            pyros.solve(
                model=2,
                first_stage_variables=[mdl.x1],
                second_stage_variables=[mdl.x2],
                uncertain_params=[mdl.u],
                uncertainty_set=BoxSet([[1 / 4, 2]]),
                local_solver=local_solver,
                global_solver=global_solver,
            )

    def test_pyros_multiple_objectives(self):
        """
        Test PyROS raises exception if input model has multiple
        objectives.
        """
        mdl = self.build_simple_test_model()
        mdl.obj2 = Objective(expr=(mdl.x1 + mdl.x2))

        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()

        pyros = SolverFactory("pyros")

        exc_str = "Expected model with exactly 1 active.*but.*has 2"
        with self.assertRaisesRegex(ValueError, exc_str):
            pyros.solve(
                model=mdl,
                first_stage_variables=[mdl.x1],
                second_stage_variables=[mdl.x2],
                uncertain_params=[mdl.u],
                uncertainty_set=BoxSet([[1 / 4, 2]]),
                local_solver=local_solver,
                global_solver=global_solver,
            )

    def test_pyros_overlap_dof_vars(self):
        """
        Test PyROS solver raises exception raised if there are Vars
        passed as both first-stage and second-stage.
        """
        # build model
        mdl = self.build_simple_test_model()

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()

        # perform checks
        exc_str = (
            "Arguments `first_stage_variables` and `second_stage_variables` "
            "contain at least one common Var object."
        )
        with LoggingIntercept(level=logging.ERROR) as LOG:
            with self.assertRaisesRegex(ValueError, exc_str):
                pyros.solve(
                    model=mdl,
                    first_stage_variables=[mdl.x1],
                    second_stage_variables=[mdl.x1, mdl.x2],
                    uncertain_params=[mdl.u],
                    uncertainty_set=BoxSet([[1 / 4, 2]]),
                    local_solver=local_solver,
                    global_solver=global_solver,
                )

        # check logger output is as expected
        log_msgs = LOG.getvalue().split("\n")[:-1]
        self.assertEqual(
            len(log_msgs), 3, "Error message does not contain expected number of lines."
        )
        self.assertRegex(
            text=log_msgs[0],
            expected_regex=(
                "The following Vars were found in both `first_stage_variables`"
                "and `second_stage_variables`.*"
            ),
        )
        self.assertRegex(text=log_msgs[1], expected_regex=" 'x1'")
        self.assertRegex(
            text=log_msgs[2],
            expected_regex="Ensure no Vars are included in both arguments.",
        )

    @parameterized.expand([["first_stage", True], ["second_stage", False]])
    def test_pyros_overlap_uncertain_params_vars(self, stage_name, is_first_stage):
        """
        Test PyROS solver raises exception if there
        is overlap between `uncertain_params` and either
        `first_stage_variables` or `second_stage_variables`.
        """
        # build model
        mdl = self.build_simple_test_model()

        first_stage_vars = [mdl.x1, mdl.x2] if is_first_stage else []
        second_stage_vars = [mdl.x1, mdl.x2] if not is_first_stage else []

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()

        # perform checks
        exc_str = (
            f"Arguments `{stage_name}_variables` and `uncertain_params` "
            "contain at least one common Var object."
        )
        with LoggingIntercept(level=logging.ERROR) as LOG:
            mdl.x1.fix()  # uncertain params should be fixed
            with self.assertRaisesRegex(ValueError, exc_str):
                pyros.solve(
                    model=mdl,
                    first_stage_variables=first_stage_vars,
                    second_stage_variables=second_stage_vars,
                    uncertain_params=[mdl.x1],
                    uncertainty_set=BoxSet([[1 / 4, 2]]),
                    local_solver=local_solver,
                    global_solver=global_solver,
                )

        # check logger output is as expected
        log_msgs = LOG.getvalue().split("\n")[:-1]
        self.assertEqual(
            len(log_msgs), 3, "Error message does not contain expected number of lines."
        )
        self.assertRegex(
            text=log_msgs[0],
            expected_regex=(
                f"The following Vars were found in both `{stage_name}_variables`"
                "and `uncertain_params`.*"
            ),
        )
        self.assertRegex(text=log_msgs[1], expected_regex=" 'x1'")
        self.assertRegex(
            text=log_msgs[2],
            expected_regex="Ensure no Vars are included in both arguments.",
        )

    def test_pyros_vars_not_in_model(self):
        """
        Test PyROS appropriately raises exception if there are
        variables not included in active model objective
        or constraints which are not descended from model.
        """
        # set up model
        mdl = self.build_simple_test_model()
        mdl.name = "model1"
        mdl2 = self.build_simple_test_model()
        mdl2.name = "model2"

        # set up solvers
        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()
        pyros = SolverFactory("pyros")

        mdl.bad_con = Constraint(expr=mdl.x1 + mdl2.x2 >= 1)
        mdl2.x3 = Var(initialize=1)

        # now perform checks
        with LoggingIntercept(level=logging.ERROR) as LOG:
            exc_str = "Found Vars.*active.*" "not descended from.*model.*"
            with self.assertRaisesRegex(ValueError, exc_str):
                pyros.solve(
                    model=mdl,
                    first_stage_variables=[mdl.x1, mdl.x2],
                    second_stage_variables=[mdl2.x3],
                    uncertain_params=[mdl.u],
                    uncertainty_set=BoxSet([[1 / 4, 2]]),
                    local_solver=local_solver,
                    global_solver=global_solver,
                )

        log_msgs = LOG.getvalue().split("\n")
        invalid_vars_strs_list = log_msgs[1:-1]
        self.assertEqual(
            len(invalid_vars_strs_list),
            1,
            msg="Number of lines referencing name of invalid Vars not as expected.",
        )
        self.assertRegex(
            text=invalid_vars_strs_list[0], expected_regex=f"{mdl2.x2.name!r}"
        )

    def test_pyros_non_continuous_vars(self):
        """
        Test PyROS raises exception if model contains
        non-continuous variables.
        """
        # build model; make one variable discrete
        mdl = self.build_simple_test_model()
        mdl.x2.domain = NonNegativeIntegers
        mdl.name = "test_model"

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()

        # perform checks
        exc_str = "Model with name 'test_model' contains non-continuous Vars."
        with LoggingIntercept(level=logging.ERROR) as LOG:
            with self.assertRaisesRegex(ValueError, exc_str):
                pyros.solve(
                    model=mdl,
                    first_stage_variables=[mdl.x1],
                    second_stage_variables=[mdl.x2],
                    uncertain_params=[mdl.u],
                    uncertainty_set=BoxSet([[1 / 4, 2]]),
                    local_solver=local_solver,
                    global_solver=global_solver,
                )

        # check logger output is as expected
        log_msgs = LOG.getvalue().split("\n")[:-1]
        self.assertEqual(
            len(log_msgs), 3, "Error message does not contain expected number of lines."
        )
        self.assertRegex(
            text=log_msgs[0],
            expected_regex=(
                "The following Vars of model with name 'test_model' "
                "are non-continuous:"
            ),
        )
        self.assertRegex(text=log_msgs[1], expected_regex=" 'x2'")
        self.assertRegex(
            text=log_msgs[2],
            expected_regex=(
                "Ensure all model variables passed to " "PyROS solver are continuous."
            ),
        )

    def test_pyros_uncertainty_dimension_mismatch(self):
        """
        Test PyROS solver raises exception if uncertainty
        set dimension does not match the number
        of uncertain parameters.
        """
        # build model
        mdl = self.build_simple_test_model()

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SimpleTestSolver()
        global_solver = SimpleTestSolver()

        # perform checks
        exc_str = (
            r"Length of argument `uncertain_params` does not match dimension "
            r"of argument `uncertainty_set` \(1 != 2\)."
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            pyros.solve(
                model=mdl,
                first_stage_variables=[mdl.x1],
                second_stage_variables=[mdl.x2],
                uncertain_params=[mdl.u],
                uncertainty_set=BoxSet([[1 / 4, 2], [0, 1]]),
                local_solver=local_solver,
                global_solver=global_solver,
            )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_nominal_point_not_in_set(self):
        """
        Test PyROS raises exception if nominal point is not in the
        uncertainty set.

        NOTE: need executable solvers to solve set bounding problems
              for validity checks.
        """
        # build model
        mdl = self.build_simple_test_model()

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("ipopt")

        # perform checks
        exc_str = (
            r"Nominal uncertain parameter realization \[0\] "
            "is not a point in the uncertainty set.*"
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            pyros.solve(
                model=mdl,
                first_stage_variables=[mdl.x1],
                second_stage_variables=[mdl.x2],
                uncertain_params=[mdl.u],
                uncertainty_set=BoxSet([[1 / 4, 2]]),
                local_solver=local_solver,
                global_solver=global_solver,
                nominal_uncertain_param_vals=[0],
            )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_nominal_point_len_mismatch(self):
        """
        Test PyROS raises exception if there is mismatch between length
        of nominal uncertain parameter specification and number
        of uncertain parameters.
        """
        # build model
        mdl = self.build_simple_test_model()

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("ipopt")

        # perform checks
        exc_str = (
            r"Lengths of arguments `uncertain_params` "
            r"and `nominal_uncertain_param_vals` "
            r"do not match \(1 != 2\)."
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            pyros.solve(
                model=mdl,
                first_stage_variables=[mdl.x1],
                second_stage_variables=[mdl.x2],
                uncertain_params=[mdl.u],
                uncertainty_set=BoxSet([[1 / 4, 2]]),
                local_solver=local_solver,
                global_solver=global_solver,
                nominal_uncertain_param_vals=[0, 1],
            )

    @unittest.skipUnless(ipopt_available, "IPOPT is not available.")
    def test_pyros_invalid_bypass_separation(self):
        """
        Test PyROS raises exception if both local and
        global separation are set to be bypassed.
        """
        # build model
        mdl = self.build_simple_test_model()

        # prepare solvers
        pyros = SolverFactory("pyros")
        local_solver = SolverFactory("ipopt")
        global_solver = SolverFactory("ipopt")

        # perform checks
        exc_str = (
            r"Arguments `bypass_local_separation` and `bypass_global_separation` "
            r"cannot both be True."
        )
        with self.assertRaisesRegex(ValueError, exc_str):
            pyros.solve(
                model=mdl,
                first_stage_variables=[mdl.x1],
                second_stage_variables=[mdl.x2],
                uncertain_params=[mdl.u],
                uncertainty_set=BoxSet([[1 / 4, 2]]),
                local_solver=local_solver,
                global_solver=global_solver,
                bypass_local_separation=True,
                bypass_global_separation=True,
            )

    @unittest.skipUnless(ipopt_available, "IPOPT not available")
    def test_pyros_fixed_var_scope(self):
        """
        Test PyROS solver on an instance such that the outcome
        is clearly affected by whether a fixed variable
        is treated as a decision variable (as it should be)
        rather than a constant.
        """
        model = ConcreteModel()
        model.q = Param(initialize=1, mutable=True)
        model.x1 = Var(bounds=(0, 1), initialize=0)
        model.x2 = Var(bounds=(model.q, 1))
        model.x2.fix(1)
        model.obj = Objective(expr=model.x1 + model.x2)

        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")
        res = pyros_solver.solve(
            model=model,
            first_stage_variables=[model.x1],
            second_stage_variables=[],
            uncertain_params=[model.q],
            uncertainty_set=BoxSet([[1, 2]]),
            local_solver=ipopt_solver,
            global_solver=ipopt_solver,
        )

        # fixed variable is considered decision variable,
        # so the bounds must be honored
        # (or else this problem is trivially robust feasible)
        # infeasibility as uncertain lower bound may exceed upper bound
        self.assertEqual(
            res.pyros_termination_condition, pyrosTerminationCondition.robust_infeasible
        )
        self.assertEqual(res.iterations, 2)
        self.assertIsNone(res.worst_case_param_vals)
        self.assertIsNone(res.decision_rule)


@unittest.skipUnless(ipopt_available, "IPOPT not available.")
class TestResolveAndValidatePyROSInputs(unittest.TestCase):
    def test_validate_pyros_inputs_config_options(self):
        """
        Test config setup order of precedence is as expected.
        """
        model = build_leyffer_two_cons()
        box_set = BoxSet(bounds=[[0.25, 2]])
        solver = SimpleTestSolver()
        pyros_solver = SolverFactory("pyros")
        config, _ = pyros_solver._resolve_and_validate_pyros_args(
            model=model,
            first_stage_variables=[model.x1, model.x2],
            second_stage_variables=[],
            uncertain_params=model.u,
            uncertainty_set=box_set,
            local_solver=solver,
            global_solver=solver,
            decision_rule_order=1,
            bypass_local_separation=True,
            options=dict(solve_master_globally=True, bypass_local_separation=False),
        )
        self.assertEqual(config.first_stage_variables, [model.x1, model.x2])
        self.assertFalse(config.second_stage_variables)
        self.assertEqual(config.uncertain_params, [model.u])
        self.assertIs(config.uncertainty_set, box_set)
        self.assertIs(config.local_solver, solver)
        self.assertIs(config.global_solver, solver)
        self.assertEqual(config.decision_rule_order, 1)
        # was specified directly by keyword and indirectly
        # through 'options'. value specified directly should
        # take precedence
        self.assertTrue(config.bypass_local_separation)
        # was specified indirectly through "options"
        self.assertTrue(config.solve_master_globally)

    def test_validate_pyros_inputs_config(self):
        """
        Test PyROS solver input validation sets up the
        final config (options) as expected.
        """
        model = build_leyffer_two_cons()
        box_set = BoxSet(bounds=[[0.25, 2]])

        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")
        config, _ = pyros_solver._resolve_and_validate_pyros_args(
            model=model,
            first_stage_variables=[model.x1, model.x2],
            second_stage_variables=[],
            uncertain_params=model.u,
            uncertainty_set=box_set,
            local_solver=ipopt_solver,
            global_solver=ipopt_solver,
        )
        self.assertEqual(config.first_stage_variables, [model.x1, model.x2])
        self.assertFalse(config.second_stage_variables)
        self.assertEqual(config.uncertain_params, [model.u])
        self.assertIs(config.uncertainty_set, box_set)
        self.assertIs(config.local_solver, ipopt_solver)
        self.assertIs(config.global_solver, ipopt_solver)

    def test_validate_pyros_inputs_user_var_partitioning(self):
        """
        Test PyROS solver input validation sets up the user
        variable partitioning/scope as expected.
        """
        model = build_leyffer_two_cons()
        box_set = BoxSet([[0.25, 2]])
        # so we can check treatment of fixed variables
        # note: x3 does not appear in the objective
        model.x3.fix()
        # so we can check treatment of variables not in the
        # active objective or constraints
        model.x4 = Var()

        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")
        _, user_var_partitioning = pyros_solver._resolve_and_validate_pyros_args(
            model=model,
            first_stage_variables=[model.x1, model.x2],
            second_stage_variables=[],
            uncertain_params=model.u,
            uncertainty_set=box_set,
            local_solver=ipopt_solver,
            global_solver=ipopt_solver,
        )
        self.assertEqual(
            user_var_partitioning.first_stage_variables, [model.x1, model.x2]
        )
        self.assertFalse(user_var_partitioning.second_stage_variables)
        self.assertEqual(user_var_partitioning.state_variables, [model.x3])

    def test_validate_pyros_inputs_user_var_partitioning_obj_only(self):
        """
        Test PyROS solver input validation sets up the user
        variable partitioning/scope as expected.
        """
        model = build_leyffer_two_cons()
        # so we can check that variables in objective but not
        # constraints are in scope
        model.con1.deactivate()
        model.con2.deactivate()
        box_set = BoxSet([[0.25, 2]])

        ipopt_solver = SolverFactory("ipopt")
        pyros_solver = SolverFactory("pyros")
        _, user_var_partitioning = pyros_solver._resolve_and_validate_pyros_args(
            model=model,
            first_stage_variables=[model.x1, model.x2],
            second_stage_variables=[],
            uncertain_params=model.u,
            uncertainty_set=box_set,
            local_solver=ipopt_solver,
            global_solver=ipopt_solver,
        )
        self.assertEqual(
            user_var_partitioning.first_stage_variables, [model.x1, model.x2]
        )
        self.assertFalse(user_var_partitioning.second_stage_variables)
        self.assertFalse(user_var_partitioning.state_variables)


# @SolverFactory.register("subsolver_error__solver")
class SubsolverErrorSolver:
    """
    Solver that returns a bad termination condition
    to purposefully create an SP subsolver error.

    Parameters
    ----------
    sub_solver: SolverFactory
        The wrapped solver object
    all_fail: bool
        Set to true to always return a subsolver error.
        Otherwise, the solver checks `failed_flag` to see if it should behave normally or error.
        The solver sets `failed_flag=True` after returning an error, and subsequent solves
        should behave normally unless `failed_flag` is manually toggled off again.

    Attributes
    ----------
    failed_flag
    """

    def __init__(self, sub_solver, all_fail):
        self.sub_solver = sub_solver
        self.all_fail = all_fail

        self.failed_flag = False
        self.options = Bunch()

    def available(self, exception_flag=True):
        return True

    def license_is_valid(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        pass

    def solve(self, model, **kwargs):
        """
        'Solve' a model.

        Parameters
        ----------
        model : ConcreteModel
            Model of interest.

        Returns
        -------
        results : SolverResults
            Solver results.
        """

        # ensure only one active objective
        active_objs = [
            obj for obj in model.component_data_objects(Objective, active=True)
        ]
        assert len(active_objs) == 1

        # check if a separation problem is being solved
        # this is done by checking if there is a separation objective
        sp_check = hasattr(model, 'separation_obj_0')
        if sp_check:
            # check if the problem needs to fail
            if not self.failed_flag or self.all_fail:
                # set up results.solver
                results = SolverResults()

                results.solver.termination_condition = TerminationCondition.error
                results.solver.status = SolverStatus.error

                # record that a failure has been produced
                self.failed_flag = True

                return results

        # invoke subsolver
        results = self.sub_solver.solve(model, **kwargs)

        return results


@unittest.skipUnless(ipopt_available, "IPOPT is not available.")
@unittest.skipUnless(
    baron_available and baron_license_is_valid,
    "Global NLP solver is not available and licensed.",
)
class TestPyROSSubsolverErrorEfficiency(unittest.TestCase):
    """
    Test PyROS subsolver error efficiency for continuous and discrete uncertainty sets.
    """

    @parameterized.expand(
        [
            ("failed_but_recovered_local", 7, False),
            ("failed_and_terminated_local", 10, False),
            ("failed_and_terminated_global", 7, True),
        ]
    )
    def test_continuous_set_subsolver_error_recovery(
        self, name, sec_con_UB, test_global_error
    ):
        m = build_leyffer_two_cons()
        # the following constraint is unviolated/violated depending on the UB
        # if the constraint is unviolated, no other violations are found, and
        # PyROS should terminate with subsolver error.
        # if the constraint is violated, PyROS can continue to the next iteration
        # despite subsolver errors.
        m.sec_con = Constraint(expr=m.u * m.x1 <= sec_con_UB)
        m.sec_con.pprint()

        # Define the uncertainty set
        interval = BoxSet(bounds=[(0.25, 2)])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        # the error solver will cause the first separation problem to fail
        local_subsolver = SubsolverErrorSolver(
            sub_solver=SolverFactory('ipopt'), all_fail=False
        )
        if test_global_error:
            global_subsolver = SubsolverErrorSolver(
                sub_solver=SolverFactory('baron'), all_fail=False
            )
        else:
            global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        if 'recovered' in name:
            # check successful termination
            self.assertEqual(
                results.pyros_termination_condition,
                pyrosTerminationCondition.robust_optimal,
                msg="Did not identify robust optimal solution to problem instance.",
            )
        else:
            # check unsuccessful termination
            self.assertEqual(
                results.pyros_termination_condition,
                pyrosTerminationCondition.subsolver_error,
                msg="Did not report subsolver error to problem instance.",
            )

    @parameterized.expand(
        [("failed_but_recovered_local", 7), ("failed_and_terminated_local", 10)]
    )
    def test_discrete_set_subsolver_error_recovery(self, name, sec_con_UB):
        m = build_leyffer_two_cons()
        # the following constraint is unviolated/violated depending on the UB
        # if the constraint is unviolated, no other violations are found, and
        # PyROS should terminate with subsolver error.
        # if the constraint is violated, PyROS can continue to the next iteration
        # despite subsolver errors.
        m.sec_con = Constraint(expr=m.u * m.x1 <= sec_con_UB)

        # Define the uncertainty set
        discrete_set = DiscreteScenarioSet(scenarios=[[0.25], [1.125], [2]])

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        # the error solver will cause the first separation problem to fail
        local_subsolver = SubsolverErrorSolver(
            sub_solver=SolverFactory('ipopt'), all_fail=False
        )
        global_subsolver = SolverFactory("baron")

        # Call the PyROS solver
        results = pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=discrete_set,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        if 'recovered' in name:
            # check successful termination
            self.assertEqual(
                results.pyros_termination_condition,
                pyrosTerminationCondition.robust_optimal,
                msg="Did not identify robust optimal solution to problem instance.",
            )
        else:
            # check unsuccessful termination
            self.assertEqual(
                results.pyros_termination_condition,
                pyrosTerminationCondition.subsolver_error,
                msg="Did not report subsolver error to problem instance.",
            )


# @SolverFactory.register("slow_solver")
class SlowSolver:
    """
    Solver which sleeps for a specified time before solving.
    """

    def __init__(self, sleep_time, sub_solver):
        self.sleep_time = sleep_time
        self.sub_solver = sub_solver

        self.options = Bunch()

    def available(self, exception_flag=True):
        return True

    def license_is_valid(self):
        return True

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        pass

    def solve(self, model, **kwargs):
        """
        Sleep, then solve a model.

        Parameters
        ----------
        model : ConcreteModel
            Model of interest.

        Returns
        -------
        results : SolverResults
            Solver results.
        """

        # ensure only one active objective
        active_objs = [
            obj for obj in model.component_data_objects(Objective, active=True)
        ]
        assert len(active_objs) == 1

        # sleep for specified time
        time.sleep(self.sleep_time)

        print("I slept. Now, I will solve.")
        # invoke subsolver
        results = self.sub_solver.solve(model, **kwargs)

        return results


class CustomExactBoundsUncertaintySet(BoxSet):
    """
    A box set, modified such that the `parameter_bounds`
    attribute calculation involves globally solving the coordinate
    value bounding problems.
    """

    def __init__(self, bounds, sleep_time, cache):
        super().__init__(bounds)
        self.sleep_time = sleep_time
        self.cache = cache

    @property
    def parameter_bounds(self):
        """
        Solve bounding problems to calculate exact parameter bounds.
        """
        solver = SlowSolver(
            sub_solver=SolverFactory("ipopt"), sleep_time=self.sleep_time
        )
        bounds = self._compute_exact_parameter_bounds(solver=solver)

        if not self.cache:
            self._cache.clear()

        return bounds


@unittest.skipUnless(ipopt_available, "IPOPT is not available.")
class TestPyROSCacheUncertaintySetBounds(unittest.TestCase):
    """
    Test behavior of PyROS solver with respect to caching of
    an uncertainty set's exact coordinate value bounds.
    """

    def test_pyros_cache_creation(self):
        """
        Check that PyROS creates a cache for storing computed exact parameter bounds.
        """
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = CustomExactBoundsUncertaintySet(
            bounds=[(0.25, 2)], sleep_time=0, cache=True
        )

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("ipopt")
        global_subsolver = SolverFactory("ipopt")

        # check cache exists
        self.assertTrue(hasattr(interval, "_cache"))

        # Call the PyROS solver
        pyros_solver.solve(
            model=m,
            first_stage_variables=[m.x1],
            second_stage_variables=[m.x2],
            uncertain_params=[m.u],
            uncertainty_set=interval,
            local_solver=local_subsolver,
            global_solver=global_subsolver,
            options={
                "objective_focus": ObjectiveType.worst_case,
                "solve_master_globally": True,
            },
        )

        # check cache has been cleared after solve
        self.assertTrue(hasattr(interval, "_cache"))
        self.assertEqual(
            interval._cache, {}, msg="Did not clear uncertainty set cache after solve."
        )

    def test_pyros_cache_time(self):
        """
        Check that the PyROS solve time is improved when
        the uncertainty set's exact coordinate value bounds are cached.
        """
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval_cache = CustomExactBoundsUncertaintySet(
            bounds=[(0.25, 2)], sleep_time=0.1, cache=True
        )
        interval_no_cache = CustomExactBoundsUncertaintySet(
            bounds=[(0.25, 2)], sleep_time=0.1, cache=False
        )

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("ipopt")
        global_subsolver = SolverFactory("ipopt")

        # Pause the garbage collector so that a collection doesn't
        # impact the timing.
        with PauseGC():
            # Call the PyROS solver
            results_cache = pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.u],
                uncertainty_set=interval_cache,
                local_solver=local_subsolver,
                global_solver=global_subsolver,
                options={
                    "objective_focus": ObjectiveType.worst_case,
                    "solve_master_globally": True,
                },
            )

            results_no_cache = pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.u],
                uncertainty_set=interval_no_cache,
                local_solver=local_subsolver,
                global_solver=global_subsolver,
                options={
                    "objective_focus": ObjectiveType.worst_case,
                    "solve_master_globally": True,
                },
            )

        # caching should always result in less time,
        # as not caching reruns the slow solver multiple times
        self.assertGreater(results_no_cache.time, results_cache.time)

    def test_pyros_solve_assert_bounds_cache_empty(self):
        """
        Check that calling PyROS on an uncertainty set
        with a nonempty bounds cache results in an exception.
        """
        m = build_leyffer_two_cons()

        # Define the uncertainty set
        interval = CustomExactBoundsUncertaintySet(
            bounds=[(25, 200)], sleep_time=0, cache=True
        )
        self.assertAlmostEqual(interval.parameter_bounds[0][0], 25, places=2)
        self.assertAlmostEqual(interval.parameter_bounds[0][1], 200, places=2)

        # change set attributes, leading to outdated parameter bounds
        interval.bounds = [(0.25, 2)]
        self.assertAlmostEqual(interval.parameter_bounds[0][0], 25, places=2)
        self.assertAlmostEqual(interval.parameter_bounds[0][1], 200, places=2)

        # Instantiate the PyROS solver
        pyros_solver = SolverFactory("pyros")

        # Define subsolvers utilized in the algorithm
        local_subsolver = SolverFactory("ipopt")
        global_subsolver = SolverFactory("ipopt")

        # Solve with PyROS
        exc_str = (
            r"Nonempty cache for CustomExactBoundsUncertaintySet "
            r"exact parameter bounds."
        )
        with self.assertRaisesRegex(AssertionError, exc_str):
            pyros_solver.solve(
                model=m,
                first_stage_variables=[m.x1],
                second_stage_variables=[m.x2],
                uncertain_params=[m.u],
                uncertainty_set=interval,
                local_solver=local_subsolver,
                global_solver=global_subsolver,
                options={
                    "objective_focus": ObjectiveType.worst_case,
                    "solve_master_globally": True,
                },
            )

        self.assertAlmostEqual(interval._cache[0, minimize], 25, places=2)
        self.assertAlmostEqual(interval._cache[0, maximize], 200, places=2)

    def test_solve_cartesian_product_and_intersection_set_bounds_cache(self):
        """
        Test management of uncertainty set bounds caches
        is carried out as expected in the context of a PyROS solve.
        """
        # deterministic model
        m = ConcreteModel()
        m.q = Param(range(4), initialize=0, mutable=True)
        m.x = Var(initialize=0, bounds=(0, 100))
        m.obj = Objective(expr=m.x, sense=minimize)
        m.con = Constraint(expr=m.x >= sum(m.q.values()))

        # uncertainty set(s)
        poly_set = PolyhedralSet(
            # this is just the cube [-1, 1]^3
            lhs_coefficients_mat=np.vstack([np.eye(3), -np.eye(3)]),
            rhs_vec=[1] * 6,
        )
        # inclusion of PolyhedralSet means bounds caching takes place
        cpset = CartesianProductSet(BoxSet([[0, 1]]), poly_set)
        res1 = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=cpset,
            local_solver=SolverFactory("ipopt"),
            global_solver=SolverFactory("ipopt"),
            objective_focus="worst_case",
            solve_master_globally=True,
        )

        # check caches cleared
        self.assertEqual(cpset._cache, {})
        self.assertEqual(cpset._all_sets[0]._cache, {})
        self.assertEqual(cpset._all_sets[1]._cache, {})
        # check results: worst case objective is just sum of the
        #                uncertainty set upper bounds
        self.assertEqual(res1.iterations, 2)
        self.assertAlmostEqual(res1.final_objective_value, 4.0, places=6)
        self.assertAlmostEqual(m.x.value, 4.0, places=6)

        # expand the polyhedralset to the cube [-2, 2]^3
        poly_set.rhs_vec = [2] * 6
        # solve again. since caches cleared, PyROS should work normally
        res2 = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=cpset,
            local_solver=SolverFactory("ipopt"),
            global_solver=SolverFactory("ipopt"),
            objective_focus="worst_case",
            solve_master_globally=True,
        )
        # check caches cleared
        self.assertEqual(cpset._cache, {})
        self.assertEqual(cpset._all_sets[0]._cache, {})
        self.assertEqual(cpset._all_sets[1]._cache, {})
        # results have changed, since the polyhedral set was expanded
        self.assertEqual(res2.iterations, 2)
        self.assertAlmostEqual(res2.final_objective_value, 7.0, places=6)
        self.assertAlmostEqual(m.x.value, 7.0, places=6)

        # repeat above checks for intersection set
        # update poly_set
        poly_set = PolyhedralSet(
            # this is just the 4-cube [-1, 1]^4
            lhs_coefficients_mat=np.vstack([np.eye(4), -np.eye(4)]),
            rhs_vec=[2] * 8,
        )
        iset = IntersectionSet(
            CustomExactBoundsUncertaintySet(
                bounds=[[-3, 3]] * 4, sleep_time=0, cache=True
            ),
            poly_set,
        )
        res3 = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=iset,
            local_solver=SolverFactory("ipopt"),
            global_solver=SolverFactory("ipopt"),
            objective_focus="worst_case",
            solve_master_globally=True,
        )
        # check caches cleared
        self.assertEqual(iset._cache, {})
        self.assertEqual(iset._all_sets[0]._cache, {})
        self.assertEqual(iset._all_sets[1]._cache, {})
        # check results: worst case objective is just sum of the
        #                poly_set upper bounds
        self.assertEqual(res3.iterations, 2)
        self.assertAlmostEqual(res3.final_objective_value, 8.0, places=6)
        self.assertAlmostEqual(m.x.value, 8.0, places=6)

        # shrink the polyhedralset to the 4-cube [-1, 1]^4
        poly_set.rhs_vec = [1] * 8
        res4 = SolverFactory("pyros").solve(
            model=m,
            first_stage_variables=m.x,
            second_stage_variables=[],
            uncertain_params=m.q,
            uncertainty_set=iset,
            local_solver=SolverFactory("ipopt"),
            global_solver=SolverFactory("ipopt"),
            objective_focus="worst_case",
            solve_master_globally=True,
        )

        # check caches cleared
        self.assertEqual(iset._cache, {})
        self.assertEqual(iset._all_sets[0]._cache, {})
        self.assertEqual(iset._all_sets[1]._cache, {})
        # results have changed, since the polyhedral set was shrunk
        self.assertEqual(res4.iterations, 2)
        self.assertAlmostEqual(res4.final_objective_value, 4.0, places=6)
        self.assertAlmostEqual(m.x.value, 4.0, places=6)


if __name__ == "__main__":
    unittest.main()
