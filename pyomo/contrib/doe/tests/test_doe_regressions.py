# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Regression tests for finite differences, parameter bounds, and result reporting."""

import gc
import json
import logging
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from pyomo.common.dependencies import numpy as np, numpy_available, scipy_available
from pyomo.common.log import LoggingIntercept
import pyomo.common.unittest as unittest
import pyomo.environ as pyo
from pyomo.contrib.doe import DesignOfExperiments
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition


class LinearExperiment:
    """Two identifiable parameters, including a negative nominal value."""

    def __init__(self, bounded=False):
        """Optionally place each nominal parameter at a declared bound."""
        self.bounded = bounded
        self.model = None

    def get_labeled_model(self):
        """Return the cached linear model with DoE labels and three outputs."""
        if self.model is not None:
            return self.model
        m = pyo.ConcreteModel()
        m.design = pyo.Var(initialize=2, bounds=(1, 3))
        m.theta = pyo.Var([0, 1], initialize={0: 3, 1: -4})
        m.theta.fix()
        if self.bounded:
            m.theta[0].setlb(3)
            m.theta[0].setub(6)
            m.theta[1].setlb(-8)
            m.theta[1].setub(-4)
        m.y = pyo.Var(initialize=0)
        m.z = pyo.Var(initialize=0)
        m.response_y = pyo.Constraint(expr=m.y == m.design * m.theta[0] + m.theta[1])
        m.response_z = pyo.Constraint(expr=m.z == m.theta[0] - 2 * m.theta[1])
        # Must be evaluated before the perturbed parameter is reset.
        m.expression_output = pyo.Expression(expr=m.theta[0] + 3 * m.theta[1])
        m.sigma = pyo.Param(initialize=1.5, mutable=True)
        m.experiment_inputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.experiment_inputs[m.design] = None
        m.unknown_parameters = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.unknown_parameters.update((v, pyo.value(v)) for v in m.theta.values())
        m.experiment_outputs = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        m.measurement_error = pyo.Suffix(direction=pyo.Suffix.LOCAL)
        for output, sigma in ((m.y, 0.5), (m.z, 2.0), (m.expression_output, 1.5)):
            m.experiment_outputs[output] = None
            m.measurement_error[output] = sigma
        self.model = m
        return m


class ExactLinearSolver:
    """Evaluate the linear response and record fixed-design solve inputs.

    This test double makes solve ordering and failure cleanup observable without
    relying on solver convergence or external binaries. It does not replace DoE
    calculations. Separate IPOPT tests check the same sensitivities and FIM
    against their analytical values using the actual model constraints.
    """

    def __init__(self, fail_on=None, raise_error=False):
        """Optionally fail on a one-based solve count, by status or exception."""
        self.calls = []
        self.bounds = []
        self.fail_on = fail_on
        self.raise_error = raise_error

    def solve(self, model, **kwds):
        """Record parameters and bounds, evaluate responses, and return status."""
        assert model.design.fixed
        assert all(v.fixed for v in model.theta.values())
        theta = [pyo.value(v) for v in model.theta.values()]
        self.calls.append(theta)
        self.bounds.append([v.bounds for v in model.theta.values()])
        model.y.set_value(pyo.value(model.design) * theta[0] + theta[1])
        model.z.set_value(theta[0] - 2 * theta[1])
        result = SolverResults()
        result.solver.status = SolverStatus.ok
        result.solver.termination_condition = TerminationCondition.optimal
        if len(self.calls) == self.fail_on:
            if self.raise_error:
                raise ValueError("test solver failure")
            result.solver.termination_condition = TerminationCondition.infeasible
        return result


def make_doe(formula="central", bounded=False, scaled=False, solver=None):
    """Construct a linear DoE using the requested formula, scaling, and solver."""
    return DesignOfExperiments(
        experiment=LinearExperiment(bounded),
        solver=solver if solver is not None else ExactLinearSolver(),
        fd_formula=formula,
        step=0.01,
        scale_nominal_param_value=scaled,
        objective_option="zero",
    )


@unittest.skipIf(not (numpy_available and scipy_available), "Requires numpy and scipy")
class TestDoEFiniteDifferenceAndReporting(unittest.TestCase):
    """Check analytical sensitivities, bound cleanup, and serialized results."""

    def test_sequential_formulas(self):
        """Check nominal-first solve order and analytical sensitivities for each formula."""
        expected_calls = {
            "central": [[3, -4], [3.03, -4], [2.97, -4], [3, -4.04], [3, -3.96]],
            "forward": [[3, -4], [3.03, -4], [3, -4.04]],
            "backward": [[3, -4], [2.97, -4], [3, -3.96]],
        }
        for formula in expected_calls:
            for scaled in (False, True):
                with self.subTest(formula=formula, scaled=scaled):
                    doe = make_doe(formula, scaled=scaled)
                    fim = doe.compute_FIM()
                    jac = np.array([[2.0, 1.0], [1.0, -2.0], [1.0, 3.0]])
                    if scaled:
                        jac *= [3, -4]
                    np.testing.assert_allclose(
                        doe.solver.calls, expected_calls[formula]
                    )
                    np.testing.assert_allclose(doe.seq_jac, jac)
                    np.testing.assert_allclose(
                        fim, jac.T @ np.diag([4, 0.25, 1 / 1.5**2]) @ jac
                    )
                    np.testing.assert_allclose(
                        [pyo.value(v) for v in doe.compute_FIM_model.theta.values()],
                        [3, -4],
                    )

    @unittest.skipIf(not pyo.SolverFactory("ipopt").available(), "Requires ipopt")
    def test_sequential_formulas_with_ipopt(self):
        """Validate all formulas against analytical derivatives using real solves."""
        for formula in ("central", "forward", "backward"):
            for scaled in (False, True):
                for bounded in (False, True):
                    with self.subTest(formula=formula, scaled=scaled, bounded=bounded):
                        doe = make_doe(
                            formula,
                            bounded=bounded,
                            scaled=scaled,
                            solver=pyo.SolverFactory("ipopt"),
                        )
                        fim = doe.compute_FIM()
                        # Rows differentiate y, z, and the Expression output;
                        # columns correspond to theta[0] and theta[1].
                        expected_jac = np.array([[2.0, 1.0], [1.0, -2.0], [1.0, 3.0]])
                        if scaled:
                            expected_jac *= [3, -4]
                        expected_fim = (
                            expected_jac.T
                            @ np.diag([4.0, 0.25, 1 / 1.5**2])
                            @ expected_jac
                        )
                        np.testing.assert_allclose(
                            doe.seq_jac, expected_jac, rtol=1e-7, atol=1e-9
                        )
                        np.testing.assert_allclose(
                            fim, expected_fim, rtol=1e-7, atol=1e-9
                        )
                        if bounded:
                            self.assertEqual(
                                doe.compute_FIM_model.theta[0].bounds, (3, 6)
                            )
                            self.assertEqual(
                                doe.compute_FIM_model.theta[1].bounds, (-8, -4)
                            )

    def test_bounds_sequential_and_simultaneous(self):
        """Check bound widening, warnings, and restoration in both DoE paths."""
        for formula in ("central", "forward", "backward"):
            for simultaneous in (False, True):
                with self.subTest(formula=formula, simultaneous=simultaneous):
                    doe = make_doe(formula, bounded=True)
                    output = StringIO()
                    with LoggingIntercept(output, "pyomo", logging.WARNING):
                        if simultaneous:
                            doe.create_doe_model()
                        else:
                            fim = doe.compute_FIM()
                    # Forward perturbations move both signed parameters inward.
                    warning_count = 0 if formula == "forward" else 2
                    self.assertEqual(
                        output.getvalue().count("Widening the bounds"), warning_count
                    )
                    self.assertNotIn("W1002", output.getvalue())
                    for values, bounds in zip(doe.solver.calls, doe.solver.bounds):
                        for value, (lb, ub) in zip(values, bounds):
                            self.assertGreaterEqual(value, lb)
                            self.assertLessEqual(value, ub)
                    if simultaneous:
                        for block in doe.model.scenario_blocks.values():
                            for param in block.theta.values():
                                self.assertGreaterEqual(pyo.value(param), param.lb)
                                self.assertLessEqual(pyo.value(param), param.ub)
                    else:
                        self.assertEqual(doe.compute_FIM_model.theta[0].bounds, (3, 6))
                        self.assertEqual(
                            doe.compute_FIM_model.theta[1].bounds, (-8, -4)
                        )
                        np.testing.assert_allclose(fim, make_doe(formula).compute_FIM())
                    # The experiment's source model is not mutated.
                    source = doe.experiment.get_labeled_model()
                    self.assertEqual(source.theta[0].bounds, (3, 6))

    def test_bounds_warning_message(self):
        """Name each widened parameter with its perturbed range and new bounds."""
        template = (
            "Finite difference perturbation of unknown parameter '{name}' "
            "(perturbed range [{lo}, {hi}]) falls outside its declared bounds "
            "({lb}, {ub}). Widening the bounds to ({new_lb}, {new_ub}) for the "
            "finite difference computation. The unknown parameters are fixed "
            "during these solves, so this does not change the computed "
            "sensitivities or FIM.\n"
        )
        for simultaneous, prefix in ((False, ""), (True, "base_model.")):
            with self.subTest(simultaneous=simultaneous):
                # A step of 0.25 keeps every perturbed value exactly representable.
                doe = DesignOfExperiments(
                    experiment=LinearExperiment(bounded=True),
                    solver=ExactLinearSolver(),
                    fd_formula="central",
                    step=0.25,
                    objective_option="zero",
                )
                output = StringIO()
                with LoggingIntercept(output, "pyomo", logging.WARNING):
                    if simultaneous:
                        doe.create_doe_model()
                    else:
                        doe.compute_FIM()
                # theta[0] = 3 in (3, 6) is perturbed below its lower bound;
                # theta[1] = -4 in (-8, -4) is perturbed above its upper bound.
                self.assertEqual(
                    output.getvalue(),
                    template.format(
                        name=prefix + "theta[0]",
                        lo=2.25,
                        hi=3.75,
                        lb=3,
                        ub=6,
                        new_lb=2.25,
                        new_ub=6,
                    )
                    + template.format(
                        name=prefix + "theta[1]",
                        lo=-5.0,
                        hi=-3.0,
                        lb=-8,
                        ub=-4,
                        new_lb=-8,
                        new_ub=-3.0,
                    ),
                )

    def test_one_sided_and_interior_bounds(self):
        """Keep all solved perturbations inside adjusted bounds without changing the source."""
        bound_cases = (
            ((None, 3), (-4, None)),
            ((3, None), (None, -4)),
            ((None, None), (None, None)),
            ((0, 6), (-8, 0)),
            ((3, 3), (-4, -4)),
        )
        for formula in ("central", "forward", "backward"):
            for bounds in bound_cases:
                for simultaneous in (False, True):
                    with self.subTest(
                        formula=formula, bounds=bounds, simultaneous=simultaneous
                    ):
                        doe = make_doe(formula)
                        source = doe.experiment.get_labeled_model()
                        for param, (lb, ub) in zip(source.theta.values(), bounds):
                            param.setlb(lb)
                            param.setub(ub)
                        output = StringIO()
                        with LoggingIntercept(output, "pyomo", logging.WARNING):
                            if simultaneous:
                                doe.create_doe_model()
                            else:
                                doe.compute_FIM()
                        self.assertNotIn("W1002", output.getvalue())
                        for values, solve_bounds in zip(
                            doe.solver.calls, doe.solver.bounds
                        ):
                            for value, (lb, ub) in zip(values, solve_bounds):
                                if lb is not None:
                                    self.assertGreaterEqual(value, lb)
                                if ub is not None:
                                    self.assertLessEqual(value, ub)
                        self.assertEqual(
                            tuple(v.bounds for v in source.theta.values()), bounds
                        )
                        if not simultaneous:
                            self.assertEqual(
                                tuple(
                                    v.bounds
                                    for v in doe.compute_FIM_model.theta.values()
                                ),
                                bounds,
                            )

    def test_sequential_preserves_bound_expressions(self):
        """Preserve mutable bound expressions when restoring sequential bounds."""
        doe = make_doe()
        model = doe.experiment.get_labeled_model()
        model.lower = pyo.Param(initialize=3, mutable=True)
        model.theta[0].setlb(model.lower)
        doe.compute_FIM(model=model)
        self.assertIs(model.theta[0].lower, model.lower)
        model.lower.set_value(2)
        self.assertEqual(model.theta[0].lb, 2)

    def test_sequential_failure_restores_parameters_and_bounds(self):
        """Restore nominal parameters and bounds after failed or interrupted solves."""
        for formula in ("central", "forward", "backward"):
            for fail_on in (1, 2):
                for raise_error in (False, True):
                    with self.subTest(
                        formula=formula, fail_on=fail_on, raise_error=raise_error
                    ):
                        solver = ExactLinearSolver(fail_on, raise_error)
                        doe = make_doe(formula, bounded=True, solver=solver)
                        with self.assertRaisesRegex(RuntimeError, "nominal|scenario"):
                            doe.compute_FIM()
                        model = doe.compute_FIM_model
                        np.testing.assert_allclose(
                            [pyo.value(v) for v in model.theta.values()], [3, -4]
                        )
                        self.assertEqual(model.theta[0].bounds, (3, 6))
                        self.assertEqual(model.theta[1].bounds, (-8, -4))
                        self.assertTrue(all(v.fixed for v in model.theta.values()))

    def test_measurement_errors_flat_and_scenario_models(self):
        """Return suffix values for both supported model structures."""
        doe = make_doe()
        model = doe.experiment.get_labeled_model()
        model.measurement_error[model.expression_output] = model.sigma
        self.assertEqual(doe.get_measurement_error_values(model), [0.5, 2.0, 1.5])
        doe.model.scenario_blocks = pyo.Block([0])
        doe.model.scenario_blocks[0].transfer_attributes_from(model.clone())
        self.assertEqual(doe.get_measurement_error_values(), [0.5, 2.0, 1.5])

    @unittest.skipIf(not pyo.SolverFactory("ipopt").available(), "Requires ipopt")
    def test_results_file_path_and_string(self):
        """Write valid JSON with correct measurement errors through Path and string inputs."""
        with TemporaryDirectory() as directory:
            for path_type in (Path, str):
                with self.subTest(path_type=path_type):
                    filename = path_type(Path(directory) / "results.json")
                    doe = make_doe(solver=pyo.SolverFactory("ipopt"))
                    doe.run_doe(results_file=filename)
                    with open(filename) as stream:
                        results = json.load(stream)
                    self.assertEqual(results["Measurement Error"], [0.5, 2.0, 1.5])
                    self.assertEqual(results["FIM"], doe.results["FIM"])
                    self.assertEqual(results["Termination Condition"], "optimal")


@unittest.skipIf(not (numpy_available and scipy_available), "Requires numpy and scipy")
class TestDoEAssemblyInitialization(unittest.TestCase):
    """Check assembled starting values without an extra initialization solve."""

    def test_solved_scenario_initialization(self):
        """Respect explicit arrays and derive defaults for every FD/storage mode."""
        prior = np.array([[2.0, 0.25], [0.25, 1.0]])
        supplied_jac = np.array([[3.0, 2.0], [2.0, 1.0], [-1.0, 4.0]])
        supplied_fim = np.array([[8.0, 1.0], [1.0, 7.0]])
        for formula in ("central", "forward", "backward"):
            for scaled in (False, True):
                for lower in (False, True):
                    for supplied in ("neither", "jac", "fim", "both"):
                        with self.subTest(
                            formula=formula,
                            scaled=scaled,
                            lower=lower,
                            supplied=supplied,
                        ):
                            solver = ExactLinearSolver()
                            jac_initial = (
                                supplied_jac.copy()
                                if supplied in ("jac", "both")
                                else None
                            )
                            fim_initial = (
                                supplied_fim.copy()
                                if supplied in ("fim", "both")
                                else None
                            )
                            doe = DesignOfExperiments(
                                experiment=LinearExperiment(),
                                solver=solver,
                                objective_option="trace",
                                fd_formula=formula,
                                step=0.01,
                                scale_nominal_param_value=scaled,
                                scale_constant_value=2.0,
                                prior_FIM=prior,
                                jac_initial=jac_initial,
                                fim_initial=fim_initial,
                                _only_compute_fim_lower=lower,
                            )
                            doe.create_doe_model()
                            model = doe.model
                            expected_jac = (
                                np.array([[2.0, 1.0], [1.0, -2.0], [1.0, 3.0]]) * 2.0
                            )
                            if scaled:
                                expected_jac *= [3.0, -4.0]
                            if jac_initial is not None:
                                expected_jac = supplied_jac
                            expected_fim = (
                                expected_jac.T
                                @ np.diag([4.0, 0.25, 1 / 1.5**2])
                                @ expected_jac
                                + prior
                            )
                            if fim_initial is not None:
                                expected_fim = supplied_fim
                            jac = np.array(
                                [
                                    [
                                        pyo.value(model.sensitivity_jacobian[n, p])
                                        for p in model.parameter_names
                                    ]
                                    for n in model.output_names
                                ]
                            )
                            np.testing.assert_allclose(jac, expected_jac)
                            np.testing.assert_allclose(
                                doe._get_fim_numpy(model), expected_fim
                            )
                            np.testing.assert_allclose(doe.jac_initial, expected_jac)
                            np.testing.assert_allclose(doe.fim_initial, expected_fim)
                            self.assertEqual(
                                len(solver.calls), 5 if formula == "central" else 3
                            )
                            for block in model.scenario_blocks.values():
                                self.assertAlmostEqual(
                                    pyo.value(block.response_y.body), 0.0
                                )
                                self.assertAlmostEqual(
                                    pyo.value(block.response_z.body), 0.0
                                )
                            for p in model.sensitivity_jacobian.values():
                                self.assertFalse(p.fixed)
                            for i, p in enumerate(model.parameter_names):
                                for j, q in enumerate(model.parameter_names):
                                    self.assertEqual(
                                        model.fim[p, q].fixed, lower and i < j
                                    )
                                    if lower and i < j:
                                        self.assertEqual(
                                            pyo.value(model.fim[p, q]), 0.0
                                        )
                            if jac_initial is None:
                                for con in model.jacobian_constraint.values():
                                    self.assertAlmostEqual(
                                        pyo.value(con.body), 0.0, places=9
                                    )
                            if fim_initial is None:
                                for con in model.fim_constraint.values():
                                    self.assertAlmostEqual(
                                        pyo.value(con.body), 0.0, places=9
                                    )
                            L = np.array(
                                [
                                    [
                                        pyo.value(model.L[p, q])
                                        for q in model.parameter_names
                                    ]
                                    for p in model.parameter_names
                                ]
                            )
                            np.testing.assert_allclose(L @ L.T, expected_fim)

    @unittest.skipIf(not pyo.SolverFactory("ipopt").available(), "Requires ipopt")
    def test_real_solver_assembly_residuals(self):
        """Verify default assembly equations directly after real scenario solves."""
        for formula in ("central", "forward", "backward"):
            with self.subTest(formula=formula):
                doe = make_doe(formula, solver=pyo.SolverFactory("ipopt"))
                doe.create_doe_model()
                for constraints in (
                    doe.model.jacobian_constraint,
                    doe.model.fim_constraint,
                ):
                    for constraint in constraints.values():
                        self.assertAlmostEqual(
                            pyo.value(constraint.body), 0.0, places=8
                        )

    def test_scenario_metadata_survives_garbage_collection(self):
        """Retain parameter identities after the temporary base model is deleted."""

        class CollectingDoE(DesignOfExperiments):
            """Collect temporary models before the assembly constraints are built."""

            def _generate_scenario_blocks(self, model=None):
                """Generate real scenario blocks, then force garbage collection."""
                super()._generate_scenario_blocks(model)
                gc.collect()

        doe = CollectingDoE(
            experiment=LinearExperiment(),
            solver=ExactLinearSolver(),
            objective_option="zero",
        )
        doe.create_doe_model()
        for parameter in doe.model.parameter_scenarios.values():
            self.assertIs(parameter.model(), doe.model)
            self.assertIn(parameter, doe.model.scenario_blocks[0].unknown_parameters)

    def test_default_initialization_rebuilds_from_changed_design(self):
        """Do not treat automatically derived arrays as explicit user guesses."""
        doe = make_doe()
        doe.create_doe_model()
        first = doe._get_fim_numpy(doe.model).copy()
        doe.experiment.get_labeled_model().design.set_value(3.0)
        model = pyo.ConcreteModel()
        doe.create_doe_model(model=model)
        expected_jac = np.array([[3.0, 1.0], [1.0, -2.0], [1.0, 3.0]])
        np.testing.assert_allclose(doe.jac_initial, expected_jac)
        expected_fim = expected_jac.T @ np.diag([4.0, 0.25, 1 / 1.5**2]) @ expected_jac
        np.testing.assert_allclose(doe._get_fim_numpy(model), expected_fim)
        self.assertFalse(np.allclose(first, expected_fim))
