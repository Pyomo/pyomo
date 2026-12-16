# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import logging
import random
from itertools import product

from io import StringIO

from parameterized import parameterized

import pyomo.common.unittest as unittest
from pyomo.common.dependencies import scipy_available
from pyomo.common.log import LoggingIntercept
from pyomo.contrib.multistart.high_conf_stop import should_stop
from pyomo.contrib.multistart.multi import SamplingManager, SamplingMethod
from pyomo.contrib.multistart.reinit import Strategy, reinitialize_variables
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    Var,
    maximize,
    sin,
    value,
)
from pyomo.contrib.solver.common.factory import SolverFactory
from pyomo.contrib.solver.solvers.ipopt import Ipopt
from pyomo.contrib.solver.common.util import NoOptimalSolutionError
from pyomo.contrib.solver.common.results import TerminationCondition


@unittest.skipIf(not SolverFactory('ipopt').available(), "IPOPT not available")
class MultistartTests(unittest.TestCase):
    """
    Due to stochastic nature of the random restarts, these tests just
    demonstrate, that for a small sample, the test will not do worse than the
    standard solver. this is non-exhaustive due to the randomness. Hence all
    asserts are inequalities.
    """

    def test_as_good_as_standard(self):
        standard_model = build_model()
        SolverFactory('ipopt').solve(standard_model)
        standard_objective_value = value(
            next(standard_model.component_data_objects(Objective, active=True))
        )

        fresh_model = build_model()
        multistart_iterations = 10
        test_trials = 10
        for strategy, _ in product(Strategy, range(test_trials)):
            m2 = fresh_model.clone()
            SolverFactory('multistart').solve(
                m2, iterations=multistart_iterations, strategy=strategy
            )
            clone_objective_value = value(
                next(m2.component_data_objects(Objective, active=True))
            )
            self.assertGreaterEqual(
                clone_objective_value, standard_objective_value
            )  # assumes maximization

    def test_as_good_with_HCS_rule(self):
        """test that the high confidence stopping rule with very lenient
        parameters does no worse.
        """
        # initialize model with data
        m = build_model()

        # create ipopt solver
        SolverFactory('ipopt').solve(m)
        for i in range(5):
            m2 = build_model()
            SolverFactory('multistart').solve(
                m2,
                iterations=-1,
                strategy_options={'stopping_mass': 0.99, 'stopping_delta': 0.99},
            )
            m_objectives = m.component_data_objects(Objective, active=True)
            m_obj = next(m_objectives, None)
            m2_objectives = m2.component_data_objects(Objective, active=True)
            m2_obj = next(m2_objectives, None)
            # Assert that multistart solver does no worse than standard solver
            self.assertTrue((value(m2_obj.expr)) >= (value(m_obj.expr) - 0.001))
            del m2

    def test_missing_bounds(self):
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x)
        output = StringIO()
        # x has no upper bound, so no start can be sampled for it. Instead of
        # raising, reinitialization skips x with a warning and returns None,
        # and the solve finishes from x's current value.
        with LoggingIntercept(output, 'pyomo.contrib.multistart', logging.WARNING):
            SolverFactory('multistart').solve(m)
            self.assertIn(
                "Skipping reinitialization of unbounded "
                "variable x with bounds (0, None).",
                output.getvalue().strip(),
            )

    def test_var_value_None(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.obj = Objective(expr=m.x)
        SolverFactory('multistart').solve(m)

    def test_no_obj(self):
        m = ConcreteModel()
        m.x = Var()
        output = StringIO()
        with LoggingIntercept(output, 'pyomo.contrib.multistart', logging.WARNING):
            try:
                SolverFactory('multistart').solve(m)
            except:
                pass
            self.assertIn(
                "No objective found in the provided model. The solver will "
                "stop if it finds a feasible solution before completing "
                "the total number of iterations.",
                output.getvalue().strip(),
            )

    def test_model_infeasible(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.c = Constraint(expr=m.x >= 2)
        m.o = Objective(expr=m.x)

        with self.assertRaises(NoOptimalSolutionError):
            SolverFactory('multistart').solve(m, iterations=2)
        output = StringIO()
        with LoggingIntercept(output, 'pyomo.contrib.multistart', logging.WARNING):
            SolverFactory('multistart').solve(
                m,
                iterations=-1,
                strategy_options={'HCS_max_iterations': 3},
                raise_exception_on_nonoptimal_result=False,
            )
            self.assertIn(
                "High confidence stopping rule was unable to "
                "complete after 3 iterations.",
                output.getvalue().strip(),
            )

    def test_should_stop(self):
        soln = [0] * 149
        self.assertFalse(should_stop(soln, 0.5, 0.5, 0.001))
        soln += [0.001]
        self.assertTrue(should_stop(soln, 0.5, 0.5, 0.001))
        soln = [0] * 149 + [0.01]
        self.assertFalse(should_stop(soln, 0.5, 0.5, 0.001))
        soln = [0] * 149 + [-0.001]
        self.assertTrue(should_stop(soln, 0.5, 0.5, 0.001))

    def test_multiple_obj(self):
        m = ConcreteModel()
        m.x = Var()
        m.o = Objective(expr=m.x)
        m.o2 = Objective(expr=m.x)
        with self.assertRaisesRegex(RuntimeError, "multiple active objectives"):
            SolverFactory('multistart').solve(m)

    def test_model_not_modified(self):
        # The solver must not attach attributes to the user's model or objective
        m = build_model()
        m._vars_list = 'user attribute'
        SolverFactory('multistart').solve(m, iterations=2)
        self.assertEqual(m._vars_list, 'user attribute')
        self.assertFalse(hasattr(m.objtv, 'sign'))

    def test_HCS_requires_rand_strategy(self):
        m = build_model()
        output = StringIO()
        with LoggingIntercept(output, 'pyomo.contrib.multistart', logging.INFO):
            with self.assertRaisesRegex(ValueError, "requires rand strategy"):
                SolverFactory('multistart').solve(m, iterations=-1, strategy='midpoint')
        # The settings are checked before the initial solve
        self.assertNotIn("Running initial solve", output.getvalue())

    def test_unsupported_sampling_method(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.obj = Objective(expr=m.x)
        with self.assertRaises(ValueError):
            SolverFactory('multistart').solve(m, sampling_method="dummy")

    def test_unsupported_solver_type(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.obj = Objective(expr=m.x)
        bad_solver = {"solver": "dummy"}
        # The config domain rejects the value when it is set
        msg = "Unrecognized subsolver"
        # Provided during init
        with self.assertRaisesRegex(ValueError, msg):
            SolverFactory('multistart', subsolver=bad_solver)
        # Provided with config
        solver = SolverFactory('multistart')
        with self.assertRaisesRegex(ValueError, msg):
            solver.config.subsolver = bad_solver
        # Provided during solve
        with self.assertRaisesRegex(ValueError, msg):
            SolverFactory('multistart').solve(m, subsolver=bad_solver)

    def test_subsolver_from_string(self):
        # A solver name is turned into a solver object, and each multistart
        # solver gets its own default subsolver
        ms1 = SolverFactory('multistart')
        ms2 = SolverFactory('multistart', subsolver='ipopt')
        self.assertIsInstance(ms1.config.subsolver, Ipopt)
        self.assertIsInstance(ms2.config.subsolver, Ipopt)
        self.assertIsNot(ms1.config.subsolver, ms2.config.subsolver)
        self.assertEqual(ms1.available(), ms1.config.subsolver.available())

    def test_rng_matches_seed(self):
        # A random.Random generator gives the same starts as its seed
        res_seed = SolverFactory('multistart').solve(build_model(), seed=3)
        res_rng = SolverFactory('multistart').solve(build_model(), rng=random.Random(3))
        self.assertEqual(res_seed.feasible_iter_list, res_rng.feasible_iter_list)
        self.assertAlmostEqual(
            res_seed.incumbent_objective, res_rng.incumbent_objective
        )

    def test_solver_object_matches_solver_string(self):
        nlp_solver = Ipopt()
        solver_str = "ipopt"
        seed = 145

        fresh_model = build_model()

        m1 = fresh_model.clone()
        results_obj_obj = SolverFactory('multistart', subsolver=nlp_solver).solve(
            m1, seed=seed
        )
        m2 = fresh_model.clone()
        results_obj_str = SolverFactory('multistart', subsolver=solver_str).solve(
            m2, seed=seed
        )
        self.assertAlmostEqual(
            results_obj_obj.incumbent_objective, results_obj_str.incumbent_objective
        )

    @parameterized.expand(
        [m.value for m in SamplingMethod],
        name_func=lambda f, n, p: f"{f.__name__}_{p.args[0]}",
    )
    # skipIf must be inside expand to apply to the generated tests
    @unittest.skipIf(not scipy_available, "Scipy not available")
    def test_sampling_methods(self, method):
        # For the simple model, check all sampling methods converge
        m = build_model()
        res = SolverFactory("multistart").solve(m, sampling_method=method, seed=145)
        self.assertEqual(
            res.termination_condition, TerminationCondition.convergenceCriteriaSatisfied
        )

    @parameterized.expand(
        ["latin_hypercube", "sobol_sampling"],
        name_func=lambda f, n, p: f"{f.__name__}_{p.args[0]}",
    )
    @unittest.skipIf(not scipy_available, "Scipy not available")
    def test_sampled_starts_cover_all_strata(self, method):
        # Over n starts, each variable lands once in each 1/n of its range.
        # This holds only if every start is one point of one LHS/Sobol set.
        n = 8
        m = ConcreteModel()
        m.x = Var(range(3), bounds=(0, 1))
        var_list = list(m.x.values())
        config = SolverFactory('multistart').config
        sampler = SamplingManager(method, seed=0, n_points=n)
        starts = []
        for _ in range(n):
            reinitialize_variables(var_list, config, sampler)
            starts.append([v.value for v in var_list])
        for k in range(len(var_list)):
            self.assertEqual(len({int(s[k] * n) for s in starts}), n)

    def test_HCS_requires_uniform_sampling(self):
        # The stopping rule assumes independent random starts
        m = build_model()
        output = StringIO()
        with LoggingIntercept(output, 'pyomo.contrib.multistart', logging.INFO):
            with self.assertRaisesRegex(ValueError, "requires random_uniform"):
                SolverFactory('multistart').solve(
                    m, iterations=-1, sampling_method='latin_hypercube'
                )
        # The settings are checked before the initial solve
        self.assertNotIn("Running initial solve", output.getvalue())

    def test_break_on_solution_initial_solve(self):
        # A feasible initial solve is the first solution, so no other starts run
        m = build_model()
        res = SolverFactory('multistart').solve(m, break_on_solution=True, seed=1)
        self.assertEqual(res.feasible_iter_list, [0])
        self.assertEqual(
            res.incumbent_objective, res.feasible_solution_list[0].incumbent_objective
        )

    def test_max_time_limit(self):
        simple_model = build_model()
        output = StringIO()

        with LoggingIntercept(output, 'pyomo.contrib.multistart', logging.WARNING):
            res = SolverFactory('multistart').solve(
                simple_model,
                raise_exception_on_nonoptimal_result=False,
                time_limit=1e-6,
            )
            self.assertIn(
                "Time limit reached after 0 iterations.", output.getvalue().strip()
            )
            self.assertEqual(
                res.termination_condition, TerminationCondition.maxTimeLimit
            )


def build_model():
    """Simple non-convex model with many local minima"""
    model = ConcreteModel()
    model.x1 = Var(initialize=1, bounds=(0, 100))
    model.x2 = Var(initialize=5, bounds=(5, 6))
    model.x2.fix(5)
    model.objtv = Objective(expr=model.x1 * sin(model.x1), sense=maximize)
    return model


if __name__ == '__main__':
    unittest.main()
