# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import contextlib
import logging
import subprocess
import sys

import pyomo.common.unittest as unittest
import pyomo.environ as pyo

from pyomo.common.log import LoggingIntercept
from pyomo.common.tee import capture_output
from pyomo.contrib.appsi.solvers.highs import Highs
from pyomo.contrib.appsi.base import TerminationCondition

from pyomo.contrib.solver.tests.solvers import instances

opt = Highs()
if not opt.available():
    raise unittest.SkipTest


class NoWarningOrErrorTestCase(unittest.TestCase):
    """Fail a test that logs a warning or an error, or whose output (also
    what HiGHS prints) has a line starting with "WARNING:" or "ERROR:".

    Messages a test captures itself (e.g. with LoggingIntercept) are not
    checked.
    """

    def setUp(self):
        stack = contextlib.ExitStack()
        log = stack.enter_context(LoggingIntercept(level=logging.WARNING))
        out = stack.enter_context(capture_output(capture_fd=True))

        def check():
            stack.close()
            self.assertEqual(log.getvalue(), "")
            self.assertNotRegex(out.getvalue(), "(?m)^(WARNING|ERROR):")

        self.addCleanup(check)


class TestBugs(NoWarningOrErrorTestCase):
    def test_mutable_params_with_remove_cons(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(-10, 10))
        m.y = pyo.Var()

        m.p1 = pyo.Param(mutable=True)
        m.p2 = pyo.Param(mutable=True)

        m.obj = pyo.Objective(expr=m.y)
        m.c1 = pyo.Constraint(expr=m.y >= m.x + m.p1)
        m.c2 = pyo.Constraint(expr=m.y >= -m.x + m.p2)

        m.p1.value = 1
        m.p2.value = 1

        opt = Highs()
        res = opt.solve(m)
        self.assertAlmostEqual(res.best_feasible_objective, 1)

        del m.c1
        m.p2.value = 2
        res = opt.solve(m)
        self.assertAlmostEqual(res.best_feasible_objective, -8)

    def test_mutable_linear_coefficient_updates(self):
        # Every change of a mutable coefficient on re-solve (0 -> 0,
        # 0 -> nonzero, nonzero -> 0, nonzero -> other nonzero, unchanged),
        # without the HiGHS warning on a coefficient set to 0 that is not
        # in the matrix (checked by NoWarningOrErrorTestCase)
        m = pyo.ConcreteModel()
        m.x = pyo.Var([0, 1, 2], bounds=(0, 10))
        m.p = pyo.Param([0, 1, 2], mutable=True, initialize={0: 0, 1: 1, 2: 0})
        m.c = pyo.Constraint(expr=sum(m.p[i] * m.x[i] for i in m.x) <= 5)
        m.obj = pyo.Objective(expr=-sum(m.x[i] for i in m.x), sense=pyo.minimize)

        opt = Highs()
        for p, obj, x in [
            ((0, 1, 0), -25, (10, 5, 10)),
            ((0, 2, 0), -22.5, (10, 2.5, 10)),
            ((1, 2, 0), -15, (5, 0, 10)),
            ((0, 0, 1), -25, (10, 10, 5)),
            ((0, 0, 1), -25, (10, 10, 5)),
        ]:
            for i in m.p:
                m.p[i].value = p[i]
            opt.solve(m)
            self.assertAlmostEqual(pyo.value(m.obj), obj)
            for i in m.x:
                self.assertAlmostEqual(m.x[i].value, x[i])

    def test_mutable_params_with_remove_vars(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var()
        m.y = pyo.Var()

        m.p1 = pyo.Param(mutable=True)
        m.p2 = pyo.Param(mutable=True)

        m.y.setlb(m.p1)
        m.y.setub(m.p2)

        m.obj = pyo.Objective(expr=m.y)
        m.c1 = pyo.Constraint(expr=m.y >= m.x + 1)
        m.c2 = pyo.Constraint(expr=m.y >= -m.x + 1)

        m.p1.value = -10
        m.p2.value = 10

        opt = Highs()
        res = opt.solve(m)
        self.assertAlmostEqual(res.best_feasible_objective, 1)

        del m.c1
        del m.c2
        m.p1.value = -9
        m.p2.value = 9
        res = opt.solve(m)
        self.assertAlmostEqual(res.best_feasible_objective, -9)

    def test_fix_and_unfix(self):
        # Tests issue https://github.com/Pyomo/pyomo/issues/3127

        m = pyo.ConcreteModel()
        m.x = pyo.Var(domain=pyo.Binary)
        m.y = pyo.Var(domain=pyo.Binary)
        m.fx = pyo.Var(domain=pyo.NonNegativeReals)
        m.fy = pyo.Var(domain=pyo.NonNegativeReals)
        m.c1 = pyo.Constraint(expr=m.fx <= m.x)
        m.c2 = pyo.Constraint(expr=m.fy <= m.y)
        m.c3 = pyo.Constraint(expr=m.x + m.y <= 1)

        m.obj = pyo.Objective(expr=m.fx * 0.5 + m.fy * 0.4, sense=pyo.maximize)

        opt = Highs()

        # solution 1 has m.x == 1 and m.y == 0
        r = opt.solve(m)
        self.assertAlmostEqual(m.fx.value, 1, places=5)
        self.assertAlmostEqual(m.fy.value, 0, places=5)
        self.assertAlmostEqual(r.best_feasible_objective, 0.5, places=5)

        # solution 2 has m.x == 0 and m.y == 1
        m.y.fix(1)
        r = opt.solve(m)
        self.assertAlmostEqual(m.fx.value, 0, places=5)
        self.assertAlmostEqual(m.fy.value, 1, places=5)
        self.assertAlmostEqual(r.best_feasible_objective, 0.4, places=5)

        # solution 3 should be equal solution 1
        m.y.unfix()
        m.x.fix(1)
        r = opt.solve(m)
        self.assertAlmostEqual(m.fx.value, 1, places=5)
        self.assertAlmostEqual(m.fy.value, 0, places=5)
        self.assertAlmostEqual(r.best_feasible_objective, 0.5, places=5)

    def test_capture_highs_output(self):
        # tests issue #3003
        #
        # Note that the "Running HiGHS" message is only emitted the
        # first time that a model is instantiated.  We need to test this
        # in a subprocess to trigger that output.
        model = [
            'import pyomo.environ as pyo',
            'm = pyo.ConcreteModel()',
            'm.x = pyo.Var(domain=pyo.NonNegativeReals)',
            'm.y = pyo.Var(domain=pyo.NonNegativeReals)',
            'm.obj = pyo.Objective(expr=m.x + m.y, sense=pyo.maximize)',
            'm.c1 = pyo.Constraint(expr=m.x <= 10)',
            'm.c2 = pyo.Constraint(expr=m.y <= 5)',
            'from pyomo.contrib.appsi.solvers.highs import Highs',
            'result = Highs().solve(m)',
            'print(m.x.value, m.y.value)',
        ]

        with LoggingIntercept() as LOG, capture_output(capture_fd=True) as OUT:
            subprocess.run([sys.executable, '-c', ';'.join(model)])
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(OUT.getvalue(), "10.0 5.0\n")

        model[-2:-1] = [
            'opt = Highs()',
            'opt.config.stream_solver = True',
            'result = opt.solve(m)',
        ]
        with LoggingIntercept() as LOG, capture_output(capture_fd=True) as OUT:
            subprocess.run([sys.executable, '-c', ';'.join(model)])
        self.assertEqual(LOG.getvalue(), "")
        # This is emitted by the model set-up
        self.assertIn("Running HiGHS", OUT.getvalue())
        # This is emitted by the solve()
        self.assertIn("HiGHS run time", OUT.getvalue())
        ref = "10.0 5.0\n"
        self.assertEqual(ref, OUT.getvalue()[-len(ref) :])

    def test_warm_start(self):
        m = pyo.ConcreteModel()

        # decision variables
        m.x1 = pyo.Var(domain=pyo.Integers, name="x1", bounds=(0, 10))
        m.x2 = pyo.Var(domain=pyo.Reals, name="x2", bounds=(0, 10))
        m.x3 = pyo.Var(domain=pyo.Binary, name="x3")

        # objective function
        m.OBJ = pyo.Objective(expr=(3 * m.x1 + 2 * m.x2 + 4 * m.x3), sense=pyo.maximize)

        # constraints
        m.C1 = pyo.Constraint(expr=m.x1 + m.x2 <= 9)
        m.C2 = pyo.Constraint(expr=3 * m.x1 + m.x2 <= 18)
        m.C3 = pyo.Constraint(expr=m.x1 <= 7)
        m.C4 = pyo.Constraint(expr=m.x2 <= 6)

        # MIP start
        m.x1 = 4
        m.x2 = 4.5
        m.x3 = True

        # solving process
        with capture_output() as output:
            pyo.SolverFactory("appsi_highs").solve(m, tee=True, warmstart=True)
        log = output.getvalue()
        # HiGHS changes output logs frequently.  Older versions
        # explicitly reported the warmstart objective value, but that
        # was dropped in 1.16.1.  We will instead look to the first log
        # line to pull off the incumbent value.
        #
        # The result that comes back from the warm start can also change
        # from version to version (either 25 or 26).  For this test, we
        # will just check that the warmstart is feasible.
        self.assertRegex(
            log,
            r"MIP start solution is feasible"
            r"|Assessing feasibility of MIP solution[^\n]*: feasible",
        )

    @unittest.skipUnless(
        opt.version()[:2] >= (1, 11),
        "Partial MIP starts require highspy>=1.11 (kHighsUndefined)",
    )
    def test_partial_warm_start(self):
        m = pyo.ConcreteModel()

        # decision variables
        m.x1 = pyo.Var(domain=pyo.Integers, name="x1", bounds=(0, 10))
        m.x2 = pyo.Var(domain=pyo.Reals, name="x2", bounds=(0, 10))
        m.x3 = pyo.Var(domain=pyo.Binary, name="x3")

        # objective function
        m.OBJ = pyo.Objective(expr=(3 * m.x1 + 2 * m.x2 + 4 * m.x3), sense=pyo.maximize)

        # constraints
        m.C1 = pyo.Constraint(expr=m.x1 + m.x2 <= 9)
        m.C2 = pyo.Constraint(expr=3 * m.x1 + m.x2 <= 18)
        m.C3 = pyo.Constraint(expr=m.x1 <= 7)
        m.C4 = pyo.Constraint(expr=m.x2 <= 6)

        # partial MIP start: x3 is left unset
        m.x1 = 4
        m.x2 = 4.5

        # We add one more constraint compared to test_warm_start:
        # with x1 = 4, the constraint forces x3 = 1, so filling x3 with 0 is
        # infeasible (which is what the interface passed to HiGHS before
        # partial starts were supported).
        # NOTE: a tighter C5 (e.g. x1 <= 3 + x3) lets presolve solve the model
        # before the start is used, so the "MIP start" line is never printed
        # and the test fails.
        m.C5 = pyo.Constraint(expr=m.x1 <= 3 + 7 * m.x3)

        # solving process
        with capture_output() as output:
            pyo.SolverFactory("appsi_highs").solve(m, tee=True, warmstart=True)
        log = output.getvalue()
        # We just check whether the MIP start solution is feasible, not for an
        # actual objective value, since that depends on how HiGHS completes the
        # partial start.
        self.assertIn("user-supplied values of 1 / 2 discrete variables", log)
        self.assertRegex(
            log,
            r"MIP start solution is feasible"
            r"|Assessing feasibility of MIP solution[^\n]*: feasible"
            r"|Presolve: Optimal",
        )

    def test_node_limit_term_cond(self):
        opt = Highs()
        opt.highs_options.update({"mip_max_nodes": 1})
        mod = instances.multi_knapsack()
        with LoggingIntercept() as LOG:
            res = opt.solve(mod)
        assert res.termination_condition == TerminationCondition.maxIterations
        self.assertIn("Loading a feasible but suboptimal solution", LOG.getvalue())
