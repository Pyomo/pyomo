# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

from pyomo.environ import (
    SolverFactory,
    ConcreteModel,
    Block,
    Var,
    Constraint,
    Objective,
    NonNegativeReals,
    Suffix,
    value,
    minimize,
    maximize,
    Set,
    Binary,
)
import pytest
from pyomo.opt import TerminationCondition
import pyomo.common.unittest as unittest
from pyomo.solvers.plugins.solvers.cuopt_direct import (
    cuopt_available,
    CUOPTDirect,
    _get_cuopt_version,
)


class _FakeCuopt:
    """Stand-in for the cuopt module, exposing only __version__."""

    def __init__(self, version):
        self.__version__ = version


_unset = object()


class TestGetCuoptVersion(unittest.TestCase):
    def setUp(self):
        # cuOpt may not be installed in this environment, in which case
        # the attempt_import callback never ran and these class
        # attributes were never set.
        self._orig_version = CUOPTDirect.__dict__.get('_version', _unset)
        self._orig_name = CUOPTDirect.__dict__.get('_name', _unset)
        self._orig_supports_qc = CUOPTDirect._supports_quadratic_constraint
        self._orig_supports_qo = CUOPTDirect._supports_quadratic_objective

    def tearDown(self):
        if self._orig_version is _unset:
            del CUOPTDirect._version
        else:
            CUOPTDirect._version = self._orig_version
        if self._orig_name is _unset:
            del CUOPTDirect._name
        else:
            CUOPTDirect._name = self._orig_name
        CUOPTDirect._supports_quadratic_constraint = self._orig_supports_qc
        CUOPTDirect._supports_quadratic_objective = self._orig_supports_qo

    def test_not_available(self):
        CUOPTDirect._version = None
        CUOPTDirect._name = None
        _get_cuopt_version(_FakeCuopt("26.10.00"), False)
        self.assertIsNone(CUOPTDirect._version)
        self.assertIsNone(CUOPTDirect._name)

    def test_version_formats(self):
        cases = [
            ("26.10.0a37.post260819050903", "cuOpt 26.10.0a37.post260819050903"),
            ("26.10.00a37", "cuOpt 26.10.00a37"),
            ("26.10.00", "cuOpt 26.10.00"),
        ]
        for version, expected_name in cases:
            _get_cuopt_version(_FakeCuopt(version), True)
            self.assertEqual(CUOPTDirect._version, tuple(version.split('.')))
            self.assertEqual(CUOPTDirect._name, expected_name)


def _cuopt_supports_qc():
    return cuopt_available and CUOPTDirect._supports_quadratic_constraint


def _cuopt_at_least(*required):
    """True iff cuOpt is available and at least the given (major, minor[, patch]) version."""
    if not cuopt_available:
        return False
    try:
        version = tuple(int(p) for p in CUOPTDirect._version[: len(required)])
    except (AttributeError, TypeError, ValueError):
        return False
    return version >= required


@unittest.pytest.mark.solver("cuopt")
class CUOPTTests(unittest.TestCase):
    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_values_and_rc(self):
        m = ConcreteModel()

        m.dual = Suffix(direction=Suffix.IMPORT)
        m.rc = Suffix(direction=Suffix.IMPORT)

        m.x = Var(domain=NonNegativeReals)
        m.top_con = Constraint(expr=m.x >= 0)

        m.b1 = Block()
        m.b1.y = Var(domain=NonNegativeReals)
        m.b1.con1 = Constraint(expr=m.x + m.b1.y <= 10)

        m.b1.subb = Block()
        m.b1.subb.z = Var(domain=NonNegativeReals)
        m.b1.subb.con2 = Constraint(expr=2 * m.b1.y + m.b1.subb.z >= 8)

        m.b2 = Block()
        m.b2.w = Var(domain=NonNegativeReals)
        m.b2.con3 = Constraint(expr=m.b1.subb.z - m.b2.w == 2)

        # Minimize cost = 1*x + 2*y + 3*z + 0.5*w
        m.obj = Objective(
            expr=1.0 * m.x + 2.0 * m.b1.y + 3.0 * m.b1.subb.z + 0.5 * m.b2.w,
            sense=minimize,
        )

        opt = SolverFactory('cuopt')
        res = opt.solve(m, save_results=False)

        expected_rc = [1.0, 0.0, 0.0, 2.5]
        expected_val = [0.0, 3.0, 2.0, 0.0]
        expected_dual = [0.0, 0.0, 1.0, 2.0]

        for i, v in enumerate([m.x, m.b1.y, m.b1.subb.z, m.b2.w]):
            self.assertAlmostEqual(m.rc[v], expected_rc[i], places=5)
            self.assertAlmostEqual(value(v), expected_val[i], places=5)

        for i, c in enumerate([m.top_con, m.b1.con1, m.b1.subb.con2, m.b2.con3]):
            self.assertAlmostEqual(m.dual[c], expected_dual[i], places=5)

        # Set max iteration = 1 to abort problem due to iteration limit
        opt.options["iteration_limit"] = 1
        res = opt.solve(m)
        self.assertEqual(res.solver.status, "aborted")

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_errors_exceptions(self):
        items = ["a", "b", "c", "d", "e"]
        value = {"a": 10, "b": 7, "c": 25, "d": 15, "e": 6}
        weight = {"a": 4, "b": 3, "c": 9, "d": 6, "e": 2}
        capacity = 12

        m = ConcreteModel()
        m.I = Set(initialize=items)
        m.x = Var(m.I, within=Binary)
        m.obj1 = Objective(expr=sum(value[i] * m.x[i] for i in m.I), sense=maximize)
        m.cap = Constraint(expr=sum(weight[i] * m.x[i] for i in m.I) <= capacity)

        opt = SolverFactory('cuopt')
        opt.solve(m)

        # Add second dummy objective
        m.obj2 = Objective(expr=sum(m.x[i] for i in m.I), sense=minimize)
        # Raise error due to multiple objectives
        with pytest.raises(
            ValueError, match=r"Solver interface does not support multiple objectives."
        ):
            opt.solve(m)
        m.obj2.deactivate()

        # Raise error due to unsupported suffix
        m.slack = Suffix(direction=Suffix.IMPORT)
        with pytest.raises(RuntimeError, match=r"cannot extract solution suffix=slack"):
            opt.solve(m)

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_infeasible_trivial_constraint(self):
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.fixed_var = Var()
        m.fixed_var.fix(5)
        m.obj = Objective(expr=m.x, sense=minimize)
        # trivial constraint that is infeasible: 5 <= 3
        m.bad_con = Constraint(expr=m.fixed_var <= 3)

        opt = SolverFactory('cuopt')
        with pytest.raises(ValueError, match=r"Trivial constraint.*infeasible"):
            opt.solve(m, skip_trivial_constraints=True)

    @unittest.skipUnless(
        _cuopt_at_least(26, 4),
        "cuOpt UnboundedOrInfeasible status (11) requires cuOpt 26.04 or later",
    )
    def test_unbounded_or_infeasible_status(self):
        # An LP with no variable bounds and an unbounded objective triggers
        # cuOpt's presolver to return UnboundedOrInfeasible (status 11), which
        # the plugin maps to TerminationCondition.infeasibleOrUnbounded.
        m = ConcreteModel()
        m.x = Var()
        m.y = Var()
        m.obj = Objective(expr=m.x + m.y, sense=minimize)

        opt = SolverFactory('cuopt')
        res = opt.solve(m, load_solutions=False)

        self.assertEqual(res.solver.termination_condition, "infeasibleOrUnbounded")
        self.assertEqual(res.solver.status, "warning")
        self.assertEqual(res.solution[0].status, "unsure")

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_nonlinear_constraint_rejected(self):
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.y = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x + m.y, sense=minimize)
        # nonlinear constraint (degree > 2)
        m.nonlin_con = Constraint(expr=m.x**3 <= 10)

        opt = SolverFactory('cuopt')
        with pytest.raises(ValueError, match=r"contains nonlinear terms"):
            opt.solve(m)

    @unittest.skipIf(
        not (cuopt_available and CUOPTDirect._supports_quadratic_objective),
        "The CuOpt solver is not available or does not support quadratic objectives",
    )
    def test_quadratic_objective_matrix(self):
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.y = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x**2 + 2 * m.x + 4 * m.y**2 + 3.0, sense=minimize)
        m.c = Constraint(expr=m.x + m.y >= 1)

        opt = SolverFactory('cuopt')
        opt._set_instance(m)

        q_values = opt._solver_model.get_quadratic_objective_values()
        q_indices = opt._solver_model.get_quadratic_objective_indices()
        q_offsets = opt._solver_model.get_quadratic_objective_offsets()
        self.assertEqual(list(q_values), [1.0, 4.0])
        self.assertEqual(list(q_indices), [0, 1])
        self.assertEqual(list(q_offsets), [0, 1, 2])
        self.assertAlmostEqual(opt._solver_model.get_objective_offset(), 3.0)
        c = opt._solver_model.get_objective_coefficients()
        self.assertAlmostEqual(c[0], 2.0)
        self.assertAlmostEqual(c[1], 0.0)

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_quadratic_objective_unsupported(self):
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x**2 + m.x, sense=minimize)
        m.c = Constraint(expr=m.x >= 1)

        orig = CUOPTDirect._supports_quadratic_objective
        try:
            CUOPTDirect._supports_quadratic_objective = False
            opt = SolverFactory('cuopt')
            with pytest.raises(
                ValueError, match=r"does not support quadratic objectives"
            ):
                opt._set_instance(m)
        finally:
            CUOPTDirect._supports_quadratic_objective = orig

    @unittest.skipUnless(
        _cuopt_supports_qc(),
        "cuOpt quadratic constraint support requires add_quadratic_constraint",
    )
    def test_quadratic_constraint_soc(self):
        m = ConcreteModel()
        m.x0 = Var(bounds=(None, None))
        m.x1 = Var(bounds=(None, None))
        m.x2 = Var(bounds=(None, None))
        m.y = Var(bounds=(0, 5))
        m.obj = Objective(expr=3 * m.x0 + 2 * m.x1 + m.x2, sense=minimize)
        m.soc = Constraint(
            expr=m.x0 * m.x0 + m.x1 * m.x1 + m.x2 * m.x2 - m.y * m.y <= 0
        )
        m.lin = Constraint(expr=m.x0 + m.x1 + 3 * m.x2 >= 1)

        opt = SolverFactory('cuopt')
        opt._set_instance(m)

        qcs = opt._solver_model.get_quadratic_constraints()
        self.assertEqual(len(qcs), 1)
        qc = qcs[0]
        self.assertEqual(qc["constraint_row_type"], "L")
        self.assertAlmostEqual(qc["rhs_value"], 0.0)
        self.assertEqual(list(qc["vals"]), [1.0, 1.0, 1.0, -1.0])
        self.assertEqual(list(qc["rows"]), [0, 1, 2, 3])
        self.assertEqual(list(qc["cols"]), [0, 1, 2, 3])
        self.assertTrue(opt._has_quadratic_content)

        res = opt.solve(m)
        self.assertEqual(res.solver.termination_condition, TerminationCondition.optimal)
        self.assertAlmostEqual(value(m.obj), -13.548638872057857, places=4)
        self.assertAlmostEqual(value(m.x0), -3.874621914903146, places=4)
        self.assertAlmostEqual(value(m.x1), -2.129788270186565, places=4)
        self.assertAlmostEqual(value(m.x2), 2.3348034130247104, places=4)
        self.assertAlmostEqual(value(m.y), 5.0, places=4)

    @unittest.skipUnless(
        _cuopt_supports_qc(),
        "cuOpt quadratic constraint support requires add_quadratic_constraint",
    )
    def test_mip_with_quadratic_constraint_rejected(self):
        m = ConcreteModel()
        m.x = Var(within=Binary)
        m.y = Var(bounds=(0, None))
        m.z = Var()
        m.obj = Objective(expr=m.x + m.z, sense=minimize)
        m.soc = Constraint(expr=m.z * m.z - m.y * m.y <= 0)

        opt = SolverFactory('cuopt')
        with pytest.raises(
            ValueError, match=r"does not support mixed-integer problems with quadratic"
        ):
            opt.solve(m)

    @unittest.skipUnless(
        _cuopt_supports_qc(),
        "cuOpt quadratic constraint support requires add_quadratic_constraint",
    )
    def test_quadratic_constraint_with_linear_terms_and_errors(self):
        from types import SimpleNamespace

        # Linear terms + greater-than sense ('G') in quadratic constraint
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.y = Var(bounds=(0, 10))
        m.obj = Objective(expr=m.x + m.y, sense=minimize)
        m.qc_g = Constraint(expr=m.y**2 - m.x**2 + 2 * m.y >= 1)

        opt = SolverFactory('cuopt')
        opt._set_instance(m)
        qcs = opt._solver_model.get_quadratic_constraints()
        self.assertEqual(len(qcs), 1)
        self.assertEqual(qcs[0]["constraint_row_type"], "G")

        # Equality quadratic constraint rejected
        m_eq = ConcreteModel()
        m_eq.x = Var(domain=NonNegativeReals)
        m_eq.obj = Objective(expr=m_eq.x, sense=minimize)
        m_eq.c = Constraint(expr=m_eq.x**2 == 4)
        with pytest.raises(ValueError, match=r"Equality is not supported"):
            opt._set_instance(m_eq)

        # Ranged quadratic constraint rejected
        m_rng = ConcreteModel()
        m_rng.x = Var(domain=NonNegativeReals)
        m_rng.obj = Objective(expr=m_rng.x, sense=minimize)
        m_rng.c = Constraint(expr=(1, m_rng.x**2, 4))
        with pytest.raises(
            ValueError, match=r"Ranged quadratic constraints are not supported"
        ):
            opt._set_instance(m_rng)

        # Direct validation checks for non-constant bounds and missing bounds
        fake_qrepn = SimpleNamespace(constant=0.0, linear={}, quadratic={})
        fake_visitor = SimpleNamespace(var_map={})

        con_nonconst_lb = SimpleNamespace(
            name="c_lb",
            equality=False,
            has_lb=lambda: True,
            has_ub=lambda: False,
            lower=m.x,
        )
        with pytest.raises(ValueError, match=r"Lower bound of constraint.*not constant"):
            opt._add_cuopt_quadratic_constraint(
                con_nonconst_lb, fake_qrepn, fake_visitor, {}
            )

        con_nonconst_ub = SimpleNamespace(
            name="c_ub",
            equality=False,
            has_lb=lambda: False,
            has_ub=lambda: True,
            upper=m.x,
        )
        with pytest.raises(ValueError, match=r"Upper bound of constraint.*not constant"):
            opt._add_cuopt_quadratic_constraint(
                con_nonconst_ub, fake_qrepn, fake_visitor, {}
            )

        con_nobounds = SimpleNamespace(
            name="c_none",
            equality=False,
            has_lb=lambda: False,
            has_ub=lambda: False,
        )
        with pytest.raises(
            ValueError, match=r"does not have a lower or an upper bound"
        ):
            opt._add_cuopt_quadratic_constraint(
                con_nobounds, fake_qrepn, fake_visitor, {}
            )

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_postsolve_termination_statuses(self):
        import numpy as np
        from pyomo.opt import SolverStatus, SolutionStatus

        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x, sense=minimize)
        m.c = Constraint(expr=m.x >= 1)

        opt = SolverFactory('cuopt')
        opt.solve(m, load_solutions=False)

        class _FakeSolution:
            def __init__(self, status):
                self._status = status

            def get_problem_category(self):
                return 0

            def get_termination_status(self):
                return self._status

            def get_solve_time(self):
                return 0.01

            def get_primal_objective(self):
                return 1.0

            def get_primal_solution(self):
                return np.array([1.0])

            def get_reduced_cost(self):
                return np.array([0.0])

            def get_dual_solution(self):
                return np.array([1.0])

        expected = {
            3: (
                SolverStatus.warning,
                TerminationCondition.unbounded,
                SolutionStatus.unbounded,
            ),
            5: (
                SolverStatus.aborted,
                TerminationCondition.maxTimeLimit,
                SolutionStatus.stoppedByLimit,
            ),
            7: (SolverStatus.ok, TerminationCondition.other, SolutionStatus.other),
            8: (
                SolverStatus.ok,
                TerminationCondition.feasible,
                SolutionStatus.feasible,
            ),
            99: (SolverStatus.error, TerminationCondition.error, SolutionStatus.error),
        }
        for code, (s_status, tc, sol_status) in expected.items():
            opt.solution = _FakeSolution(code)
            res = opt._postsolve()
            self.assertEqual(res.solver.status, s_status)
            self.assertEqual(res.solver.termination_condition, tc)
            self.assertEqual(res.solution[0].status, sol_status)

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_load_rc_and_load_duals(self):
        # LP without pre-existing rc / dual suffixes
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.y = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x + 2 * m.y, sense=minimize)
        m.c = Constraint(expr=m.x + m.y >= 3)

        opt = SolverFactory('cuopt')
        opt.solve(m, save_results=False)
        opt.load_rc()
        opt.load_duals()
        self.assertTrue(hasattr(m, 'rc'))
        self.assertTrue(hasattr(m, 'dual'))
        self.assertAlmostEqual(m.dual[m.c], 1.0, places=5)
        self.assertAlmostEqual(m.rc[m.x], 0.0, places=5)

        # MIP warns on load_rc / load_duals
        m_mip = ConcreteModel()
        m_mip.x = Var(within=Binary)
        m_mip.obj = Objective(expr=m_mip.x, sense=minimize)
        m_mip.c = Constraint(expr=m_mip.x >= 1)
        opt_mip = SolverFactory('cuopt')
        opt_mip.solve(m_mip, save_results=False)
        opt_mip.load_rc()
        opt_mip.load_duals()

        # Quadratic constraint warns on load_rc / load_duals
        if _cuopt_supports_qc():
            m_qc = ConcreteModel()
            m_qc.x = Var(bounds=(None, None))
            m_qc.y = Var(bounds=(0, 5))
            m_qc.obj = Objective(expr=m_qc.x, sense=minimize)
            m_qc.soc = Constraint(expr=m_qc.x**2 - m_qc.y**2 <= 0)
            opt_qc = SolverFactory('cuopt')
            opt_qc.solve(m_qc, save_results=False)
            opt_qc.load_rc()
            opt_qc.load_duals()

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_set_instance_datamodel_failure(self):
        from unittest.mock import patch
        import pyomo.solvers.plugins.solvers.cuopt_direct as cuopt_mod

        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x, sense=minimize)
        opt = SolverFactory('cuopt')
        with patch.object(
            cuopt_mod.cuopt.linear_programming,
            'DataModel',
            side_effect=RuntimeError("boom"),
        ):
            with pytest.raises(Exception, match=r"Unable to create CUOPT model"):
                opt._set_instance(m)

    @unittest.skipIf(not cuopt_available, "The CuOpt solver is not available")
    def test_small_validation_and_fallback_paths(self):
        from unittest.mock import patch
        from pyomo.environ import Any

        # Feasible trivial constraint is skipped
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.fixed_var = Var()
        m.fixed_var.fix(5)
        m.obj = Objective(expr=m.x, sense=minimize)
        m.good_con = Constraint(expr=m.fixed_var <= 10)
        m.c = Constraint(expr=m.x >= 2)
        res = SolverFactory('cuopt').solve(m, skip_trivial_constraints=True)
        self.assertEqual(res.solver.termination_condition, TerminationCondition.optimal)
        self.assertAlmostEqual(value(m.x), 2.0, places=5)

        # Nonlinear objective is rejected
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x**3, sense=minimize)
        with pytest.raises(ValueError, match=r"Objective contains nonlinear terms"):
            SolverFactory('cuopt').solve(m)

        # Unallowable variable domain is rejected
        m = ConcreteModel()
        m.x = Var(domain=Any)
        m.obj = Objective(expr=m.x, sense=minimize)
        with pytest.raises(ValueError, match=r"Unallowable domain for variable"):
            SolverFactory('cuopt')._set_instance(m)

        # Empty quadratic objective yields no CSR data
        self.assertEqual(
            CUOPTDirect._build_quadratic_objective_csr({}, {}, 2), (None, None, None)
        )

        # Linear visitor fallback, with an inactive constraint skipped
        m = ConcreteModel()
        m.x = Var(domain=NonNegativeReals)
        m.obj = Objective(expr=m.x, sense=minimize)
        m.c1 = Constraint(expr=m.x >= 1)
        m.c2 = Constraint(expr=m.x >= 5)
        m.c2.deactivate()
        opt = SolverFactory('cuopt')
        with patch.object(CUOPTDirect, '_supports_quadratic_constraint', False):
            opt._set_instance(m)
            opt._add_constraints([m.c1, m.c2])
        res = opt.solve(m)
        self.assertEqual(res.solver.termination_condition, TerminationCondition.optimal)
        self.assertAlmostEqual(value(m.x), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
