# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import io
import pyomo.common.unittest as unittest
from unittest.mock import patch, MagicMock

import pyomo.environ as pyo

try:
    from pyomo.solvers.plugins.solvers.GUROBI_RUN import gurobi_run, write_result
    from gurobipy import GRB

    gurobipy_available = True
    has_worklimit = hasattr(GRB, "WORK_LIMIT")
except:
    gurobipy_available = False
    has_worklimit = False


@unittest.skipIf(not gurobipy_available, "gurobipy is not available")
@unittest.pytest.mark.solver("gurobi")
class GurobiTest(unittest.TestCase):
    @unittest.skipIf(not has_worklimit, "gurobi < 9.5")
    @patch("pyomo.solvers.plugins.solvers.GUROBI_RUN.read")
    def test_work_limit(self, read: MagicMock):
        model = MagicMock()
        read.return_value = model

        def getAttr(attr):
            if attr == GRB.Attr.Status:
                return GRB.WORK_LIMIT
            elif attr == GRB.Attr.ModelSense:
                return 1
            elif attr == GRB.Attr.ModelName:
                return ""
            elif attr.startswith("Num"):
                return 1
            elif attr == GRB.Attr.SolCount:
                return 0

            return None

        model.getAttr = getAttr
        result = gurobi_run(None, None, None, {}, [])
        self.assertIn("WorkLimit", result['solver']['message'])

    def test_infeasible_shell(self):
        # Gurobi reports an infinite objective bound for this model, which
        # the solution file parser must accept (see #4153)
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 1))
        m.c = pyo.Constraint(expr=m.x >= 2)
        m.o = pyo.Objective(expr=m.x)

        results = pyo.SolverFactory('_gurobi_shell').solve(m, load_solutions=False)
        self.assertEqual(
            results.solver.termination_condition, pyo.TerminationCondition.infeasible
        )


if __name__ == '__main__':
    unittest.main()
