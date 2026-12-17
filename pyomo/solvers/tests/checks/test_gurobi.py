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

from pyomo.common.tempfiles import TempfileManager
from pyomo.opt import SolverResults, TerminationCondition
from pyomo.solvers.plugins.solvers.GUROBI import GUROBISHELL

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


class GurobiShellSolnFileTest(unittest.TestCase):
    def _process(self, problem_lines):
        with TempfileManager.new_context() as tempfile:
            soln_file = tempfile.create_tempfile(suffix='.soln')
            with open(soln_file, 'w') as f:
                f.write('section:problem\n')
                f.write(''.join(line + '\n' for line in problem_lines))
                f.write('section:solver\n')
                f.write('status:ok\n')
                f.write('termination_condition:infeasible\n')
            solver = GUROBISHELL()
            solver._soln_file = soln_file
            solver._suffixes = []
            results = SolverResults()
            solver.process_soln_file(results)
        return results

    def test_infinite_bounds(self):
        # An infeasible model has no objective bound, so the solution
        # file carries -inf / inf (gh-4153)
        results = self._process(['sense:minimize', 'lower_bound:-inf'])
        self.assertEqual(
            results.solver.termination_condition, TerminationCondition.infeasible
        )
        self.assertEqual(results.problem.lower_bound, float('-inf'))

        results = self._process(['sense:maximize', 'upper_bound:inf'])
        self.assertEqual(
            results.solver.termination_condition, TerminationCondition.infeasible
        )
        self.assertEqual(results.problem.upper_bound, float('inf'))

    def test_problem_values(self):
        results = self._process(
            ['name:unknown', 'number_of_constraints:1', 'lower_bound:2.5']
        )
        self.assertEqual(results.problem.name, 'unknown')
        self.assertEqual(results.problem.number_of_constraints, 1)
        self.assertIs(type(results.problem.number_of_constraints), int)
        self.assertEqual(results.problem.lower_bound, 2.5)


if __name__ == '__main__':
    unittest.main()
