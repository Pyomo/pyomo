# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Simple example of nonlinear problem modeled with GDP framework.

Taken from Example 1 of the paper:

   S. Lee and I. E. Grossmann. "New Algorithms for Nonlinear Generalized
   Disjunctive Programming" Computers & Chemical Engineering 24(9-10),
   pp. 2125-2141. 2000.  https://doi.org/10.1016/S0098-1354(00)00581-0

This GDP problem has one disjunction containing three terms, and exactly
one of them must be true.

"""

from pyomo.environ import (
    ConcreteModel,
    Constraint,
    NonNegativeReals,
    Objective,
    SolverFactory,
    Var,
    minimize,
)
from pyomo.gdp import Disjunct, Disjunction


def build_model():
    m = ConcreteModel()
    m.x1 = Var(domain=NonNegativeReals, bounds=(0, 8))
    m.x2 = Var(domain=NonNegativeReals, bounds=(0, 8))
    m.c = Var(domain=NonNegativeReals, bounds=(1, 3))

    m.y1 = Disjunct()
    m.y2 = Disjunct()
    m.y3 = Disjunct()
    m.y1.constr1 = Constraint(expr=m.x1**2 + m.x2**2 - 1 <= 0)
    m.y1.constr2 = Constraint(expr=m.c == 2)
    m.y2.constr1 = Constraint(expr=(m.x1 - 4) ** 2 + (m.x2 - 1) ** 2 - 1 <= 0)
    m.y2.constr2 = Constraint(expr=m.c == 1)
    m.y3.constr1 = Constraint(expr=(m.x1 - 2) ** 2 + (m.x2 - 4) ** 2 - 1 <= 0)
    m.y3.constr2 = Constraint(expr=m.c == 3)
    m.GPD123 = Disjunction(expr=[m.y1, m.y2, m.y3])

    m.obj = Objective(expr=(m.x1 - 3) ** 2 + (m.x2 - 2) ** 2 + m.c, sense=minimize)

    return m


if __name__ == "__main__":
    model = build_model()
    results = SolverFactory('gdpopt.loa').solve(model, tee=True)
    print(results)
