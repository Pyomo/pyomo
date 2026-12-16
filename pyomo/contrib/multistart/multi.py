# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________


import datetime
import enum
import logging
import random

from pyomo.common.config import (
    ConfigDict,
    ConfigValue,
    InEnum,
    IsInstance,
    document_class_CONFIG,
    document_configdict,
)

from typing import Any, Optional

from pyomo.common.timing import HierarchicalTimer, default_timer
from pyomo.contrib.multistart.high_conf_stop import should_stop
from pyomo.contrib.multistart.reinit import Strategy, reinitialize_variables
from pyomo.core import Objective, Constraint, Var, minimize
from pyomo.contrib.solver.common.base import SolverBase
from pyomo.contrib.solver.common.config import SolverConfig
from pyomo.contrib.solver.common.factory import SolverFactory
from pyomo.contrib.solver.common.results import (
    Results,
    TerminationCondition,
    SolutionStatus,
)

from pyomo.contrib.solver.common.util import NoOptimalSolutionError, NoSolutionError
from pyomo.util.vars_from_expressions import get_vars_from_components

from pyomo.common.dependencies.scipy import stats
from pyomo.core.staleflag import StaleFlagManager

logger = logging.getLogger('pyomo.contrib.multistart')


class SamplingMethod(enum.Enum):
    """How the sampled restart strategies draw their starting points."""

    random_uniform = 'random_uniform'
    "Independent uniform random points."

    latin_hypercube = 'latin_hypercube'
    """One Latin hypercube design with one point per iteration, so it needs a
    fixed number of iterations."""

    sobol_sampling = 'sobol_sampling'
    "A scrambled Sobol sequence, best when the number of iterations is a power of 2."


def _subsolver_domain(val):
    """Accept a solver name for SolverFactory or a solver object."""
    if isinstance(val, str):
        return SolverFactory(val)
    if isinstance(val, SolverBase):
        return val
    raise TypeError(
        f"Unrecognized subsolver {val!r} with type {type(val).__name__}. "
        "Expected a solver name for SolverFactory or a solver object."
    )


_subsolver_domain.domain_name = lambda: 'str | SolverBase'


@document_configdict()
class MultistartConfig(SolverConfig):
    def __init__(
        self,
        description=None,
        doc=None,
        implicit=False,
        implicit_domain=None,
        visibility=0,
    ):
        super().__init__(
            description=description,
            doc=doc,
            implicit=implicit,
            implicit_domain=implicit_domain,
            visibility=visibility,
        )

        self.strategy = self.declare(
            "strategy",
            ConfigValue(
                default=Strategy.rand,
                domain=InEnum(Strategy),
                description="Restart strategy. See "
                ":class:`~pyomo.contrib.multistart.reinit.Strategy`.",
            ),
        )
        self.subsolver = self.declare(
            "subsolver",
            ConfigValue(
                default='ipopt',
                domain=_subsolver_domain,
                description="Solver for each start: a solver name for "
                "SolverFactory or a solver object.",
            ),
        )
        self.subsolver_args = self.declare(
            "subsolver_args",
            ConfigValue(
                default={},
                description="Dictionary of keyword arguments to pass to the subsolver.",
            ),
        )
        self.iterations = self.declare(
            "iterations",
            ConfigValue(
                default=8,
                description="Specify the number of iterations, defaults to 8. "
                "If -1 is specified, the high confidence stopping rule will be used",
            ),
        )
        self.strategy_options = self.declare(
            "strategy_options",
            ConfigDict(
                description="Options that apply only to particular strategies.",
                doc="""Options that apply only to particular strategies. These
            are the settings of the high confidence stopping rule
            (iterations = -1), which requires the rand strategy.""",
            ),
        )
        self.strategy_options.declare(
            "stopping_mass",
            ConfigValue(
                default=0.5,
                description="Maximum allowable estimated missing mass of optima.",
                doc="""Maximum allowable estimated missing mass of optima for the
            high confidence stopping rule. The lower the parameter, the stricter the rule.
            Value bounded in (0, 1].""",
            ),
        )
        self.strategy_options.declare(
            "stopping_delta",
            ConfigValue(
                default=0.5,
                description="1 minus the confidence level required for the stopping rule.",
                doc="""1 minus the confidence level required for the high
            confidence stopping rule. The lower the parameter, the stricter the rule.
            Value bounded in (0, 1].""",
            ),
        )
        self.strategy_options.declare(
            "HCS_max_iterations",
            ConfigValue(
                default=1000,
                description="Maximum number of iterations before interrupting the high confidence stopping rule.",
            ),
        )
        self.strategy_options.declare(
            "HCS_tolerance",
            ConfigValue(
                default=0,
                description="Tolerance on HCS objective value equality. Defaults to Python float equality precision.",
            ),
        )
        self.suppress_unbounded_warning = self.declare(
            "suppress_unbounded_warning",
            ConfigValue(
                default=False,
                domain=bool,
                description="True to suppress warning for skipping unbounded variables.",
            ),
        )
        self.break_on_solution = self.declare(
            "break_on_solution",
            ConfigValue(
                default=False,
                description="Condition to break if a feasible or optimal solution is found. Defaults to False.",
            ),
        )
        self.sampling_method = self.declare(
            "sampling_method",
            ConfigValue(
                default=SamplingMethod.random_uniform,
                domain=InEnum(SamplingMethod),
                description="Method for sampling the starting points. See "
                ":class:`~pyomo.contrib.multistart.multi.SamplingMethod`. "
                "The high confidence stopping rule (iterations = -1) requires "
                "random_uniform.",
            ),
        )
        self.seed = self.declare(
            "seed",
            ConfigValue(
                default=None,
                description="Seed for reproducibility in random sampling methods.",
            ),
        )
        self.rng = self.declare(
            "rng",
            ConfigValue(
                default=None,
                domain=IsInstance(random.Random),
                description="Random number generator (random.Random) for "
                "reproducibility in random sampling methods. Preferred over seed.",
            ),
        )


class MultiStartResults(Results):
    def __init__(
        self,
        description=None,
        doc=None,
        implicit=False,
        implicit_domain=None,
        visibility=0,
    ):
        super().__init__(
            description=description,
            doc=doc,
            implicit=implicit,
            implicit_domain=implicit_domain,
            visibility=visibility,
        )
        self.feasible_solution_list: Optional[list] = self.declare(
            'feasible_solution_list',
            ConfigValue(
                description="Object for loading the solution back into the model."
            ),
        )
        self.feasible_iter_list: Optional[list] = self.declare(
            'feasible_iter_list',
            ConfigValue(
                description="Iteration numbers of the results in feasible_solution_list."
            ),
        )


@SolverFactory.register('multistart', doc='MultiStart solver for NLPs')
@document_class_CONFIG(methods=['solve'])
class MultiStart(SolverBase):
    """Solver wrapper that initializes at multiple starting points.

    # TODO: also return appropriate duals

    For theoretical underpinning, see
    https://www.semanticscholar.org/paper/How-many-random-restarts-are-enough-Dick-Wong/55b248b398a03dc1ac9a65437f88b835554329e0

    Keyword arguments below are specified for the ``solve`` function.

    """

    CONFIG = MultistartConfig()

    def __init__(self, **kwds: Any) -> None:
        super().__init__(**kwds)

        # The default subsolver object is built once on the class CONFIG,
        # so every instance would share it. Give each instance its own, so
        # that changing its settings does not change other instances.
        if self.config.subsolver is self.CONFIG.subsolver:
            self.config.subsolver = self.config.subsolver.name

        # Reset defaults for solver settings
        self.remaining_time_limit = None
        self._timing_lim = False

    def available(self):
        """Check if solver is available.

        The multistart wrapper itself is always available; it can run
        only when its subsolver is, so report the subsolver availability.
        """
        return self.config.subsolver.available()

    def version(self):
        """Get solver version."""
        return (0, 2, 0)

    def license_is_valid(self):
        return True

    def solve(self, model, **kwds):
        start_time = default_timer()

        # initialize keyword args
        config = self.config(kwds.pop('options', {}))
        config.set_value(kwds)

        # The subsolver may have been changed for this solve, so check it here
        subsolver = config.subsolver
        if not subsolver.available():
            raise RuntimeError(
                f"Selected subsolver '{subsolver.name}' is not available."
            )

        timer = config.timer
        if timer is None:
            timer = config.timer = HierarchicalTimer()

        # Create centralized sampler once
        sampler = SamplingManager(
            method=config.sampling_method,
            rng=config.rng,
            seed=config.seed,
            n_points=config.iterations if config.iterations > 0 else None,
        )

        # The high confidence stopping rule (HCS) is used when iterations is -1.
        # Check its settings before any solve.
        using_HCS = config.iterations == -1
        if using_HCS:
            if config.strategy != Strategy.rand:
                raise ValueError(
                    "High confidence stopping rule requires rand strategy."
                )
            if sampler.method != SamplingMethod.random_uniform:
                raise ValueError(
                    "High confidence stopping rule requires random_uniform "
                    "sampling, because it assumes independent random starts."
                )

        # Allocate the results object so we can populate it as we go
        results = MultiStartResults()
        results.solver_name = self.name
        results.solver_version = self.version()
        results.timing_info.start_timestamp = datetime.datetime.now(
            datetime.timezone.utc
        )

        subsolver_args = dict(config.subsolver_args)
        self.remaining_time_limit = config.time_limit

        if self.remaining_time_limit is not None:
            self._timing_lim = True
            if self.remaining_time_limit <= 0:
                results.termination_condition = TerminationCondition.maxTimeLimit
                results.solution_status = SolutionStatus.noSolution
                logger.warning(
                    "Time limit set to 0 seconds. Multistart solver did not run."
                )
                return results

            if subsolver.config.time_limit is None:
                if "time_limit" not in subsolver_args:
                    subsolver_args["time_limit"] = self.remaining_time_limit
                else:
                    subsolver_args["time_limit"] = min(
                        subsolver_args["time_limit"], self.remaining_time_limit
                    )
            else:
                subsolver_args["time_limit"] = min(
                    subsolver.config.time_limit, self.remaining_time_limit
                )
        else:
            self._timing_lim = False

        subsolver_args["load_solutions"] = False
        subsolver_args["raise_exception_on_nonoptimal_result"] = False

        # Model sense
        objectives = list(model.component_data_objects(Objective, active=True))
        # Check length
        if len(objectives) > 1:
            raise RuntimeError(
                "Multistart solver is unable to handle model with multiple active objectives."
            )
        elif len(objectives) == 1:
            obj = objectives[0]
            obj_sign = 1 if obj.sense == minimize else -1

        else:
            obj = None
            obj_sign = 1
            config.break_on_solution = True
            logger.warning(
                "No objective found in the provided model. The solver will "
                "stop if it finds a feasible solution before completing "
                "the total number of iterations."
            )

        # store objective values and objective/result information for best
        # solution obtained
        objectives = []
        best_result = None
        best_objective = float('inf') * obj_sign
        results.feasible_solution_list = []
        results.feasible_iter_list = []

        # As we are about to run a solver, update the stale flag
        StaleFlagManager.mark_all_as_stale()

        # variables to reinitialize at each start
        var_list = list(model.component_data_objects(Var, descend_into=True))
        # If the list has nothing in it, check components
        if len(var_list) == 0:
            var_list = list(
                get_vars_from_components(
                    model, ctype=(Constraint, Objective), active=True
                )
            )

        num_iter = 0
        timer.start(f"timer_iter_{num_iter}")
        logger.info(f"Running initial solve. Iteration: {num_iter}\n")
        best_result = result = subsolver.solve(model, **subsolver_args)
        logger.info(
            f'solved NLP: {result.solution_status}, {result.termination_condition}'
        )

        # Check the solution status before loading variables into the model.
        if result.solution_status in {SolutionStatus.feasible, SolutionStatus.optimal}:
            results.feasible_solution_list.append(result)
            results.feasible_iter_list.append(num_iter)

        if result.solution_status is SolutionStatus.optimal:
            if obj is not None:
                obj_val = result.incumbent_objective
                best_objective = obj_val
                objectives.append(obj_val)
        timer.stop(f"timer_iter_{num_iter}")

        max_iter = config.iterations

        # The initial solve counts as a start: with break_on_solution, a
        # feasible initial solve is the solution and no other starts run
        if config.break_on_solution and result.solution_status in {
            SolutionStatus.feasible,
            SolutionStatus.optimal,
        }:
            max_iter = 0

        if self._timing_lim:
            self._update_solver_timelimit(num_iter, timer, subsolver_args)
            if self.remaining_time_limit <= 0:
                logger.warning(
                    f"Time limit reached after {num_iter} iterations. Exiting."
                )
                max_iter = 0

        # if HCS rule is specified, reinitialize completely randomly until
        # rule specifies stopping
        HCS_completed = False
        if using_HCS and num_iter != max_iter:
            max_iter = config.strategy_options.HCS_max_iterations

        timer.start('iterative_solves')
        while num_iter < max_iter:
            num_iter += 1
            timer.start(f"timer_iter_{num_iter}")
            if using_HCS and should_stop(
                objectives,
                config.strategy_options.stopping_mass,
                config.strategy_options.stopping_delta,
                config.strategy_options.HCS_tolerance,
            ):
                HCS_completed = True
                timer.stop(f"timer_iter_{num_iter}")
                break

            logger.info(f"Iteration: {num_iter}\n")

            # at first iteration, solve the originally passed model
            m = model
            reinitialize_variables(var_list, config, sampler)
            result = subsolver.solve(m, **subsolver_args)
            logger.info(
                f'solved NLP: {result.solution_status}, {result.termination_condition}'
            )
            # Check the solution status before loading variables into the model.
            if result.solution_status in {
                SolutionStatus.feasible,
                SolutionStatus.optimal,
            }:
                results.feasible_solution_list.append(result)
                results.feasible_iter_list.append(num_iter)
                # If we are looking for the first feasible solution, then return immediately
                if config.break_on_solution:
                    best_result = result
                    timer.stop(f"timer_iter_{num_iter}")
                    break

            if result.solution_status is SolutionStatus.optimal:
                if obj is not None:
                    obj_val = result.incumbent_objective
                    objectives.append(obj_val)
                    if obj_val * obj_sign < obj_sign * best_objective:
                        # objective has improved
                        best_objective = obj_val
                        best_result = result
            timer.stop(f"timer_iter_{num_iter}")

            if self._timing_lim:
                self._update_solver_timelimit(num_iter, timer, subsolver_args)
                if self.remaining_time_limit <= 0:
                    logger.warning(
                        f"Time limit reached after {num_iter} iterations. Exiting"
                    )
                    break

        timer.stop('iterative_solves')

        if using_HCS:
            if not HCS_completed:
                logger.warning(
                    "High confidence stopping rule was unable to complete "
                    "after %s iterations. To increase this limit, change the "
                    "strategy_options.HCS_max_iterations option." % num_iter
                )

        if (
            config.raise_exception_on_nonoptimal_result
            and best_result.solution_status != SolutionStatus.optimal
        ):
            raise NoOptimalSolutionError()

        # Check termination condition for ipopt-specific outputs
        if str(
            best_result.solver_name.lower()
        ) == "ipopt" and best_result.termination_condition in {
            TerminationCondition.locallyInfeasible,
            TerminationCondition.unbounded,
            TerminationCondition.provenInfeasible,
        }:
            results.termination_condition = TerminationCondition.infeasibleOrUnbounded
        elif self._timing_lim and self.remaining_time_limit <= 0:
            results.termination_condition = TerminationCondition.maxTimeLimit
        else:
            results.termination_condition = best_result.termination_condition

        results.solution_loader = best_result.solution_loader
        results.solution_status = best_result.solution_status
        results.incumbent_objective = best_result.incumbent_objective
        results.solver_log = best_result.solver_log

        if config.load_solutions:
            if results.solution_status == SolutionStatus.noSolution:
                raise NoSolutionError()

            results.solution_loader.load_solution()

        results.solver_config = config
        results.timing_info.timer = timer
        results.timing_info.wall_time = default_timer() - start_time
        return results

    def _update_solver_timelimit(self, iteration, timer, subsolver_args):
        if self.remaining_time_limit is None:
            return

        # Get elapsed time from last timer
        last_timer = timer._get_timer(f"timer_iter_{iteration}")
        elapsed_time = last_timer.total_time

        # Take elapsed time off of time_limit for subsolver
        new_time_limit = self.remaining_time_limit - elapsed_time
        # Set new timelimits
        self.remaining_time_limit = max(new_time_limit, 0)
        subsolver_args["time_limit"] = max(
            1e-6, min(self.remaining_time_limit, subsolver_args["time_limit"])
        )

    def __enter__(self):
        return self

    def __exit__(self, t, v, traceback):
        pass


# Sampling class to organize and configure random samplers
class SamplingManager:
    """Provide the starting point for each start as a point in the unit cube.

    Each start draws one point for all eligible variables together, and the
    restart strategy maps each coordinate onto that variable's range. This
    keeps Latin hypercube and Sobol points spread out across the starts.
    """

    def __init__(self, method, rng=None, seed=None, n_points=None):

        self.method = InEnum(SamplingMethod)(method)

        self.seed = seed
        # Number of sampled starts; Latin hypercube needs it in advance
        self.n_points = n_points

        # Define or create a random number generator
        if rng is not None:
            self.rng = rng
        else:
            self.rng = random.Random(seed)

        self.qmc_sampler = None
        self._dim = None
        self._lhs_rows = []

    def unit_point(self, dim):
        """Return the point for the next start, in [0, 1)^dim."""
        if self._dim is None:
            self._dim = dim
        elif dim != self._dim:
            raise ValueError(
                f"Sampler was set up for {self._dim} variables, but {dim} were "
                "requested. The eligible variables must not change between starts."
            )

        if self.method == SamplingMethod.random_uniform:
            return [self.rng.random() for _ in range(dim)]

        if self.method == SamplingMethod.sobol_sampling:
            if self.qmc_sampler is None:
                self.qmc_sampler = stats.qmc.Sobol(
                    d=dim, scramble=True, seed=self._qmc_seed()
                )
            # Sobol is a sequence, so drawing one point at a time gives the
            # same points as drawing them all at once
            return self.qmc_sampler.random(1)[0]

        # Latin hypercube is a fixed-size design, stratified only across its
        # own rows, so draw every start at once and hand out one row per start
        if not self._lhs_rows:
            if not self.n_points:
                raise ValueError(
                    "Latin hypercube sampling needs a fixed number of iterations."
                )
            self.qmc_sampler = stats.qmc.LatinHypercube(d=dim, seed=self._qmc_seed())
            self._lhs_rows = list(self.qmc_sampler.random(self.n_points))
        return self._lhs_rows.pop(0)

    def _qmc_seed(self):
        # SciPy's samplers take an integer seed; drawing it from our
        # generator keeps the design reproducible from the same seed
        return self.rng.getrandbits(32)
