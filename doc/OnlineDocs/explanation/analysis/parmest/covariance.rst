.. _parmest_covariance_section:

Uncertainty Quantification
==========================
The goal of parameter estimation (see :ref:`driversection` Section) is to estimate unknown model parameters
from experimental data. Uncertainty quantification then aims to characterize
how close the parameter estimates are to their true (unknown) values. 
This parameter uncertainty can be computed using four methods in parmest:
covariance matrix, likelihood ratio test, bootstrapping, and leave-N-out.

Covariance Matrix Estimation
----------------------------

The uncertainty in estimated model parameters can be quantified by computing the covariance matrix.
The diagonal of this covariance matrix contains the variance of the estimated parameters, which is used to
calculate their uncertainty. Assuming Gaussian independent and identically distributed measurement errors,
the covariance matrix of the estimated parameters can be computed using the following methods which have been
implemented in parmest.

1. Reduced Hessian Method

    When the objective function is the sum of squared errors (SSE) for homogeneous data, defined as
    :math:`\text{SSE} = \frac{1}{2} \sum_{i = 1}^{n} \left(\boldsymbol{y}_{i} - \boldsymbol{f}(\boldsymbol{x}_{i};
    \boldsymbol{\theta})\right)^\text{T} \left(\boldsymbol{y}_{i} - \boldsymbol{f}(\boldsymbol{x}_{i};
    \boldsymbol{\theta})\right)`, the covariance matrix is:

    .. math::
       \boldsymbol{V}_{\boldsymbol{\theta}} = \sigma^2 \left(\frac{\partial^2 \text{SSE}}
        {\partial \boldsymbol{\theta}^2}\right)^{-1}_{\boldsymbol{\theta}
        = \hat{\boldsymbol{\theta}}}

    Similarly, when the objective function is the weighted SSE (WSSE) for heterogeneous data, defined as
    :math:`\text{WSSE} = \frac{1}{2} \sum_{i = 1}^{n} \left(\boldsymbol{y}_{i} -
    \boldsymbol{f}(\boldsymbol{x}_{i};\boldsymbol{\theta})\right)^\text{T} \boldsymbol{\Sigma}_{\boldsymbol{y}}^{-1}
    \left(\boldsymbol{y}_{i} - \boldsymbol{f}(\boldsymbol{x}_{i};\boldsymbol{\theta})\right)`,
    the covariance matrix is:

    .. math::
       \boldsymbol{V}_{\boldsymbol{\theta}} = \left(\frac{\partial^2 \text{WSSE}}
        {\partial \boldsymbol{\theta}^2}\right)^{-1}_{\boldsymbol{\theta}
        = \hat{\boldsymbol{\theta}}}

    Where :math:`\boldsymbol{V}_{\boldsymbol{\theta}}` is the covariance matrix of the estimated
    parameters :math:`\hat{\boldsymbol{\theta}} \in \mathbb{R}^p`, :math:`\boldsymbol{y}_{i} \in \mathbb{R}^m` are
    observations of the measured variables, :math:`\boldsymbol{f}` is the model function,
    :math:`\boldsymbol{x}_{i} \in \mathbb{R}^{q}` are the input variables, :math:`n` is the number of experiments,
    :math:`\boldsymbol{\Sigma}_{\boldsymbol{y}}` is the measurement error covariance matrix, and :math:`\sigma^2`
    is the variance of the measurement error. When the standard deviation of the measurement error is not supplied
    by the user, parmest approximates :math:`\sigma^2` as:
    :math:`\hat{\sigma}^2 = \frac{1}{n-p} \sum_{i=1}^{n} \boldsymbol{\varepsilon}_{i}(\boldsymbol{\theta})^{\text{T}}
    \boldsymbol{\varepsilon}_{i}(\boldsymbol{\theta})`, and :math:`\boldsymbol{\varepsilon}_{i} \in \mathbb{R}^m`
    are the residuals between the data and model for experiment :math:`i`.

    In parmest, this method computes the inverse of the Hessian by scaling the
    objective function (SSE or WSSE) with a constant probability factor, :math:`\frac{1}{n}`.

2. Finite Difference Method

    In this method, the covariance matrix, :math:`\boldsymbol{V}_{\boldsymbol{\theta}}`, is
    computed by differentiating the Hessian,
    :math:`\frac{\partial^2 \text{SSE}}{\partial \boldsymbol{\theta}^2}`
    or
    :math:`\frac{\partial^2 \text{WSSE}}{\partial \boldsymbol{\theta}^2}`, and
    applying Gauss-Newton approximation which results in:

    .. math::
       \boldsymbol{V}_{\boldsymbol{\theta}} = \left(\sum_{i = 1}^n \boldsymbol{G}_{i}^{\text{T}}
        \boldsymbol{\Sigma}_{\boldsymbol{y}}^{-1} \boldsymbol{G}_{i} \right)^{-1}

    where

    .. math::
       \boldsymbol{G}_{i} = \frac{\partial \boldsymbol{f}(\boldsymbol{x}_i;\boldsymbol{\theta})}
        {\partial \boldsymbol{\theta}}

    This method uses central finite difference to compute the Jacobian matrix, :math:`\boldsymbol{G}_{i}`,
    for experiment :math:`i`.

    .. math::
       \boldsymbol{G}_{i}[:,\,k] \approx \frac{\boldsymbol{f}(\boldsymbol{x}_i;\theta_k + \Delta \theta_k)
        \vert_{\hat{\boldsymbol{\theta}}} - \boldsymbol{f}(\boldsymbol{x}_i;\theta_k - \Delta \theta_k)
        \vert_{\hat{\boldsymbol{\theta}}}}{2 \Delta \theta_k} \quad \forall \quad \theta_k \, \in \,
        [\theta_1,\cdots, \theta_p]

3. Automatic Differentiation Method

    Similar to the finite difference method, the covariance matrix is calculated as:

    .. math::
       \boldsymbol{V}_{\boldsymbol{\theta}} = \left( \sum_{i = 1}^n \boldsymbol{G}_{\text{kaug},\, i}^{\text{T}}
        \boldsymbol{\Sigma}_{\boldsymbol{y}}^{-1} \boldsymbol{G}_{\text{kaug},\, i} \right)^{-1}

    However, this method uses implicit differentiation and the model-optimality or Karush–Kuhn–Tucker (KKT) conditions
    to compute the Jacobian matrix, :math:`\boldsymbol{G}_{\text{kaug},\, i}`, for experiment :math:`i`.

    .. math::
       \boldsymbol{G}_{\text{kaug},\,i} = \frac{\partial \boldsymbol{f}(\boldsymbol{x}_i,\boldsymbol{\theta})}
        {\partial \boldsymbol{\theta}} + \frac{\partial \boldsymbol{f}(\boldsymbol{x}_i,\boldsymbol{\theta})}
        {\partial \boldsymbol{x}_i}\frac{\partial \boldsymbol{x}_i}{\partial \boldsymbol{\theta}}

The covariance matrix calculation is only supported with the built-in objective functions "SSE" or "SSE_weighted".

In parmest, the covariance matrix can be computed after creating the
:class:`~pyomo.contrib.parmest.experiment.Experiment` class,
defining the :class:`~pyomo.contrib.parmest.parmest.Estimator` object,
and estimating the model parameters using :class:`~pyomo.contrib.parmest.parmest.Estimator.theta_est`
(all these steps were addressed in the :ref:`driversection` Section).

To estimate the covariance matrix, with the default method being "finite_difference", call
the :class:`~pyomo.contrib.parmest.parmest.Estimator.cov_est` function as follows:

.. testsetup:: *
    :skipif: not __import__('pyomo.contrib.parmest.parmest').contrib.parmest.parmest.parmest_available

    # Data
    import pandas as pd
    data = pd.DataFrame(
        data=[[1, 8.3], [2, 10.3], [3, 19.0],
              [4, 16.0], [5, 15.6], [7, 19.8]],
        columns=['hour', 'y'],
    )

    # Create the Experiment class
    from pyomo.contrib.parmest.examples.rooney_biegler.rooney_biegler import RooneyBieglerExperiment

    exp_list = []
    for i in range(data.shape[0]):
        exp_list.append(RooneyBieglerExperiment(data.loc[i, :]))

.. doctest::
    :skipif: not __import__('pyomo.contrib.parmest.parmest').contrib.parmest.parmest.parmest_available

    >>> import pyomo.contrib.parmest.parmest as parmest
    >>> pest = parmest.Estimator(exp_list, obj_function="SSE")
    >>> obj_val, theta_val = pest.theta_est()
    >>> cov = pest.cov_est()

Optionally, one of the three methods; "reduced_hessian", "finite_difference",
and "automatic_differentiation_kaug" can be supplied for the covariance calculation,
e.g.,

.. doctest::
    :skipif: not __import__('pyomo.contrib.parmest.parmest').contrib.parmest.parmest.parmest_available

    >>> pest = parmest.Estimator(exp_list, obj_function="SSE")
    >>> obj_val, theta_val = pest.theta_est()
    >>> cov_method = "reduced_hessian"
    >>> cov = pest.cov_est(method=cov_method)

Singular or indefinite Fisher information matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The "finite_difference" and "automatic_differentiation_kaug" methods invert the Fisher
information matrix (FIM), :math:`\boldsymbol{F} = \boldsymbol{V}_{\boldsymbol{\theta}}^{-1}`.
The covariance matrix is defined only if the FIM is positive definite. If the FIM is
singular, the data do not determine every parameter, or some combination of the
parameters. If it has a negative eigenvalue (it is not positive semi-definite), it is not a
FIM at all: one computed from the model's sensitivities is positive semi-definite, so a
negative eigenvalue points to the measurement errors, the estimated variance or the prior
FIM. In either case, and if the FIM has non-finite entries,
:class:`~pyomo.contrib.parmest.parmest.Estimator.cov_est` raises a ``RuntimeError`` that names
the parameters in the offending direction, instead of returning a meaningless matrix.

These tests must not depend on the units of the parameters. Changing the units of
:math:`\theta_j` by a factor :math:`s_j` turns :math:`\boldsymbol{F}` into
:math:`\boldsymbol{D}\boldsymbol{F}\boldsymbol{D}` with
:math:`\boldsymbol{D} = \operatorname{diag}(s_j)`. This leaves the rank and the signs of the
eigenvalues unchanged but rescales the eigenvalues, so a numerical test on
:math:`\boldsymbol{F}` itself can call a well-determined fit singular when the parameters
differ by many orders of magnitude (for example, an Arrhenius prefactor near :math:`10^{9}`
and an activation energy near :math:`10^{4}`). parmest therefore tests the FIM scaled to a
unit diagonal:

.. math::
   \tilde{\boldsymbol{F}} = \boldsymbol{D}\boldsymbol{F}\boldsymbol{D}, \qquad
   \boldsymbol{D} = \operatorname{diag}\left(|F_{jj}|^{-1/2}\right), \qquad
   \boldsymbol{V}_{\boldsymbol{\theta}} = \boldsymbol{D}\,\tilde{\boldsymbol{F}}^{-1}\boldsymbol{D}

The scaled matrix :math:`\tilde{\boldsymbol{F}}` is the same for every choice of units. This
diagonal scaling brings the condition number within a factor :math:`p` (the number of
parameters) of the best diagonal scaling (van der Sluis, *Numerische Mathematik* 14,
1969). An eigenvalue of :math:`\tilde{\boldsymbol{F}}` counts as zero if it is below the
default tolerance of ``numpy.linalg.matrix_rank`` relative to the largest eigenvalue, or if
it is negative but within :math:`10^{-8}` of the largest eigenvalue, which is round-off from
a singular matrix. A more negative eigenvalue means the FIM is not positive semi-definite. A
parameter with no information (:math:`F_{jj} = 0`) is always reported as singular, and a
negative :math:`F_{jj}` as not positive semi-definite.

The "reduced_hessian" method computes the inverse of the reduced Hessian, which is the
covariance matrix up to a positive factor, and applies the same tests to it scaled to a unit
diagonal. Inversion keeps the signs of the eigenvalues and the condition number, so a
negative eigenvalue means the reduced Hessian is not positive semi-definite: the estimate is
not a local minimum of the objective, for example because the solver stopped at a saddle
point. A ``RuntimeError`` is also raised if the solve for the inverse reduced Hessian does
not terminate optimally.

Bootstrapping
-------------

Bootstrapping is a non-intrusive method that uses resampling to approximate the variance of the parameter estimates.
By repeatedly fitting the model to resampled datasets, the parameter uncertainty (e.g., variance or covariance)
can be computed without relying on strong distributional assumptions. This method is summarized as follows:

1. Step 0: Define the input data

    Given input data: :math:`[y_1, \dots, y_n]`

2. Step 1: Generate :math:`B` artificial datasets through sampling

    Sample with replacement from the original data to create :math:`B` bootstrap datasets:

    .. math::
        \left\{y_1^{(1)}, \dots, y_n^{(1)} \right\}, \dots, \left\{y_1^{(B)}, \dots, y_n^{(B)} \right\}

3. Step 2: Compute the estimator of the parameters

    Fit the model to each bootstrap dataset to obtain parameter estimates:

    .. math::
        \left\{ \hat{\theta}^{(1)}, \dots, \hat{\theta}^{(B)} \right\}

4. Step 3: Compute the approximate variance of the parameter estimates

    The variability across bootstrap estimates approximates the estimator variance:

    .. math::
        \text{Var}(\hat{\theta}) =
        \frac{1}{B} \sum_{j=1}^{B} \left(\hat{\theta}^{(j)}\right)^2
        -
        \left(
        \frac{1}{B} \sum_{j=1}^{B} \hat{\theta}^{(j)}
        \right)^2

.. note::

    The example code for this method will soon be provided.

Likelihood Ratio Test
---------------------

The likelihood ratio test is a non-intrusive method that compares how well two parameter sets explain the
observed data: an unconstrained set and a constrained set defined by the null hypothesis. It is commonly used
to assess whether restricting parameters significantly degrades model fit. This method is summarized as follows:

1. Step 1: State the hypothesis

    Null hypothesis: :math:`\theta \in \Theta_0` vs. Alternative hypothesis: :math:`\theta \notin \Theta_0`

2. Step 2: Define the test statistic

    The test statistic is the ratio of the maximum likelihood under the full parameter space to that under the
    constrained space:

    .. math::
        \lambda_n =
        \frac{\sup_{\theta \in \Theta} L(\theta; y_1, \dots, y_n)}{
        \sup_{\theta \in \Theta_0} L(\theta; y_1, \dots, y_n)}

3. Step 3: Define the decision rule

    Reject the null hypothesis if:

    .. math::
        \lambda_n > c_{\alpha}

    Equivalently, using maximum likelihood estimates:

    .. math::
        \lambda_n =
        \frac{L(\hat{\theta}; y_1, \dots, y_n)}{L(\hat{\theta}_0; y_1, \dots, y_n)} > c_{\alpha}

.. note::

    The example code for this method will soon be provided.

Leave-N-Out
-----------

.. note::

    Detailed descriptions and example code for this method will be added in a future update.