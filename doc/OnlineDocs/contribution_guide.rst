.. _contribution_guide:

Contributing to Pyomo
=====================

We welcome all contributions including bug fixes, feature enhancements,
and documentation improvements. Pyomo manages source code contributions
via GitHub pull requests (PRs).

.. important::

   In response to the recent volume of (mostly AI-generated) PRs, the
   Pyomo project currently only accepts PRs from registered collaborators.
   PRs from users outside of the Pyomo organization are automatically closed.
   We welcome any and all interested developers to join as
   collaborators: simply attend a Developers' call and request to be added.

   The Developers' Calls are held on Tuesdays from 12:30 - 14:00 (MT).
   Please contact wg-pyomo@sandia.gov to request call-in information.

.. contents::
   :local:

Contribution Requirements
-------------------------

A PR should be one set of related changes. PRs for large-scale
non-functional changes (i.e. PEP8, comments) should be
separated from functional changes. This simplifies the review process
and ensures that functional changes aren't obscured by large amounts of
non-functional changes.

We do not squash and merge PRs so all commits in your branch will appear
in the main history. In addition to well-documented PR descriptions,
we encourage modular/targeted commits with descriptive commit messages.

Legal Acknowledgment
++++++++++++++++++++

Contributions to Pyomo must affirm the following Legal Acknowledgment:

.. admonition:: Legal Acknowledgment

   By contributing to this software project, I have read the
   :ref:`Contribution Guide <contribution_guide>` and agree to the
   following terms and conditions for my contribution:

   1. I agree my contributions are submitted under the BSD license.

   2. I represent I am authorized to make the contributions and grant the
      license. If my employer has rights to intellectual property that
      includes these contributions, I represent that I have received
      permission to make contributions and grant the required license on
      behalf of that employer.

Use of Generative AI
++++++++++++++++++++

The prevalence and widespread adoption of generative AI tools has placed
an unsustainable burden on the Pyomo Development Team.  The team is
eager to work with interested developers, but not their chatbots or
agents.  We strongly encourage interested contributors to reach out to
the team, join the Developers' Calls, and contribute pull requests.  The
following guidelines summarize the project's policy toward the use of
generative / agentic AI:

1. Pyomo contributors are welcome to use AI-assisted coding tools (e.g.,
   Copilot/Codex) to draft code, tests, documentation, and commit
   messages. However, the author remains fully responsible for the
   correctness, security, licensing compliance, and maintainability of
   every changed line and must be prepared to explain design choices and
   review changed code personally before submitting.

2. To help us review efficiently, contributors must disclose whether and
   how AI tools were used and highlight any areas of uncertainty or
   where they want focused reviewer feedback.

3. PRs with substantial AI-generated portions require significantly more
   reviewer time (including extra scrutiny of tests) and may therefore
   take longer to review and/or be deprioritized.  The more time and effort
   that contributors invest in developing their contribution and
   engaging with the team, the more time the team is willing to invest
   in the PR.

4. The use of PR and issue templates is mandatory and contributions that
   do not use the templates will be closed.

5. PRs with unresponsive authors (e.g., not responding promptly
   on the PR, coordinating by email, or participating in developer
   calls) may be closed without incorporation.

6. The use of an AI agent to autonomously open, or comment on, PRs or
   issues is not permitted.  When interacting with maintainers, do
   not use AI to speak for you.  The Pyomo Developers want to interact
   with humans, not chatbots. We reserve the right to close - *without
   review* - PRs and issues we deem to be "AI slop".

7. Contributors and any agent(s) they leverage *must* read and follow the
   Pyomo :ref:`development_principles`.

We recognize that generative AI tools are rapidly evolving and this AI contribution
policy will be updated regularly based on our observations.


Coding Standards
++++++++++++++++

* Formatted using `black <https://black.readthedocs.io/en/stable/>`_
* Passes spell checks using `typos <https://github.com/crate-ci/typos>`_
* Adhere to Pyomo's :ref:`development_principles`
* No use of ``__author__``
* Inside ``pyomo.contrib``: Contact information for the contribution
  maintainer (such as a Github ID) should be included in the Sphinx
  documentation

The first step of Pyomo's GitHub Actions workflow is to run
`black <https://black.readthedocs.io/en/stable/>`_ and a
`spell-checker <https://github.com/crate-ci/typos>`_ to ensure style
guide compliance and minimize typos. Before opening a pull request, please
run:

::

   # Auto-apply correct formatting
   pip install black
   black <path>
   # Find typos in files
   conda install typos
   typos --config .github/workflows/typos.toml <path>

If the spell-checker returns a failure for a word that is spelled
correctly, please add the word to the ``.github/workflows/typos.toml``
file. Note also that ``black`` reads from ``pyproject.toml`` to
determine correct configuration, so if you are running ``black``
indirectly (for example, using an IDE integration), please ensure you
are not overriding the project-level configuration set in that file.

Online Pyomo documentation is generated using `Sphinx
<https://www.sphinx-doc.org/en/master/>`_ with the ``napoleon``
extension enabled. For API documentation we use one of these
`supported styles for docstrings
<https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html>`_,
but we prefer the NumPy standard. Whichever you choose, we require
compliant docstrings for:

* Modules
* Public and Private Classes
* Public and Private Functions

We also encourage you to include examples, especially for new features
and contributions to ``pyomo.contrib``.

Testing
+++++++

Pyomo uses `unittest <https://docs.python.org/3/library/unittest.html>`_,
`pytest <https://docs.pytest.org/>`_,
`GitHub Actions <https://docs.github.com/en/free-pro-team@latest/actions>`_,
and Jenkins
for testing and continuous integration. Submitted code should include
tests to establish the validity of its results and/or effects. Unit
tests are preferred but we also accept integration tests. We require
at least 70% coverage of the lines modified in the PR and prefer coverage
closer to 90%. We also require that all tests pass before a PR will be
merged.

Tests must import the Pyomo test harness from
``pyomo.common.unittest`` instead of using Python's built-in
``unittest`` module directly. This wrapper extends the standard testing
framework with Pyomo-specific capabilities, including support for test
timeouts and Pyomo-specific assertions for comparing expressions and
nested containers with numerical tolerance. Using the provided interface
ensures that all tests run consistently across Pyomo's multiple CI environments.
A small example is shown below:

.. code-block:: python

   import pyomo.common.unittest as unittest

   class TestSomething(unittest.TestCase):
       def test_basic(self):
           self.assertEqual(1 + 1, 2)

Developers can also use any of the predefined ``pytest`` markers to categorize
their tests appropriately.
Markers are declared in ``pyproject.toml``. Some commonly used markers are:

- ``expensive``: tests that take a long time to run
- ``mpi``: tests that require MPI
- ``solver(id='name')``: tests for a specific solver,
  e.g., ``@pytest.mark.solver("name")``
- ``solver(vendor='name')``: tests for a set of solvers (matching up to the
  first underscore), e.g., ``solver(vendor="gurobi")`` will run tests marked
  with ``solver("gurobi")``, ``solver("gurobi_direct")``, and
  ``solver("gurobi_persistent")``

More details about Pyomo-defined default test behavior can be found in
the `conftest.py file <https://github.com/Pyomo/pyomo/blob/main/conftest.py>`_.

.. note::
   If you are having issues getting tests to pass on your Pull Request,
   please tag any of the core developers to ask for help.

The Pyomo main branch provides a Github Actions workflow (configured
in the ``.github/`` directory) that will test any changes pushed to
a branch with a subset of the complete test harness that includes
multiple virtual machines (``ubuntu``, ``mac-os``, ``windows``)
and multiple Python versions. For existing forks, fetch and merge
your fork (and branches) with Pyomo's main. For new forks, you will
need to enable GitHub Actions in the 'Actions' tab on your fork.
This will enable the tests to run automatically with each push to your fork.

At any point in the development cycle, a "work in progress" pull request
may be opened by including '[WIP]' at the beginning of the PR
title. Any pull requests marked '[WIP]' or draft will not be
reviewed or merged by the core development team. However, any
'[WIP]' pull request left open for an extended period of time without
active development may be marked 'stale' and closed.

.. note::
   Draft and WIP Pull Requests will **NOT** trigger tests. This is an effort to
   reduce our CI backlog. Please make use of the provided
   branch test suite for evaluating / testing draft functionality.

.. _python_version_policy:

Python Version Support
++++++++++++++++++++++

By policy, Pyomo supports and tests all currently supported Python versions,
as can be seen on `Status of Python Versions <https://devguide.python.org/versions/>`_.
It is expected that tests will pass for all of the supported and tested
versions of Python, unless otherwise stated.

Pyomo will support a Python version (*major.minor* series) through the
first Pyomo release after the end-of-life of that Python version.  After
that point, we will remove testing and official support for that Python version.
Removing support for a Python version will also result in a bump in the
minor Pyomo version in the subsequent release.

For example, assume Python 3.A is declared end-of-life while Pyomo is on
version 6.3.Y. After the release of Pyomo 6.3.(Y+1), Python 3.A will be removed,
and the next Pyomo release will be 6.4.0.

Work on Forks and Branches
++++++++++++++++++++++++++

All Pyomo development should be done on branches in forks of the Pyomo
repository.  No development work will occur in the main repository, and, with
few exceptions, the project repository (https://github.com/Pyomo/pyomo)
will only have a single branch (``main``).  We *strongly* discourage
developers from developing on their ``main`` branch or from opening PRs
into the project repository from their ``main`` branch.

A :doc:`brief primer on working with forks and branches
<reference/forks>` is available in the References section.


Review Process
--------------

After a PR is opened it will be reviewed by at least two members of the
core development team. The core development team consists of anyone with
write-access to the Pyomo repository. PRs opened by a core
developer only require one review. The reviewers will decide if they
think a PR should be merged or if more changes are necessary.

Reviewers look for:

**Core** and **Addons:**
  Code rigor, standards compliance, test coverage above
  a threshold, and avoidance of unintended side effects (e.g., regressions
  or backwards incompatibilities)

**Devel:**
  Basic code correctness and clarity, with an understanding that
  these areas are experimental and evolving

**All areas:**
  Code formatting (using ``black``), documentation, and tests

.. note::

   For more information about Pyomo's development principles and the
   stability expectations for ``addons`` and ``devel``, see
   :doc:`/principles`.

The core development team tries to review PRs in a timely
manner, but we make no guarantees on review timeframes.
Smaller, focused PRs are preferred and are generally reviewed more quickly.
Larger PRs require more review effort and may take significantly longer.
In addition, PRs might not be reviewed in the order in which they are opened.

The development team makes use of the "`Draft
<https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/changing-the-stage-of-a-pull-request>`_"
PR status for communication between the PR author and reviewers.
Reviewers will convert PRs that are waiting for input from the PR author
(e.g., due to test failures, insufficient coverage, or requested
changes) back to "Draft" state.  Once the author has addressed the
issues, they should mark the PR as "ready to review" to signal the
reviewers and request updated reviews.

.. note::
   Reviewers will *not* monitor or review PRs still marked "Draft".

.. note::
   PRs left in "Draft" state for an extended period of time may be
   proposed for closure to reduce impact on the testing infrastructure.


Where to put contributed code
-----------------------------

In order to contribute to Pyomo, you must first make a fork of the Pyomo
git repository. Next, you should create a branch on your fork dedicated
to the development of the new feature or bug fix you're interested
in. Once you have this branch checked out, you can start coding. Bug
fixes and minor enhancements to existing Pyomo functionality should be
made in the appropriate files in the Pyomo code base.

We refer to the modules that form the foundation of the Pyomo environment
as ``pyomo`` core. This includes the base expression systems, modeling
components, model compilers, and solver interfaces. The core development
team has committed to maintaining these capabilities, adhering to the
strictest policies for testing and backwards compatibility.

Larger features, new modeling components, or experimental functionality
should be placed in one of Pyomo's extension namespaces, described below.

Namespaces for Contributed and Experimental Code
++++++++++++++++++++++++++++++++++++++++++++++++

Pyomo organizes non-core functionality into a small
number of clearly defined namespaces. Contributors should place new
functionality according to its intended stability and maintenance
expectations:

* :mod:`pyomo.addons` – For mostly stable, supported extensions that build on
  the Pyomo core. These packages are maintained by dedicated
  contributors, follow Pyomo's coding and testing standards, and adhere
  to the same backwards compatibility and deprecation policies as the
  rest of the codebase.

* :mod:`pyomo.devel` – For experimental or rapidly evolving
  contributions. These modules serve as early experimentation for research ideas,
  prototypes, or specialized modeling components. Functionality under
  this namespace may change or be removed between releases without
  deprecation warnings.

* :mod:`pyomo.unsupported` - For contributions that no longer have an active
  maintainer nor any future development plans. Functionality under this namespace
  may not work and is **NOT** tested through the standard test harness.

This tiered namespace structure provides contributors a clear pathway from
**experimentation to supported integration**, while protecting users from
unexpected changes in stable areas of the codebase.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Namespace
     - Intended Use
     - Stability
   * - ``pyomo.devel``
     - Active research and experimental code
     - Unstable; APIs may change without warning
   * - ``pyomo.addons``
     - Mostly stable, supported extensions maintained by contributors
     - Mostly stable APIs; follow Pyomo's standards
   * - ``pyomo.unsupported``
     - Unsupported, unmaintained code
     - No guarantee of functionality and no regular testing
   * - ``pyomo``
     - Core Pyomo modeling framework
     - Fully supported and versioned

Submitting a new Contributed Package
------------------------------------

Including contributed packages in the Pyomo source tree provides a
convenient mechanism for defining new functionality that can be
optionally deployed by users. We expect this mechanism to include
Pyomo extensions and experimental modeling capabilities. However,
contributed packages are treated as optional packages, which are not necessarily
maintained by the Pyomo developer team. Thus, it is the responsibility
of the code contributor to keep these packages up-to-date.

Contributed packages will be considered as pull requests,
which will be reviewed by the Pyomo developer team. Specifically,
this review will consider the suitability of the proposed capability,
whether tests are available to check the execution of the code, and
whether documentation is available to describe the capability.
Contributed packages will be tested along with Pyomo. If test failures
arise, then these packages will be disabled and an issue will be
created to resolve these test failures. The Pyomo team reserves the
right to remove contributed packages that are not maintained.

When submitting a new package (under either ``addons`` or
``devel``), please ensure that:

* The package has at least one maintainer responsible for its upkeep.
* The code includes tests that can be run through Pyomo's
  continuous integration framework.
* The package includes documentation that clearly describes its purpose and
  usage, preferably as online documentation in ``doc/OnlineDocs``.
* Optional dependencies are properly declared in ``setup.py``
  under the appropriate ``[optional]`` section.
* The contribution passes all standard style and formatting checks.

Example: Structure of a Contributed Package
+++++++++++++++++++++++++++++++++++++++++++

This section illustrates a minimal example of how a contributed package
may be structured within the ``pyomo.devel`` or ``pyomo.addons``
namespaces. This example is provided for documentation purposes only
and is not included as source code in the Pyomo repository.

Minimal Directory Layout
************************

At a minimum, a contributed package should follow a structure similar
to the following::

   pyomo/devel/example_package/
   ├── __init__.py
   ├── core.py
   └── tests/
       ├── __init__.py
       └── test_example_package.py

Package Initialization
**********************

The package ``__init__.py`` file should expose the primary public
interfaces of the package and avoid unnecessary imports. Contributed
packages must be safe to import as optional components and should not
introduce side effects at import time.

For example::

   # pyomo/devel/example_package/__init__.py
   from pyomo.devel.example_package.core import example_function

Core Functionality
******************

The main functionality of the contributed package should be implemented
in one or more modules within the package directory (for example,
``core.py``). These modules should follow Pyomo's coding standards,
documentation requirements, and dependency management policies.

Tests
*****

All contributed packages must include tests. Tests should be placed in a
``tests`` subpackage and use the Pyomo test harness provided by
``pyomo.common.unittest``.

At a minimum, tests should verify that the package can be imported and
that its primary functionality executes as expected. For example::

   import pyomo.common.unittest as unittest

   class TestExamplePackage(unittest.TestCase):
       def test_import(self):
           import pyomo.devel.example_package

Tests for contributed packages are run as part of the Pyomo
test suite and must not have an unconditional import of optional dependencies.
Tests that exercise functionality requiring optional dependencies must be
properly guarded (e.g., with ``@unittest.skipIf()`` / ``@unittest.skipUnless()``).
Pyomo provides a standard tool for supporting the delayed import of optional
dependencies (see :py:func:`attempt_import()`) as well as a central location for
importing many common optional dependencies (see :py:mod:`pyomo.common.dependencies`).
For example, tests that require ``numpy`` may be marked using the Pyomo
test harness as follows::

   import pyomo.common.unittest as unittest
   from pyomo.common.dependencies import numpy as np, numpy_available

   @unittest.skipIf(not numpy_available, "NumPy is not available")
   class TestExampleWithNumpy(unittest.TestCase):
       def test_numpy_functionality(self):
           a = np.array([1, 2, 3])
           self.assertEqual(a.sum(), 6)
