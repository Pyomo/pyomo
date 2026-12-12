# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import logging
import subprocess

import pyomo.common.unittest as unittest
from pyomo.common.log import LoggingIntercept

from pyomo.contrib.appsi.solvers.cbc import Cbc, _extract_version

CBC_MODULE = 'pyomo.contrib.appsi.solvers.cbc'
INF_VERSION = (float('inf'),) * 3

# Representative outputs of `cbc -stop`
# builts from releases post 3879f505 (2026-04-06)
RELEASE_OUTPUT = (
    "CBC v2.10.14  — COIN-OR Branch and Cut\n"
    "  args: -stop\n"
    "  default strategy 1\n"
    "Total time (CPU seconds):       0.003293\n"
    "Total time (Wallclock seconds): 0.000403166\n"
)
# builts from coin-or/Cbc master post 3879f505 (2026-04-06)
DEVEL_OUTPUT = (
    "CBC devel (git:f7301a01) — COIN-OR Branch and Cut\n"
    "  args: -stop\n"
    "  default strategy 1\n"
    "Total time (CPU seconds):       0.003293\n"
    "Total time (Wallclock seconds): 0.000403166\n"
)
# builts from releases pre 3879f505 (2026-04-06)
OLD_RELEASE_OUTPUT = (
    "Welcome to the CBC MILP Solver\n"
    "Version: 2.10.13\n"
    "Build Date: Feb 10 2024\n"
    "Total time (CPU seconds):       0.003293\n"
)
# builts from coin-or/Cbc master pre 3879f505 (2026-04-06)
OLD_DEVEL_OUTPUT = (
    "Welcome to the CBC MILP Solver\n"
    "Version: Devel (unstable)\n"
    "Build Date: Mar 23 2026\n"
    "command line - -stop (default strategy 1)\n"
    "Total time (Wallclock seconds): 0.00030899   (CPU seconds):             0.000249\n"
)


class TestExtractVersion(unittest.TestCase):
    def test_version_detection_release(self):
        self.assertEqual(_extract_version(RELEASE_OUTPUT), (2, 10, 14))

    def test_version_detection_old_release(self):
        self.assertEqual(_extract_version(OLD_RELEASE_OUTPUT), (2, 10, 13))

    def test_devel_detection(self):
        self.assertEqual(_extract_version(DEVEL_OUTPUT), INF_VERSION)

    def test_devel_detection_old_output(self):
        self.assertEqual(_extract_version(OLD_DEVEL_OUTPUT), INF_VERSION)

    def test_timing_lines_do_not_return_version(self):
        output = (
            "some unexpected output\n"
            "Total time (CPU seconds):       0.003293\n"
            "Total time (Wallclock seconds): 0.000403166\n"
        )
        self.assertEqual(_extract_version(output), (0, 0, 0))

    def test_empty_output(self):
        self.assertEqual(_extract_version(""), (0, 0, 0))

    def test_version_with_string_appendix(self):
        # currently unused but likely-to-be-used format
        output = "CBC v2.10.14rc1  — COIN-OR Branch and Cut"
        self.assertEqual(_extract_version(output), (2, 10, 14))

    def test_devel_takes_precedence_over_version_line(self):
        # fictional output, not currently used by cbc
        output = "CBC v2.10.14 devel  — COIN-OR Branch and Cut\n"
        self.assertEqual(_extract_version(output), INF_VERSION)
        output = "CBC devel (v2.10.14)  — COIN-OR Branch and Cut\n"
        self.assertEqual(_extract_version(output), INF_VERSION)

    def test_version_on_non_header_line_is_ignored(self):
        # fictional output, not currently used by cbc
        output = "Welcome to the CBC MILP Solver\n" "foo Version: 2.10.13 bar\n"
        self.assertEqual(_extract_version(output), (0, 0, 0))

    def test_multiple_version_numbers_raise(self):
        # fictional output, not currently possible
        output = "Version: 2.10.13\n" "CBC 2.10.12 — COIN-OR Branch and Cut\n"
        with self.assertRaisesRegex(ValueError, "More than one version number"):
            _extract_version(output)

    def test_no_version_logs_warning(self):
        with LoggingIntercept(module=CBC_MODULE, level=logging.WARNING) as LOG:
            version = _extract_version("unexpected output\n")
        self.assertEqual(version, (0, 0, 0))
        self.assertIn("Could not identify the CBC version", LOG.getvalue())

    def test_devel_logs_warning(self):
        with LoggingIntercept(module=CBC_MODULE, level=logging.WARNING) as LOG:
            version = _extract_version(DEVEL_OUTPUT)
        self.assertEqual(version, INF_VERSION)
        self.assertIn("Assuming development build newer than", LOG.getvalue())

    def test_identified_version_logs_debug(self):
        with LoggingIntercept(module=CBC_MODULE, level=logging.DEBUG) as LOG:
            version = _extract_version(RELEASE_OUTPUT)
        self.assertEqual(version, (2, 10, 14))
        self.assertIn("Identified CBC version: (2, 10, 14)", LOG.getvalue())
