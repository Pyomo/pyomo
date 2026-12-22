# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

from pyomo.common import unittest

from pyomo.contrib.appsi.solvers.cbc import _extract_version

# Representative outputs of `cbc -stop`
# builds from releases post 3879f505 (2026-04-06)
RELEASE_OUTPUT = (
    "CBC v2.10.14  — COIN-OR Branch and Cut\n"
    "  args: -stop\n"
    "  default strategy 1\n"
    "Total time (CPU seconds):       0.003293\n"
    "Total time (Wallclock seconds): 0.000403166\n"
)
# builds from coin-or/Cbc master post 3879f505 (2026-04-06)
DEVEL_OUTPUT = (
    "CBC devel (git:f7301a01) — COIN-OR Branch and Cut\n"
    "  args: -stop\n"
    "  default strategy 1\n"
    "Total time (CPU seconds):       0.003293\n"
    "Total time (Wallclock seconds): 0.000403166\n"
)
# builds from releases pre 3879f505 (2026-04-06)
LEGACY_RELEASE_OUTPUT = (
    "Welcome to the CBC MILP Solver\n"
    "Version: 2.10.13\n"
    "Build Date: Feb 10 2024\n"
    "Total time (CPU seconds):       0.003293\n"
)
# builds from coin-or/Cbc master pre 3879f505 (2026-04-06)
LEGACY_DEVEL_OUTPUT = (
    "Welcome to the CBC MILP Solver\n"
    "Version: Devel (unstable)\n"
    "Build Date: Mar 23 2026\n"
    "command line - -stop (default strategy 1)\n"
    "Total time (Wallclock seconds): 0.00030899   (CPU seconds):             0.000249\n"
)


class TestExtractVersion(unittest.TestCase):
    def test_version_extraction_release(self):
        self.assertEqual(_extract_version(RELEASE_OUTPUT), (2, 10, 14))

    def test_version_extraction_legacy_release(self):
        self.assertEqual(_extract_version(LEGACY_RELEASE_OUTPUT), (2, 10, 13))

    def test_devel_extraction(self):
        self.assertEqual(_extract_version(DEVEL_OUTPUT), (float('inf'),) * 3)

    def test_devel_extraction_legacy_output(self):
        self.assertEqual(_extract_version(LEGACY_DEVEL_OUTPUT), (float('inf'),) * 3)

    def test_warning_from_unparsable_multiline_output(self):
        with self.assertRaises(ValueError):
            _extract_version("unexpected\nmultiline\noutput")

    def test_warning_from_single_line_output(self):
        with self.assertRaises(ValueError):
            _extract_version("unexpected singleline output")

    def test_warning_from_single_word_on_multiline_output(self):
        with self.assertRaises(ValueError):
            _extract_version("CBC\nfoobar")

    def test_warning_from_single_word_on_multiline_legacy_output(self):
        with self.assertRaises(ValueError):
            _extract_version("foobar\nVersion:")

    def test_warning_from_version_with_suffix(self):
        s = (
            "CBC v2.10.14rc1  — COIN-OR Branch and Cut\n"
            "  args: -stop\n"
            "  default strategy 1\n"
            "Total time (CPU seconds):       0.003293\n"
            "Total time (Wallclock seconds): 0.000403166\n"
        )
        with self.assertRaises(ValueError):
            _extract_version(s)

    def test_warning_from_version_with_suffix_legacy_output(self):
        s = (
            "Welcome to the CBC MILP Solver\n"
            "Version: 2.10.13rc1\n"
            "Build Date: Feb 10 2024\n"
            "Total time (CPU seconds):       0.003293\n"
        )
        with self.assertRaises(ValueError):
            _extract_version(s)
