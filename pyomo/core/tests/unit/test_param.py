# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

# Unit Tests for Param() Objects
#
# PyomoModel                Base test class
# SimpleParam                Test scalar parameter
# ArrayParam1                Test arrays of parameters
# ArrayParam2                Test arrays of parameter with explicit zero default
# ArrayParam3                Test arrays of parameter with nonzero default
# TestIO                Test initialization from an AMPL *.dat file
#

import math
import os
import sys

import pyomo.common.unittest as unittest

from pyomo.environ import (
    Set,
    RangeSet,
    Param,
    ConcreteModel,
    AbstractModel,
    Block,
    Constraint,
    Var,
    NonNegativeIntegers,
    Integers,
    NonNegativeReals,
    Boolean,
    Reals,
    Any,
    display,
    value,
    set_options,
    sin,
    cos,
    tan,
    log,
    log10,
    exp,
    sqrt,
    ceil,
    floor,
    asin,
    acos,
    atan,
    sinh,
    cosh,
    tanh,
    asinh,
    acosh,
    atanh,
)
from pyomo.common.errors import PyomoException
from pyomo.common.log import LoggingIntercept
from pyomo.common.tempfiles import TempfileManager
from pyomo.core.base.initializer import InitializerBase
from pyomo.core.base.param import ParamData
from pyomo.core.base.set import SetData
from pyomo.core.base.units_container import units, pint_available, UnitsError

from io import StringIO

NoValue = Param.NoValue


class ParamTester:
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model.Z = Set(initialize=[1, 3])
        self.model.A = Param(self.model.Z, **kwds)
        self.instance = self.model.create_instance()

        self.expectTextDomainError = False
        self.expectNegativeDomainError = False

    def tearDown(self):
        self.model = None
        self.instance = None

    def validateDict(self, ref, test):
        test = dict(test)
        ref = dict(ref)
        self.assertEqual(len(test), len(ref))
        for key in test.keys():
            self.assertTrue(key in ref)
            if ref[key] is None:
                self.assertTrue(test[key] is None or test[key].value is None)
            else:
                self.assertEqual(ref[key], value(test[key]))

    def test_value(self):
        if self.instance.A.is_indexed():
            self.assertRaises(TypeError, value, self.instance.A)
            self.assertRaises(TypeError, float, self.instance.A)
            self.assertRaises(TypeError, int, self.instance.A)

        if self.instance.A._default is None:
            val_list = self.sparse_data.items()
        else:
            val_list = self.data.items()

        for key, val in val_list:
            if key is None:
                continue
            tmp = value(self.instance.A[key])
            self.assertEqual(type(tmp), type(val))
            self.assertEqual(tmp, val)

            self.assertRaises(TypeError, float, self.instance.A)
            self.assertRaises(TypeError, int, self.instance.A)

    def test_call(self):
        # """Check the use of the __call__ method"""
        self.assertRaises(TypeError, self.instance.A)

    def test_get_valueattr(self):
        try:
            tmp = self.instance.A.value
            self.fail("Array Parameters should not contain a value")
        except AttributeError:
            pass

    # JDS: I would like this test to work, but there is no way to
    # prevent a user from adding new attributes to the (indexed) Param
    # instance.
    #
    # def test_set_valueattr(self):
    #    try:
    #        self.instance.A.value = 4.3
    #        self.fail("Array Parameters should not contain a value")
    #    except AttributeError:
    #        pass

    def test_set_value(self):
        try:
            self.instance.A = 4.3
            self.fail("Array Parameters should not be settable")
        except ValueError:
            pass

    def test_getitem(self):
        for key, val in self.data.items():
            try:
                test = self.instance.A[key]
                self.assertEqual(value(test), val)
            except ValueError:
                if val is not NoValue:
                    raise

    def test_setitem_index_error(self):
        try:
            self.instance.A[2] = 4.3
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            self.fail("Expected KeyError because 2 is not a valid key")
        except KeyError:
            pass
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

    def test_setitem_preexisting(self):
        keys = list(self.instance.A.sparse_keys())
        if not keys or None in keys:
            return

        idx = sorted(keys)[0]
        self.assertEqual(value(self.instance.A[idx]), self.data[idx])
        if self.instance.A.mutable:
            self.assertTrue(isinstance(self.instance.A[idx], ParamData))
        else:
            self.assertEqual(type(self.instance.A[idx]), float)

        try:
            self.instance.A[idx] = 4.3
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            self.assertEqual(value(self.instance.A[idx]), 4.3)
            self.assertTrue(isinstance(self.instance.A[idx], ParamData))
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

        try:
            self.instance.A[idx] = -4.3
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            if self.expectNegativeDomainError:
                self.fail("Expected setitem[%s] to fail with negative data" % (idx,))
            self.assertEqual(value(self.instance.A[idx]), -4.3)
        except ValueError:
            if not self.expectNegativeDomainError:
                self.fail(
                    "Unexpected exception (%s) for setitem[%s] = negative data"
                    % (str(sys.exc_info()[1]), idx)
                )
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

        try:
            self.instance.A[idx] = 'x'
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            if self.expectTextDomainError:
                self.fail("Expected setitem[%s] to fail with text data", (idx,))
            self.assertEqual(value(self.instance.A[idx]), 'x')
        except ValueError:
            if not self.expectTextDomainError:
                self.fail(
                    "Unexpected exception (%s) for setitem[%s] with text data"
                    % (str(sys.exc_info()[1]), idx)
                )
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

    def test_setitem_default_override(self):
        sparse_keys = set(self.instance.A.sparse_keys())
        keys = sorted(self.instance.A.keys())
        if len(keys) == len(sparse_keys):
            # No default value possible
            return
        if self.instance.A._default is None:
            # No default value defined
            return

        while True:
            idx = keys.pop(0)
            if not idx in sparse_keys:
                break

        self.assertEqual(
            value(self.instance.A[idx]), self.instance.A._default(self.instance.A, idx)
        )
        if self.instance.A.mutable:
            self.assertIsInstance(self.instance.A[idx], ParamData)
        else:
            self.assertEqual(
                type(self.instance.A[idx]),
                type(value(self.instance.A._default(self.instance.A, idx))),
            )

        try:
            self.instance.A[idx] = 4.3
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            self.assertEqual(self.instance.A[idx].value, 4.3)
            self.assertIsInstance(self.instance.A[idx], ParamData)
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

        try:
            self.instance.A[idx] = -4.3
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            if self.expectNegativeDomainError:
                self.fail("Expected setitem[%s] to fail with negative data" % (idx,))
            self.assertEqual(self.instance.A[idx].value, -4.3)
        except ValueError:
            if not self.expectNegativeDomainError:
                self.fail(
                    "Unexpected exception (%s) for setitem[%s] = negative data"
                    % (str(sys.exc_info()[1]), idx)
                )
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

        try:
            self.instance.A[idx] = 'x'
            if not self.instance.A.mutable:
                self.fail("Expected setitem[%s] to fail for immutable Params" % (idx,))
            if self.expectTextDomainError:
                self.fail("Expected setitem[%s] to fail with text data" % (idx,))
            self.assertEqual(value(self.instance.A[idx]), 'x')
        except ValueError:
            if not self.expectTextDomainError:
                self.fail(
                    "Unexpected exception (%s) for setitem[%s] with text data"
                    % (str(sys.exc_info()[1]), idx)
                )
        except TypeError:
            # immutable Params should raise a TypeError exception
            if self.instance.A.mutable:
                raise

    def test_dim(self):
        key = list(self.data.keys())[0]
        try:
            key = tuple(key)
        except TypeError:
            key = (key,)
        self.assertEqual(self.instance.A.dim(), len(key))

    def test_is_indexed(self):
        self.assertTrue(self.instance.A.is_indexed())

    def test_keys(self):
        test = self.instance.A.keys()
        # self.assertEqual( type(test), list )
        if self.instance.A._default is None:
            self.assertEqual(sorted(test), sorted(self.sparse_data.keys()))
        else:
            self.assertEqual(sorted(test), sorted(self.data.keys()))

    def test_values(self):
        expectException = False
        #    len(self.sparse_data) < len(self.data) and \
        #    not self.instance.A.mutable
        try:
            test = self.instance.A.values()
            # self.assertEqual( type(test), list )
            test = zip(self.instance.A.keys(), test)
            if self.instance.A._default is None:
                self.validateDict(self.sparse_data.items(), test)
            else:
                self.validateDict(self.data.items(), test)
            self.assertFalse(expectException)
        except ValueError:
            if not expectException:
                raise

    def test_items(self):
        expectException = False
        #                  len(self.sparse_data) < len(self.data) and \
        #                  not self.instance.A._default is None and \
        #                  not self.instance.A.mutable
        try:
            test = self.instance.A.items()
            # self.assertEqual( type(test), list )
            if self.instance.A._default is None:
                self.validateDict(self.sparse_data.items(), test)
            else:
                self.validateDict(self.data.items(), test)
            self.assertFalse(expectException)
        except ValueError:
            if not expectException:
                raise

    def test_iterkeys(self):
        with LoggingIntercept() as LOG:
            test = self.instance.A.iterkeys()
        self.assertIn("The iterkeys method is deprecated.", LOG.getvalue())
        self.assertEqual(sorted(test), sorted(self.instance.A.keys()))

    def test_itervalues(self):
        with LoggingIntercept() as LOG:
            test = self.instance.A.itervalues()
        self.assertIn("The itervalues method is deprecated.", LOG.getvalue())
        self.assertEqual(list(self.instance.A.values()), list(test))

    def test_iteritems(self):
        with LoggingIntercept() as LOG:
            test = self.instance.A.iteritems()
        self.assertIn("The iteritems method is deprecated.", LOG.getvalue())
        self.assertEqual(list(self.instance.A.items()), list(test))

    def test_sparse_keys(self):
        test = self.instance.A.sparse_keys()
        self.assertEqual(sorted(test), sorted(self.sparse_data.keys()))

    def test_sparse_values(self):
        test = self.instance.A.sparse_values()
        test = zip(self.instance.A.keys(), test)
        self.validateDict(self.sparse_data.items(), test)

    def test_sparse_items(self):
        test = self.instance.A.sparse_items()
        self.validateDict(self.sparse_data.items(), test)

    def test_sparse_iterkeys(self):
        with LoggingIntercept() as LOG:
            test = self.instance.A.sparse_iterkeys()
        self.assertIn("The sparse_iterkeys method is deprecated.", LOG.getvalue())
        self.assertEqual(list(test), list(self.instance.A.sparse_keys()))

    def test_sparse_itervalues(self):
        with LoggingIntercept() as LOG:
            test = self.instance.A.sparse_itervalues()
        self.assertIn("The sparse_itervalues method is deprecated.", LOG.getvalue())
        self.assertEqual(list(test), list(self.instance.A.sparse_values()))

    def test_sparse_iteritems(self):
        with LoggingIntercept() as LOG:
            test = self.instance.A.sparse_iteritems()
        self.assertIn("The sparse_iteritems method is deprecated.", LOG.getvalue())
        self.assertEqual(list(test), list(self.instance.A.sparse_items()))

    def test_extract_values(self):
        if self.instance.A._default is None:
            ref = self.sparse_data
        else:
            ref = self.data
        vals = self.instance.A.extract_values()
        self.assertEqual(ref, vals)
        for k, v in vals.items():
            self.assertIsInstance(v, (float, int))
        with self.assertRaisesRegex(KeyError, '12345.6'):
            vals[12345.6]

    def test_extract_values_sparse(self):
        vals = self.instance.A.extract_values_sparse()
        self.assertEqual(self.sparse_data, vals)
        for k, v in vals.items():
            self.assertIsInstance(v, (float, int))
        with self.assertRaisesRegex(KeyError, '12345.6'):
            vals[12345.6]
        if self.data != self.sparse_data:
            keys = set(self.data) - set(self.sparse_data)
            for key in keys:
                if self.data[key] is NoValue:
                    with self.assertRaisesRegex(KeyError, str(key)):
                        vals[key]
                else:
                    self.assertEqual(self.data[key], vals[key])

    def test_len(self):
        # """Check the use of len"""
        if self.instance.A._default is None:
            self.assertEqual(len(self.instance.A), len(self.sparse_data))
            self.assertEqual(len(list(self.instance.A.keys())), len(self.sparse_data))
        else:
            self.assertEqual(len(self.instance.A), len(self.data))
            self.assertEqual(len(list(self.instance.A.keys())), len(self.data))
        self.assertEqual(
            len(list(self.instance.A.sparse_keys())), len(self.sparse_data)
        )

    def test_index(self):
        # """Check the use of index"""
        self.assertEqual(len(self.instance.A.index_set()), len(list(self.data.keys())))

    def test_get_default(self):
        if len(self.sparse_data) == len(self.data):
            # nothing to test
            return
        idx = list(set(self.data) - set(self.sparse_data))[0]
        expectException = (
            self.instance.A._default is None and not self.instance.A.mutable
        )
        try:
            test = self.instance.A[idx]
            if expectException:
                self.fail("Expected the test to raise an exception")
            self.assertFalse(expectException)
            expectException = self.instance.A._default is None
            try:
                ans = value(test)
                self.assertEqual(
                    ans, value(self.instance.A._default(self.instance.A, None))
                )
                self.assertFalse(expectException)
            except:
                if not expectException:
                    raise
        except ValueError:
            if not expectException:
                raise


class ArrayParam_mutable_sparse_noDefault(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=True, initialize={1: 1.3}, **kwds)

        self.sparse_data = {1: 1.3}
        self.data = {1: 1.3, 3: NoValue}


class ArrayParam_mutable_sparse_intDefault(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, int default
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=True, initialize={1: 1.3}, default=0, **kwds)

        self.sparse_data = {1: 1.3}
        self.data = {1: 1.3, 3: 0}


class ArrayParam_mutable_sparse_floatDefault(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, float default
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=True, initialize={1: 1.3}, default=99.5, **kwds)

        self.sparse_data = {1: 1.3}
        self.data = {1: 1.3, 3: 99.5}


class ArrayParam_mutable_dense_intDefault_scalarInit(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Dense single-index Param, float default, init with scalar
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=True, initialize=1.3, default=99.5, **kwds)

        self.sparse_data = {1: 1.3, 3: 1.3}
        self.data = self.sparse_data


class ArrayParam_mutable_dense_intDefault_scalarParamInit(
    ParamTester, unittest.TestCase
):
    def setUp(self, **kwds):
        #
        # Dense single-index Param, float default, init with scalar
        #
        self.model = AbstractModel()
        self.model.p = Param(initialize=1.3)
        ParamTester.setUp(
            self, mutable=True, initialize=self.model.p, default=99.5, **kwds
        )

        self.sparse_data = {1: 1.3, 3: 1.3}
        self.data = self.sparse_data


class ArrayParam_mutable_dense_intDefault_sparseParamInit(
    ParamTester, unittest.TestCase
):
    def setUp(self, **kwds):
        #
        # Dense single-index Param, float default, init with scalar
        #
        self.model = AbstractModel()
        self.model.p = Param([1, 3], initialize={1: 1.3}, default=9.5)
        ParamTester.setUp(
            self, mutable=True, initialize=self.model.p, default=99.5, **kwds
        )

        self.sparse_data = {1: 1.3, 3: 9.5}
        self.data = self.sparse_data


class ArrayParam_mutable_dense_intDefault_denseParamInit(
    ParamTester, unittest.TestCase
):
    def setUp(self, **kwds):
        #
        # Dense single-index Param, float default, init with scalar
        #
        self.model = AbstractModel()
        self.model.p = Param([1, 3], initialize={1: 1.3, 3: 2.3})
        ParamTester.setUp(
            self, mutable=True, initialize=self.model.p, default=99.5, **kwds
        )

        self.sparse_data = {1: 1.3, 3: 2.3}
        self.data = self.sparse_data


class ArrayParam_mutable_dense_intDefault_dictInit(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        def A_init(model, i):
            return 1.5 + i

        #
        # Dense single-index Param, no default, init with rule
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=True, initialize=A_init, **kwds)

        self.sparse_data = {1: 2.5, 3: 4.5}
        self.data = self.sparse_data


class ArrayParam_mutable_dense_intDefault_ruleInit(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        def A_init(model):
            return {1: 2.5, 3: 4.5}

        #
        # Dense single-index Param, no default, init with rule
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=True, initialize=A_init, **kwds)

        self.sparse_data = {1: 2.5, 3: 4.5}
        self.data = self.sparse_data


class ArrayParam_immutable_sparse_noDefault(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=False, initialize={1: 1.3}, **kwds)

        self.sparse_data = {1: 1.3}
        self.data = {1: 1.3, 3: NoValue}


class ArrayParam_immutable_sparse_intDefault(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, int default
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=False, initialize={1: 1.3}, default=0, **kwds)

        self.sparse_data = {1: 1.3}
        self.data = {1: 1.3, 3: 0}


class ArrayParam_immutable_sparse_floatDefault(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, float default
        #
        self.model = AbstractModel()
        ParamTester.setUp(
            self, mutable=False, initialize={1: 1.3}, default=99.5, **kwds
        )

        self.sparse_data = {1: 1.3}
        self.data = {1: 1.3, 3: 99.5}


class ArrayParam_immutable_dense_intDefault_scalarInit(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Dense single-index Param, float default, init with scalar
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=False, initialize=1.3, default=99.5, **kwds)

        self.sparse_data = {1: 1.3, 3: 1.3}
        self.data = self.sparse_data


class ArrayParam_immutable_dense_intDefault_scalarParamInit(
    ParamTester, unittest.TestCase
):
    def setUp(self, **kwds):
        #
        # Dense single-index Param, float default, init with scalar
        #
        self.model = AbstractModel()
        self.model.p = Param(initialize=1.3)
        ParamTester.setUp(
            self, mutable=False, initialize=self.model.p, default=99.5, **kwds
        )

        self.sparse_data = {1: 1.3, 3: 1.3}
        self.data = self.sparse_data


class ArrayParam_immutable_dense_intDefault_dictInit(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        def A_init(model, i):
            return 1.5 + i

        #
        # Dense single-index Param, no default, init with rule
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=False, initialize=A_init, **kwds)

        self.sparse_data = {1: 2.5, 3: 4.5}
        self.data = self.sparse_data


class ArrayParam_immutable_dense_intDefault_ruleInit(ParamTester, unittest.TestCase):
    def setUp(self, **kwds):
        def A_init(model):
            return {1: 2.5, 3: 4.5}

        #
        # Dense single-index Param, no default, init with rule
        #
        self.model = AbstractModel()
        ParamTester.setUp(self, mutable=False, initialize=A_init, **kwds)

        self.sparse_data = {1: 2.5, 3: 4.5}
        self.data = self.sparse_data


class ArrayParam6(unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Create Model
        #
        self.model = AbstractModel()
        self.repn = '_bogus_'
        self.instance = None

    def tearDown(self):
        self.model = None
        self.instance = None

    def test_index1(self):
        self.model.A = Set(initialize=range(0, 4))

        def B_index(model):
            for i in model.A:
                if i % 2 == 0:
                    yield i

        def B_init(model, i, j):
            if j:
                return 2 + i
            return -(2 + i)

        self.model.B = Param(B_index, [True, False], initialize=B_init)
        self.instance = self.model.create_instance()
        # self.instance.pprint()
        self.assertEqual(
            set(self.instance.B.keys()),
            set([(0, True), (2, True), (0, False), (2, False)]),
        )
        self.assertEqual(self.instance.B[0, True], 2)
        self.assertEqual(self.instance.B[0, False], -2)
        self.assertEqual(self.instance.B[2, True], 4)
        self.assertEqual(self.instance.B[2, False], -4)

    def test_index2(self):
        self.model.A = Set(initialize=range(0, 4))

        @set_options(dimen=3)
        def B_index(model):
            return [(i, 2 * i, i * i) for i in model.A if i % 2 == 0]

        def B_init(model, i, ii, iii, j):
            if j:
                return 2 + i
            return -(2 + i)

        self.model.B = Param(B_index, [True, False], initialize=B_init)
        self.instance = self.model.create_instance()
        # self.instance.pprint()
        self.assertEqual(
            set(self.instance.B.keys()),
            set([(0, 0, 0, True), (2, 4, 4, True), (0, 0, 0, False), (2, 4, 4, False)]),
        )
        self.assertEqual(self.instance.B[0, 0, 0, True], 2)
        self.assertEqual(self.instance.B[0, 0, 0, False], -2)
        self.assertEqual(self.instance.B[2, 4, 4, True], 4)
        self.assertEqual(self.instance.B[2, 4, 4, False], -4)

    def test_index3(self):
        self.model.A = Set(initialize=range(0, 4))

        def B_index(model):
            return [(i, 2 * i, i * i) for i in model.A if i % 2 == 0]

        def B_init(model, i, ii, iii, j):
            if j:
                return 2 + i
            return -(2 + i)

        self.model.B = Param(B_index, [True, False], initialize=B_init)
        # In the set rewrite, the following now works!
        # try:
        #     self.instance = self.model.create_instance()
        #     self.fail("Expected ValueError because B_index returns a tuple")
        # except ValueError:
        #     pass
        self.instance = self.model.create_instance()
        self.assertEqual(
            set(self.instance.B.keys()),
            set([(0, 0, 0, True), (2, 4, 4, True), (0, 0, 0, False), (2, 4, 4, False)]),
        )
        self.assertEqual(self.instance.B[0, 0, 0, True], 2)
        self.assertEqual(self.instance.B[0, 0, 0, False], -2)
        self.assertEqual(self.instance.B[2, 4, 4, True], 4)
        self.assertEqual(self.instance.B[2, 4, 4, False], -4)

    def test_index4(self):
        self.model.A = Set(initialize=range(0, 4))

        @set_options(within=Integers)
        def B_index(model):
            return [i / 2.0 for i in model.A]

        def B_init(model, i, j):
            if j:
                return 2 + i
            return -(2 + i)

        self.model.B = Param(B_index, [True, False], initialize=B_init)
        try:
            self.instance = self.model.create_instance()
            self.fail(
                "Expected ValueError because B_index returns invalid index values"
            )
        except ValueError:
            pass

    def test_dimen1(self):
        model = AbstractModel()
        model.A = Set(dimen=2, initialize=[(1, 2), (3, 4)])
        model.B = Set(dimen=3, initialize=[(1, 1, 1), (2, 2, 2), (3, 3, 3)])
        model.C = Set(dimen=1, initialize=[9, 8, 7, 6, 5])
        model.x = Param(model.A, model.B, model.C, initialize=-1)
        # model.y = Param(model.B, initialize=(1,1))
        model.y = Param(model.B, initialize=1)
        instance = model.create_instance()
        self.assertEqual(instance.x.dim(), 6)
        self.assertEqual(instance.y.dim(), 3)

    def test_setitem(self):
        model = ConcreteModel()
        model.a = Set(initialize=[1, 2, 3])
        model.b = Set(initialize=['a', 'b', 'c'])
        model.c = model.b * model.b
        model.p = Param(
            model.a, model.c, within=NonNegativeIntegers, default=0, mutable=True
        )
        model.p[1, 'a', 'b'] = 1
        model.p[1, ('a', 'b')] = 1
        model.p[(1, 'b'), 'b'] = 1
        try:
            model.p[1, 5, 7] = 1
            self.fail("Expected KeyError")
        except KeyError:
            pass


class ScalarTester(ParamTester):
    def setUp(self, **kwds):
        #
        # "Sparse" scalar Param, no default
        #
        self.model.Z = Set(initialize=[1, 3])
        self.model.A = Param(**kwds)
        self.instance = self.model.create_instance()
        # self.instance.pprint()

        self.expectTextDomainError = False
        self.expectNegativeDomainError = False

    def test_value_scalar(self):
        # """Check the value of the parameter"""
        if self.data.get(None, NoValue) is NoValue:
            if self.instance.A.mutable:
                msg = "The Param value is currently set to an invalid value."
                with self.assertRaisesRegex(ValueError, msg):
                    value(self.instance.A)
            else:
                msg = "The Param value is undefined and no default value is specified"
                with self.assertRaisesRegex(ValueError, msg):
                    value(self.instance.A)
        else:
            val = self.data[None]
            tmp = value(self.instance.A)
            self.assertEqual(type(tmp), type(val))
            self.assertEqual(tmp, val)
            self.assertIsInstance(val, (int, float))

    def test_cast_to_number(self):
        if self.instance.A.mutable:
            msg = r"Implicit conversion of Pyomo numeric value \(A\) to "
            with self.assertRaisesRegex(TypeError, msg + 'float'):
                float(self.instance.A)
            with self.assertRaisesRegex(TypeError, msg + 'int'):
                int(self.instance.A)
        elif self.data.get(None, NoValue) is NoValue:
            msg = "The Param value is undefined and no default value is specified"
            with self.assertRaisesRegex(ValueError, msg):
                float(self.instance.A)
            with self.assertRaisesRegex(ValueError, msg):
                int(self.instance.A)
        else:
            val = self.data[None]
            tmp = float(self.instance.A)
            self.assertEqual(tmp, val)
            self.assertIs(type(tmp), float)
            tmp = int(self.instance.A)
            self.assertEqual(tmp, int(val))
            self.assertIs(type(tmp), int)

    def test_call(self):
        # """Check the use of the __call__ method"""
        if (
            self.sparse_data.get(None, 0) is NoValue
            or self.data.get(None, NoValue) is NoValue
        ):  # not self.sparse_data:
            if self.instance.A.mutable:
                msg = "The Param value is currently set to an invalid value."
            else:
                msg = "The Param value is undefined and no default value is specified"
            with self.assertRaisesRegex(ValueError, msg):
                self.instance.A(),
        else:
            self.assertEqual(self.instance.A(), self.data[None])

    def test_get_valueattr(self):
        self.assertEqual(self.instance.A._value, self.sparse_data.get(None, NoValue))
        if self.data.get(None, 0) is NoValue:  # not self.sparse_data:
            if self.instance.A.mutable:
                msg = "The Param value is currently set to an invalid value."
            else:
                msg = "The Param value is undefined and no default value is specified"
            with self.assertRaisesRegex(ValueError, msg):
                self.instance.A.value
        else:
            self.assertEqual(self.instance.A.value, self.data[None])

    def test_set_valueattr(self):
        if self.instance.A.mutable:
            self.instance.A.value = 4.3
            self.assertEqual(self.instance.A.value, 4.3)
            self.assertEqual(self.instance.A(), 4.3)
        else:
            with self.assertRaisesRegex(
                TypeError, "Attempting to set the value of the immutable parameter A"
            ):
                self.instance.A.value = 4.3

    def test_set_value(self):
        if self.instance.A.mutable:
            self.instance.A = 4.3
            self.assertEqual(self.instance.A.value, 4.3)
            self.assertEqual(self.instance.A(), 4.3)
        else:
            with self.assertRaisesRegex(
                TypeError, "Attempting to set the value of the immutable parameter A"
            ):
                self.instance.A = 4.3

    def test_is_indexed(self):
        self.assertFalse(self.instance.A.is_indexed())

    def test_dim(self):
        # """Check the use of dim"""
        self.assertEqual(self.instance.A.dim(), 0)

    def test_extract_values(self):
        if self.instance.A._default is None:
            ref = self.sparse_data
        else:
            ref = self.data
        vals = self.instance.A.extract_values()
        self.assertEqual(ref, vals)
        for k, v in vals.items():
            self.assertIsInstance(v, (float, int))

    def test_extract_values_sparse(self):
        vals = self.instance.A.extract_values_sparse()
        self.assertEqual(self.sparse_data, vals)
        for k, v in vals.items():
            self.assertIsInstance(v, (float, int))


class ScalarParam_immutable_noDefault(ScalarTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ScalarTester.setUp(self, mutable=False, **kwds)

        self.sparse_data = {}
        self.data = {None: NoValue}


class ScalarParam_immutable_init(ScalarTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ScalarTester.setUp(self, mutable=False, initialize=1.3, **kwds)

        self.sparse_data = {None: 1.3}
        self.data = {None: 1.3}


class ScalarParam_immutable_floatDefault(ScalarTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ScalarTester.setUp(self, mutable=False, default=1.3, **kwds)

        self.sparse_data = {}
        self.data = {None: 1.3}


class ScalarParam_mutable_noDefault(ScalarTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ScalarTester.setUp(self, mutable=True, **kwds)

        self.sparse_data = {}
        self.data = {None: NoValue}


class ScalarParam_mutable_init(ScalarTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ScalarTester.setUp(self, mutable=True, initialize=1.3, **kwds)

        self.sparse_data = {None: 1.3}
        self.data = {None: 1.3}


class ScalarParam_mutable_floatDefault(ScalarTester, unittest.TestCase):
    def setUp(self, **kwds):
        #
        # Sparse single-index Param, no default
        #
        self.model = AbstractModel()
        ScalarTester.setUp(self, mutable=True, default=1.3, **kwds)

        self.sparse_data = {}
        self.data = {None: 1.3}


class TestIO(unittest.TestCase):
    def setUp(self):
        #
        # Create Model
        #
        self.model = AbstractModel()
        self.instance = None

    def tearDown(self):
        if os.path.exists("param.dat"):
            os.remove("param.dat")
        self.model = None
        self.instance = None

    def test_io1(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("param A := 3.3;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.A = Param()
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(value(self.instance.A), 3.3)

    def test_io2(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("set Z := 1 3 5;\n")
        OUTPUT.write("param A :=\n")
        OUTPUT.write("1 2.2\n")
        OUTPUT.write("3 2.3\n")
        OUTPUT.write("5 2.5;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.Z = Set()
        self.model.A = Param(self.model.Z)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(len(self.instance.A), 3)

    def test_io3(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("set Z := 1 3 5;\n")
        OUTPUT.write("param : A B :=\n")
        OUTPUT.write("1 2.2 3.3\n")
        OUTPUT.write("3 2.3 3.4\n")
        OUTPUT.write("5 2.5 3.5;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.Z = Set()
        self.model.A = Param(self.model.Z)
        self.model.B = Param(self.model.Z)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(len(self.instance.A), 3)
        self.assertEqual(len(self.instance.B), 3)
        self.assertEqual(self.instance.B[5], 3.5)

    def test_io4(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("set Z := A1 A2 A3;\n")
        OUTPUT.write("set Y := 1 2 3;\n")
        OUTPUT.write("param A: A1 A2 A3 :=\n")
        OUTPUT.write("1 1.3 2.3 3.3\n")
        OUTPUT.write("2 1.4 2.4 3.4\n")
        OUTPUT.write("3 1.5 2.5 3.5\n")
        OUTPUT.write(";\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.Z = Set()
        self.model.Y = Set()
        self.model.A = Param(self.model.Y, self.model.Z)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(len(self.instance.Y), 3)
        self.assertEqual(len(self.instance.Z), 3)
        self.assertEqual(len(self.instance.A), 9)
        self.assertEqual(self.instance.A[1, 'A2'], 2.3)

    def test_io5(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("set Z := A1 A2 A3;\n")
        OUTPUT.write("set Y := 1 2 3;\n")
        OUTPUT.write("param A (tr): A1 A2 A3 :=\n")
        OUTPUT.write("1 1.3 2.3 3.3\n")
        OUTPUT.write("2 1.4 2.4 3.4\n")
        OUTPUT.write("3 1.5 2.5 3.5\n")
        OUTPUT.write(";\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.Z = Set()
        self.model.Y = Set()
        self.model.A = Param(self.model.Z, self.model.Y)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(len(self.instance.Y), 3)
        self.assertEqual(len(self.instance.Z), 3)
        self.assertEqual(len(self.instance.A), 9)
        self.assertEqual(self.instance.A['A2', 1], 2.3)

    def test_io6(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("set Z := 1 3 5;\n")
        OUTPUT.write("param A default 0.0 :=\n")
        OUTPUT.write("1 2.2\n")
        OUTPUT.write("3 .\n")
        OUTPUT.write("5 2.5;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.Z = Set()
        self.model.A = Param(self.model.Z)
        self.instance = self.model.create_instance("param.dat")
        # self.instance.pprint()
        self.assertEqual(len(self.instance.A), 3)
        self.assertEqual(self.instance.A[3], 0.0)

    def test_io7(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("param A := True;\n")
        OUTPUT.write("param B := False;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.A = Param(within=Boolean)
        self.model.B = Param(within=Boolean)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(value(self.instance.A), True)
        self.assertEqual(value(self.instance.B), False)

    def test_io8(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("param : A : B :=\n")
        OUTPUT.write("\"A\" 3.3\n")
        OUTPUT.write("\"B\" 3.4\n")
        OUTPUT.write("\"C\" 3.5;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.A = Set()
        self.model.B = Param(self.model.A)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(set(self.instance.A.data()), set(['A', 'B', 'C']))

    def test_io9(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("param : A : B :=\n")
        OUTPUT.write("\"A\" 0.1\n")
        OUTPUT.write("\"B\" 1e-1\n")
        OUTPUT.write("\"b\" 1.4e-1\n")
        OUTPUT.write("\"C\" 1E-1\n")
        OUTPUT.write("\"c\" 1.4E-1\n")
        OUTPUT.write("\"D\" 1E+1\n")
        OUTPUT.write("\"d\" 1.4E+1\n")
        OUTPUT.write("\"AA\" -0.1\n")
        OUTPUT.write("\"BB\" -1e-1\n")
        OUTPUT.write("\"bb\" -1.4e-1\n")
        OUTPUT.write("\"CC\" -1E-1\n")
        OUTPUT.write("\"cc\" -1.4E-1\n")
        OUTPUT.write("\"DD\" -1E+1\n")
        OUTPUT.write("\"dd\" -1.4E+1;\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.A = Set()
        self.model.B = Param(self.model.A)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(self.instance.B['A'], 0.1)
        self.assertEqual(self.instance.B['B'], 0.1)
        self.assertEqual(self.instance.B['b'], 0.14)
        self.assertEqual(self.instance.B['C'], 0.1)
        self.assertEqual(self.instance.B['c'], 0.14)
        self.assertEqual(self.instance.B['D'], 10)
        self.assertEqual(self.instance.B['d'], 14)
        self.assertEqual(self.instance.B['AA'], -0.1)
        self.assertEqual(self.instance.B['BB'], -0.1)
        self.assertEqual(self.instance.B['bb'], -0.14)
        self.assertEqual(self.instance.B['CC'], -0.1)
        self.assertEqual(self.instance.B['cc'], -0.14)
        self.assertEqual(self.instance.B['DD'], -10)
        self.assertEqual(self.instance.B['dd'], -14)

    def test_io10(self):
        OUTPUT = open("param.dat", "w")
        OUTPUT.write("data;\n")
        OUTPUT.write("set A1 := a b c d e f g h i j k l ;\n")
        OUTPUT.write("set A2 := 2 4 6 ;\n")
        OUTPUT.write("param B :=\n")
        OUTPUT.write(" [*,2,*] a b 1 c d 2 e f 3\n")
        OUTPUT.write(" [*,4,*] g h 4 i j 5\n")
        OUTPUT.write(" [*,6,*] k l 6\n")
        OUTPUT.write(";\n")
        OUTPUT.write("end;\n")
        OUTPUT.close()
        self.model.A1 = Set()
        self.model.A2 = Set()
        self.model.B = Param(self.model.A1, self.model.A2, self.model.A1)
        self.instance = self.model.create_instance("param.dat")
        self.assertEqual(
            set(self.instance.B.sparse_keys()),
            set(
                [
                    ('e', 2, 'f'),
                    ('c', 2, 'd'),
                    ('a', 2, 'b'),
                    ('i', 4, 'j'),
                    ('g', 4, 'h'),
                    ('k', 6, 'l'),
                ]
            ),
        )


class TestParamConditional(unittest.TestCase):
    def setUp(self):
        self.model = AbstractModel()

    def tearDown(self):
        self.model = None

    def test_if_const_param_1value(self):
        self.model.p = Param(initialize=1.0)
        with self.assertRaisesRegex(
            PyomoException,
            r"Cannot convert non-constant Pyomo " r"numeric value \(p\) to bool",
        ):
            if self.model.p:
                pass
        instance = self.model.create_instance()
        if instance.p:
            pass
        else:
            self.fail("Wrong condition value")

    def test_if_const_param_0value(self):
        self.model.p = Param(initialize=0.0)
        with self.assertRaisesRegex(
            PyomoException,
            r"Cannot convert non-constant Pyomo " r"numeric value \(p\) to bool",
        ):
            if self.model.p:
                pass
        instance = self.model.create_instance()
        if instance.p:
            self.fail("Wrong condition value")
        else:
            pass


class MiscParamTests(unittest.TestCase):
    def test_constructor(self):
        a = Param(name="a")
        try:
            b = Param(foo="bar")
            self.fail("Cannot pass in 'foo' as an option to Param")
        except ValueError:
            pass
        model = AbstractModel()
        model.b = Param(initialize=[1, 2, 3])
        try:
            model.c = Param(model.b)
            self.fail("Can't index a parameter with a parameter")
        except TypeError:
            pass
        #
        model = AbstractModel()
        model.a = Param(initialize={None: 3.3})
        instance = model.create_instance()

    def test_rule_args(self):
        m = ConcreteModel()

        @m.Param([1, 2, 3], multiplier=5)
        def p(m, i, multiplier):
            return i * multiplier

        self.assertEqual(m.p[1], 5)
        self.assertEqual(m.p[2], 10)
        self.assertEqual(m.p[3], 15)

    def test_empty_index(self):
        # Verify that we can initialize a parameter with an empty set.
        model = ConcreteModel()
        model.A = Set()

        def rule(model, i):
            return 0.0

        model.p = Param(model.A, initialize=rule)

    def test_invalid_default(self):
        # Verify that we can initialize a parameter with an empty set.
        model = ConcreteModel()
        with self.assertRaisesRegex(
            ValueError,
            r'Default value \(-1\) is not valid for '
            r'Param p domain NonNegativeIntegers',
        ):
            model.p = Param(default=-1, within=NonNegativeIntegers)

    def test_default_getter(self):
        # Verify that we can initialize a parameter with an empty set.
        m = ConcreteModel()
        m.p = Param(mutable=True)
        # No default returns NoValue
        self.assertIs(m.p.default(), NoValue)
        # Constant default returns the constant (either numeric
        # constant, or a constant function)
        m.p.set_default(1)
        self.assertEqual(m.p.default(), 1)

        def foo(m):
            return 10

        m.p.set_default(foo)
        self.assertEqual(m.p.default(), 10)

        # Other functions / values return an initializer
        def foo(m, i):
            return 20

        m.p.set_default(foo)
        self.assertIsInstance(m.p.default(), InitializerBase)
        m.p.set_default({1: 2, 3: 4})
        self.assertIsInstance(m.p.default(), InitializerBase)

    def test_default_passed_block(self):
        # This tests some bugs reported in #4163
        m = ConcreteModel()

        recorder = []

        def default_rule(m):
            recorder.append(m)
            return len(recorder)

        m.p = Param([1, 2], default=default_rule)
        # Constructing a param with a constant rule should call the rule
        self.assertEqual(len(recorder), 1)
        self.assertIs(recorder[-1], m)
        # Requesting the default should, too
        self.assertEqual(m.p.default(), 2)
        self.assertEqual(len(recorder), 2)
        self.assertIs(recorder[-1], m)
        # as does pprint
        buf = StringIO()
        m.p.pprint(ostream=buf)
        self.assertEqual(
            """
p : Size=2, Index={1, 2}, Domain=Any, Default=3, Mutable=False
    Key : Value""".strip(),
            buf.getvalue().strip(),
        )
        self.assertEqual(len(recorder), 3)
        self.assertIs(recorder[-1], m)

    def test_invalid_data(self):
        # Verify that we can initialize a parameter with an empty set.
        model = AbstractModel()
        model.p = Param()
        with self.assertRaisesRegex(
            ValueError, r'Attempting to initialize parameter=p with data=\[\]'
        ):
            model.create_instance(data={None: {'p': []}})

    def test_param_validate(self):
        """Test Param `validate` and `within` throw ValueError when not valid.

        The `within` argument will catch the ValueError, log extra information
        with of an "ERROR" message, and reraise the ValueError.

        1. Immutable Param (unindexed)
        2. Immutable Param (indexed)
        3. Immutable Param (arbitrary validation rule)
        4. Mutable Param (unindexed)
        5. Mutable Param (indexed)
        6. Mutable Param (arbitrary validation rule)
        """

        def validation_rule(model, value):
            """Arbitrary validation rule that always returns False."""
            return False

        # 1. Immutable Param (unindexed)
        with self.assertRaisesRegex(ValueError, "Value not in parameter domain"):
            m = ConcreteModel()
            m.p1 = Param(initialize=-3, within=NonNegativeReals)

        # 2. Immutable Param (indexed)
        with self.assertRaisesRegex(ValueError, "Value not in parameter domain"):
            m = ConcreteModel()
            m.A = RangeSet(1, 2)
            m.p2 = Param(m.A, initialize=-3, within=NonNegativeReals)

        # 3. Immutable Param (arbitrary validation rule)
        with self.assertRaisesRegex(ValueError, "Invalid parameter value"):
            m = ConcreteModel()
            m.p5 = Param(initialize=1, validate=validation_rule)

        # 4. Mutable Param (unindexed)
        with self.assertRaisesRegex(ValueError, "Value not in parameter domain"):
            m = ConcreteModel()
            m.p3 = Param(within=NonNegativeReals, mutable=True)
            m.p3 = -3

        # 5. Mutable Param (indexed)
        with self.assertRaisesRegex(ValueError, "Value not in parameter domain"):
            m = ConcreteModel()
            m.A = RangeSet(1, 2)
            m.p4 = Param(m.A, within=NonNegativeReals, mutable=True)
            m.p4[1] = -3

        # 6. Mutable Param (arbitrary validation rule)
        with self.assertRaisesRegex(ValueError, "Invalid parameter value"):
            m = ConcreteModel()
            m.p6 = Param(mutable=True, validate=validation_rule)
            m.p6 = 1

        # If we initialize a mutable Param and override it with data
        # that is not valid, the param should be left with the original
        # valid value
        a = AbstractModel()
        a.p = Param(within=NonNegativeReals)
        a.p = 1
        with self.assertRaisesRegex(ValueError, "Value not in parameter domain"):
            a.p = -2
        with self.assertRaisesRegex(RuntimeError, "Value not in parameter domain"):
            m = a.create_instance({None: {'p': {None: -1}}})
        m = a.create_instance()
        self.assertEqual(value(m.p), 1)

    def test_get_uninitialized(self):
        model = AbstractModel()
        model.a = Param()
        model.b = Set(initialize=[1, 2, 3])
        model.c = Param(model.b, initialize=2, within=Reals)

        instance = model.create_instance()
        # Test that value(instance.a) throws ValueError
        self.assertRaises(ValueError, value, instance.a)
        #
        # GAH: commenting out this check, other components
        #      (like Var) do not raise a ValueError
        #
        # Test that instance.a() throws ValueError
        # self.assertRaises(ValueError, instance.a)

    def test_indexOverRange_abstract(self):
        model = AbstractModel()
        model.p = Param(range(1, 3), range(2), initialize=1.0)
        inst = model.create_instance()
        self.assertEqual(sorted(inst.p.keys()), [(1, 0), (1, 1), (2, 0), (2, 1)])
        self.assertEqual(inst.p[1, 0], 1.0)
        self.assertRaises(KeyError, inst.p.__getitem__, (0, 0))

    def test_indexOverRange_concrete(self):
        inst = ConcreteModel()
        inst.p = Param(range(1, 3), range(2), initialize=1.0)
        self.assertEqual(sorted(inst.p.keys()), [(1, 0), (1, 1), (2, 0), (2, 1)])
        self.assertEqual(inst.p[1, 0], 1.0)
        self.assertRaises(KeyError, inst.p.__getitem__, (0, 0))

    def test_get_set(self):
        model = AbstractModel()
        model.a = Param(initialize=2, mutable=True)
        model.b = Set(initialize=[1, 2, 3])
        model.c = Param(model.b, initialize=2, within=Reals, mutable=True)
        # try:
        # model.a.value = 3
        # self.fail("can't set the value of an uninitialized parameter")
        # except AttributeError:
        # pass
        instance = model.create_instance()
        instance.a.value = 3
        # try:
        # instance.a.default='2'
        # self.fail("can't set a bad default value")
        # except ValueError:
        # pass
        self.assertEqual(2 in instance.c, True)

        try:
            instance.a[1] = 3
            self.fail("can't index a scalar parameter")
        except KeyError:
            pass
        try:
            instance.c[4] = 3
            self.fail("can't index a parameter with a bad index")
        except KeyError:
            pass
        try:
            instance.c[3] = 'a'
            self.fail("can't set a parameter with a bad value")
        except ValueError:
            pass
        # check that the value was preserved
        self.assertEqual(value(instance.c[3]), 2)

    def test_iter(self):
        model = AbstractModel()
        model.b = Set(initialize=[1, 2, 3])
        model.c = Param(model.b, initialize=2)
        instance = model.create_instance()
        for i in instance.c:
            self.assertEqual(i in instance.c, True)

    def test_valid(self):
        def d_valid(model, a):
            return True

        def e_valid(model, a, i, j):
            return True

        model = AbstractModel()
        model.b = Set(initialize=[1, 3, 5])
        model.c = Param(initialize=2, within=None)
        model.d = Param(initialize=(2, 3), validate=d_valid)
        model.e = Param(model.b, model.b, initialize={(1, 1): (2, 3)}, validate=e_valid)
        instance = model.create_instance()
        # instance.e.check_values()
        # try:
        # instance.c.value = 'b'
        # self.fail("can't have a non-numerical parameter")
        # except ValueError:
        # pass

    def test_nonnumeric(self):
        m = ConcreteModel()
        m.p = Param(mutable=True)
        m.p = 'hi'
        buf = StringIO()
        m.p.pprint(ostream=buf)
        self.assertEqual(
            buf.getvalue().strip(),
            """
p : Size=1, Index=None, Domain=Any, Default=None, Mutable=True
    Key  : Value
    None :    hi
            """.strip(),
        )
        m.q = Param(Any, mutable=True)
        m.q[1] = None
        m.q[2]
        m.q['a'] = 'b'
        buf = StringIO()
        m.q.pprint()
        m.q.pprint(ostream=buf)
        self.assertEqual(
            buf.getvalue().strip(),
            """
q : Size=3, Index=Any, Domain=Any, Default=None, Mutable=True
    Key : Value
      1 : None
      2 : <class 'pyomo.core.base.param.Param.NoValue'>
      a : b
            """.strip(),
        )

    def test_domain_deprecation(self):
        m = ConcreteModel()
        log = StringIO()
        with LoggingIntercept(log, 'pyomo.core'):
            m.p = Param(mutable=True)
            m.p = 10
        self.assertEqual(log.getvalue(), "")
        self.assertEqual(value(m.p), 10)

        with LoggingIntercept(log, 'pyomo.core'):
            m.p = 'a'
        self.assertIn(
            "The default domain for Param objects is 'Any'",
            log.getvalue().replace('\n', ' '),
        )
        self.assertIn(
            "DEPRECATED: Param 'p' declared with an implicit domain of 'Any'",
            log.getvalue().replace('\n', ' '),
        )
        self.assertEqual(value(m.p), 'a')

        m.b = Block()
        m.b.q = Param()
        buf = StringIO()
        m.b.q.pprint(ostream=buf)
        self.assertEqual(
            buf.getvalue().strip(),
            """
q : Size=0, Index=None, Domain=Any, Default=None, Mutable=False
    Key : Value
            """.strip(),
        )

        i = m.clone()
        self.assertIsNot(m.p.domain, i.p.domain)
        self.assertIs(m.p.domain._owner(), m.p)
        self.assertIs(i.p.domain._owner(), i.p)

    def test_domain_set_initializer(self):
        m = ConcreteModel()
        m.I = Set(initialize=[1, 2, 3])
        param_vals = {1: 1, 2: 1, 3: -1}
        m.p = Param(m.I, initialize=param_vals, domain={-1, 1})
        self.assertIsInstance(m.p.domain, SetData)

    @unittest.skipUnless(pint_available, "units test requires pint module")
    def test_set_value_units(self):
        m = ConcreteModel()
        m.p = Param(units=units.g)
        m.p = 5
        self.assertEqual(value(m.p), 5)
        m.p = 6 * units.g
        self.assertEqual(value(m.p), 6)
        m.p = 7 * units.kg
        self.assertEqual(value(m.p), 7000)
        with self.assertRaises(UnitsError):
            m.p = 1 * units.s

        out = StringIO()
        m.pprint(ostream=out)
        self.assertEqual(
            out.getvalue().strip(),
            """
1 Param Declarations
    p : Size=1, Index=None, Domain=Any, Default=None, Mutable=True, Units=g
        Key  : Value
        None : 7000.0

1 Declarations: p
        """.strip(),
        )

    @unittest.skipUnless(pint_available, "units test requires pint module")
    def test_units_and_mutability(self):
        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(units=units.g)
        self.assertEqual(LOG.getvalue(), "")
        self.assertTrue(m.p.mutable)
        with LoggingIntercept() as LOG:
            m.q = Param(units=units.g, mutable=True)
        self.assertEqual(LOG.getvalue(), "")
        self.assertTrue(m.q.mutable)
        with LoggingIntercept() as LOG:
            m.r = Param(units=units.g, mutable=False)
        self.assertEqual(
            LOG.getvalue(),
            "Params with units must be mutable.  Converting Param 'r' to mutable.\n",
        )
        self.assertTrue(m.r.mutable)

    def test_scalar_get_mutable_when_not_present(self):
        m = ConcreteModel()
        m.p = Param(mutable=True)
        self.assertEqual(m.p._data, {})
        m.x_p = Var(bounds=(0, m.p))
        self.assertEqual(m.p._data, {})
        self.assertIs(m.p[None], m.p)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p._data[None], m.p)
        m.p = 10
        self.assertEqual(m.x_p.bounds, (0, 10))
        m.p = 20
        self.assertEqual(m.x_p.bounds, (0, 20))

    def test_scalar_set_mutable_when_not_present(self):
        m = ConcreteModel()
        m.p = Param(mutable=True)
        self.assertEqual(m.p._data, {})
        m.p = 10
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p._data[None], m.p)
        m.x_p = Var(bounds=(0, m.p))
        self.assertEqual(m.x_p.bounds, (0, 10))
        m.p = 20
        self.assertEqual(m.x_p.bounds, (0, 20))

    def test_nonfinite_pprint(self):
        m = ConcreteModel()

        # Test from #3379
        m.p = Param(Any, default=1)
        self.assertEqual(m.p['foo'], 1)
        OUT = StringIO()
        m.p.pprint(OUT)
        self.assertEqual(
            OUT.getvalue(),
            "p : Size=inf, Index=Any, Domain=Any, Default=1, Mutable=False\n"
            "    Key : Value\n",
        )

        # Other useful checks
        m.q = Param(Any, default=1, initialize={1: 2, 'a': 3, 'bb': 4})
        OUT = StringIO()
        m.q.pprint(OUT)
        self.assertEqual(
            OUT.getvalue(),
            "q : Size=inf, Index=Any, Domain=Any, Default=1, Mutable=False\n"
            "    Key : Value\n"
            "      1 :     2\n"
            "      a :     3\n"
            "     bb :     4\n",
        )

        m.r = Param(Any, initialize={1: 2, 'a': 3, 'bb': 4})
        OUT = StringIO()
        m.r.pprint(OUT)
        self.assertEqual(
            OUT.getvalue(),
            "r : Size=3, Index=Any, Domain=Any, Default=None, Mutable=False\n"
            "    Key : Value\n"
            "      1 :     2\n"
            "      a :     3\n"
            "     bb :     4\n",
        )

        # Other useful (mutable) checks
        m.q = Param(Any, default=1, mutable=True, initialize={1: 2, 'a': 3, 'bb': 4})
        OUT = StringIO()
        m.q.pprint(OUT)
        self.assertEqual(
            OUT.getvalue(),
            "q : Size=inf, Index=Any, Domain=Any, Default=1, Mutable=True\n"
            "    Key : Value\n"
            "      1 :     2\n"
            "      a :     3\n"
            "     bb :     4\n",
        )

        m.r = Param(Any, mutable=True, initialize={1: 2, 'a': 3, 'bb': 4})
        OUT = StringIO()
        m.r.pprint(OUT)
        self.assertEqual(
            OUT.getvalue(),
            "r : Size=3, Index=Any, Domain=Any, Default=None, Mutable=True\n"
            "    Key : Value\n"
            "      1 :     2\n"
            "      a :     3\n"
            "     bb :     4\n",
        )

        # Test a default callback function
        m.s = Param(Any, mutable=True, initialize={1: 2}, default=lambda m, i: i)
        OUT = StringIO()
        m.s.pprint(OUT)
        self.assertEqual(
            OUT.getvalue(),
            "s : Size=inf, Index=Any, Domain=Any, Default=(function), Mutable=True\n"
            "    Key : Value\n"
            "      1 :     2\n",
        )

    def test_invalid_exception_argument(self):
        m = ConcreteModel()
        m.p = Param(initialize=7, mutable=True)
        m.indexed = Param([1, 2], initialize={1: 3, 2: 4}, mutable=True)
        with self.assertRaisesRegex(
            ValueError,
            r"Param 'p' was called with a non-bool argument for 'exception': "
            r"p \+ 2",
        ):
            m.p(m.p + 2)

        with self.assertRaisesRegex(
            ValueError,
            r"Param 'indexed\[1\]' was called with a non-bool argument for "
            r"'exception': 3.2",
        ):
            m.indexed[1](3.2)


def createNonIndexedParamMethod(func, init_xy, new_xy, tol=1e-10):
    def testMethod(self):
        model = ConcreteModel()
        model.Q1 = Param(initialize=init_xy[0], mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=func(model.Q1) <= model.x)

        self.assertAlmostEqual(init_xy[1], value(model.CON[None].lower), delta=1e-10)

        model.Q1 = new_xy[0]

        self.assertAlmostEqual(new_xy[1], value(model.CON[None].lower), delta=tol)

    return testMethod


def createIndexedParamMethod(func, init_xy, new_xy, tol=1e-10):
    def testMethod(self):
        model = ConcreteModel()
        model.P = Param([1, 2], initialize=init_xy[0], mutable=True)
        model.Q = Param([1, 2], default=init_xy[0], mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = init_xy[0]
        model.R[2] = init_xy[0]
        model.x = Var()
        model.CON1 = Constraint(expr=func(model.P[1]) <= model.x)
        model.CON2 = Constraint(expr=func(model.Q[1]) <= model.x)
        model.CON3 = Constraint(expr=func(model.R[1]) <= model.x)

        self.assertAlmostEqual(init_xy[1], value(model.CON1[None].lower), delta=tol)
        self.assertAlmostEqual(init_xy[1], value(model.CON2[None].lower), delta=tol)
        self.assertAlmostEqual(init_xy[1], value(model.CON3[None].lower), delta=tol)

        model.P[1] = new_xy[0]
        model.Q[1] = new_xy[0]
        model.R[1] = new_xy[0]

        self.assertAlmostEqual(new_xy[1], value(model.CON1[None].lower), delta=tol)
        self.assertAlmostEqual(new_xy[1], value(model.CON2[None].lower), delta=tol)
        self.assertAlmostEqual(new_xy[1], value(model.CON3[None].lower), delta=tol)

    return testMethod


def assignTestsNonIndexedParamTests(cls, problem_list):
    for val in problem_list:
        attrName = 'test_mutable_' + val[0] + '_expr'
        setattr(
            cls,
            attrName,
            createNonIndexedParamMethod(globals()[val[0]], val[1], val[2]),
        )


def assignTestsIndexedParamTests(cls, problem_list):
    for val in problem_list:
        attrName = 'test_mutable_' + val[0] + '_expr'
        setattr(
            cls, attrName, createIndexedParamMethod(globals()[val[0]], val[1], val[2])
        )


intrinsic_test_list = [
    ('sin', (0.0, 0.0), (math.pi / 2.0, 1.0)),
    ('cos', (0.0, 1.0), (math.pi / 2.0, 0.0)),
    ('log', (1.0, 0.0), (math.e, 1.0)),
    ('log10', (1.0, 0.0), (10.0, 1.0)),
    ('tan', (0.0, 0.0), (math.pi / 4.0, 1.0)),
    ('cosh', (0.0, 1.0), (math.acosh(1.5), 1.5)),
    ('sinh', (0.0, 0.0), (math.asinh(0.5), 0.5)),
    ('tanh', (0.0, 0.0), (math.atanh(0.8), 0.8)),
    ('asin', (0.0, 0.0), (math.sin(1.0), 1.0)),
    ('acos', (1.0, 0.0), (math.cos(1.0), 1.0)),
    ('atan', (0.0, 0.0), (math.tan(1.0), 1.0)),
    ('exp', (0.0, 1.0), (math.log(2), 2.0)),
    ('sqrt', (1.0, 1.0), (4.0, 2.0)),
    ('asinh', (0.0, 0.0), (math.sinh(2.0), 2.0)),
    ('acosh', (1.0, 0.0), (math.cosh(2.0), 2.0)),
    ('atanh', (0.0, 0.0), (math.tanh(2.0), 2.0)),
    ('ceil', (0.5, 1.0), (1.5, 2.0)),
    ('floor', (0.5, 0.0), (1.5, 1.0)),
]


class MiscNonIndexedParamBehaviorTests(unittest.TestCase):
    # Test that non-indexed params are mutable
    def test_mutable_self(self):
        model = ConcreteModel()
        model.Q = Param(initialize=0.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=model.Q <= model.x)

        self.assertEqual(0.0, value(model.CON[None].lower))

        model.Q = 1.0

        self.assertEqual(1.0, value(model.CON[None].lower))

    # Test that display actually displays the correct param value
    def test_mutable_display(self):
        model = ConcreteModel()
        model.Q = Param(initialize=0.0, mutable=True)
        self.assertEqual(model.Q.value, 0.0)
        # print model.Q._data
        # print value(model.Q)
        f = StringIO()
        display(model.Q, f)
        tmp = f.getvalue().splitlines()
        val = float(tmp[-1].split(':')[-1].strip())
        self.assertEqual(model.Q.value, val)

        model.Q = 1.0
        self.assertEqual(model.Q.value, 1.0)
        f = StringIO()
        display(model.Q, f)
        tmp = f.getvalue().splitlines()
        val = float(tmp[-1].split(':')[-1].strip())
        self.assertEqual(model.Q.value, val)

    # Test that pprint actually displays the correct param value
    def test_mutable_pprint(self):
        model = ConcreteModel()
        model.Q = Param(initialize=0.0, mutable=True)
        self.assertEqual(model.Q.value, 0.0)
        buf = StringIO()
        model.Q.pprint(ostream=buf)
        val = float(buf.getvalue().splitlines()[-1].split(':')[-1].strip())
        self.assertEqual(model.Q.value, val)

        buf.buf = ''
        model.Q = 1.0
        self.assertEqual(model.Q.value, 1.0)
        model.Q.pprint(ostream=buf)
        val = float(buf.getvalue().splitlines()[-1].split(':')[-1].strip())
        self.assertEqual(model.Q.value, val)

    # Test mutability of non-indexed
    # params involved in sum expression
    def test_mutable_sum_expr(self):
        model = ConcreteModel()
        model.Q1 = Param(initialize=0.0, mutable=True)
        model.Q2 = Param(initialize=0.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=model.Q1 + model.Q2 <= model.x)

        self.assertEqual(0.0, value(model.CON[None].lower))

        model.Q1 = 3.0
        model.Q2 = 2.0

        self.assertEqual(5.0, value(model.CON[None].lower))

    # Test mutability of non-indexed
    # params involved in prod expression
    def test_mutable_prod_expr(self):
        model = ConcreteModel()
        model.Q1 = Param(initialize=0.0, mutable=True)
        model.Q2 = Param(initialize=0.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=model.Q1 * model.Q2 <= model.x)

        self.assertEqual(0.0, value(model.CON[None].lower))

        model.Q1 = 3.0
        model.Q2 = 2.0

        self.assertEqual(6.0, value(model.CON[None].lower))

    # Test mutability of non-indexed
    # params involved in pow expression
    def test_mutable_pow_expr(self):
        model = ConcreteModel()
        model.Q1 = Param(initialize=1.0, mutable=True)
        model.Q2 = Param(initialize=1.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=model.Q1**model.Q2 <= model.x)

        self.assertEqual(1.0, value(model.CON[None].lower))

        model.Q1 = 3.0
        model.Q2 = 2.0

        self.assertEqual(9.0, value(model.CON[None].lower))

    # Test mutability of non-indexed
    # params involved in abs expression
    def test_mutable_abs_expr(self):
        model = ConcreteModel()
        model.Q1 = Param(initialize=-1.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=abs(model.Q1) <= model.x)

        self.assertEqual(1.0, value(model.CON[None].lower))

        model.Q1 = -3.0

        self.assertEqual(3.0, value(model.CON[None].lower))


# Add test methods for all intrinsic functions
assignTestsNonIndexedParamTests(MiscNonIndexedParamBehaviorTests, intrinsic_test_list)


class MiscIndexedParamBehaviorTests(unittest.TestCase):
    # Test that indexed params are mutable
    def test_mutable_self1(self):
        model = ConcreteModel()
        model.P = Param([1], mutable=True)
        model.P[1] = 1.0
        model.x = Var()
        model.CON = Constraint(expr=model.P[1] <= model.x)

        self.assertEqual(1.0, value(model.CON[None].lower))

        model.P[1] = 2.0

        self.assertEqual(2.0, value(model.CON[None].lower))

    # Test that indexed params are mutable
    # when initialized with 'initialize'
    def test_mutable_self2(self):
        model = ConcreteModel()
        model.P = Param([1], initialize=1.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=model.P[1] <= model.x)

        self.assertEqual(1.0, value(model.CON[None].lower))

        model.P[1] = 2.0

        self.assertEqual(2.0, value(model.CON[None].lower))

    # Test that indexed params are mutable
    # when initialized with 'default'
    def test_mutable_self3(self):
        model = ConcreteModel()
        model.P = Param([1], default=1.0, mutable=True)
        model.x = Var()
        model.CON = Constraint(expr=model.P[1] <= model.x)

        self.assertEqual(1.0, value(model.CON[None].lower))

        model.P[1] = 2.0

        self.assertEqual(2.0, value(model.CON[None].lower))

    # Test the behavior when using the 'default' keyword
    # in param initialization
    def test_mutable_self4(self):
        model = ConcreteModel()
        model.P = Param([1, 2], default=1.0, mutable=True)

        self.assertEqual(model.P[1].value, 1.0)
        self.assertEqual(model.P[2].value, 1.0)
        model.P[1].value = 0.0
        self.assertEqual(model.P[1].value, 0.0)
        self.assertEqual(model.P[2].value, 1.0)

        model.Q = Param([1, 2], default=1.0, mutable=True)
        self.assertEqual(model.Q[1].value, 1.0)
        self.assertEqual(model.Q[2].value, 1.0)
        model.Q[1] = 0.0
        self.assertEqual(model.Q[1].value, 0.0)
        self.assertEqual(model.Q[2].value, 1.0)

    # Test that display actually displays the correct param value
    def test_mutable_display(self):
        model = ConcreteModel()
        model.P = Param([1, 2], default=0.0, mutable=True)
        model.Q = Param([1, 2], initialize=0.0, mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = 0.0
        model.R[2] = 0.0
        # check initial values are correct

        # check that the correct value is printed
        # Treat the param using default a little differently
        for Item in [model.P]:
            f = StringIO()
            display(Item, f)
            tmp = f.getvalue().splitlines()
            self.assertEqual(len(tmp), 2)
        for Item in [model.Q, model.R]:
            f = StringIO()
            display(Item, f)
            tmp = f.getvalue().splitlines()
            for tmp_ in tmp[2:]:
                val = float(tmp_.split(':')[-1].strip())
                self.assertEqual(0, val)

        # **** NOTE: Accessing the
        #     value of indexed params which utilize
        #     the default keyword actually causes the internal
        #     rep to become dense for that index, which
        #     changes display output
        for Item in [model.P, model.Q, model.R]:
            for i in [1, 2]:
                self.assertEqual(Item[i].value, 0.0)

        # check that the correct value is printed
        # Treat the param using default a little differently
        for Item in [model.P, model.Q, model.R]:
            f = StringIO()
            display(Item, f)
            tmp = f.getvalue().splitlines()
            for tmp_ in tmp[2:]:
                val = float(tmp_.split(':')[-1].strip())
                self.assertEqual(0, val)

        model.P[1] = 1.0
        model.P[2] = 2.0
        model.Q[1] = 1.0
        model.Q[2] = 2.0
        model.R[1] = 1.0
        model.R[2] = 2.0

        # check that the correct value is printed
        for Item in [model.P, model.Q, model.R]:
            f = StringIO()
            display(Item, f)
            tmp = f.getvalue().splitlines()
            i = 0
            for tmp_ in tmp[2:]:
                i += 1
                val = float(tmp_.split(':')[-1].strip())
                self.assertEqual(i, val)

    # Test that pprint actually displays the correct param value
    def test_mutable_pprint(self):
        model = ConcreteModel()
        model.P = Param([1, 2], default=0.0, mutable=True)
        model.Q = Param([1, 2], initialize=0.0, mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = 0.0
        model.R[2] = 0.0
        # check initial values are correct

        # check that the correct value is printed
        # Treat the param using default a little differently
        for Item in [model.P]:
            f = StringIO()
            display(Item, f)
            tmp = f.getvalue().splitlines()
            self.assertEqual(len(tmp), 2)
        for Item in [model.Q, model.R]:
            f = StringIO()
            display(Item, f)
            tmp = f.getvalue().splitlines()
            for tmp_ in tmp[2:]:
                val = float(tmp_.split(':')[-1].strip())
                self.assertEqual(0, val)

        # **** NOTE: Accessing the
        #     value of indexed params which utilize
        #     the default keyword actually causes the internal
        #     rep to become dense for that index, which
        #     changes pprint output
        for Item in [model.P, model.Q, model.R]:
            for i in [1, 2]:
                self.assertEqual(Item[i].value, 0.0)

        for Item in [model.P, model.Q, model.R]:
            f = StringIO()
            Item.pprint(ostream=f)
            tmp = f.getvalue().splitlines()
            for i in [1, 2]:
                val = float(tmp[i + 1].split(':')[-1].strip())
                self.assertEqual(0, val)

        model.P[1] = 1.0
        model.P[2] = 2.0
        model.Q[1] = 1.0
        model.Q[2] = 2.0
        model.R[1] = 1.0
        model.R[2] = 2.0

        # check that the correct value is printed
        for Item in [model.P, model.Q, model.R]:
            f = StringIO()
            Item.pprint(ostream=f)
            tmp = f.getvalue().splitlines()
            for i in [1, 2]:
                val = float(tmp[i + 1].split(':')[-1].strip())
                self.assertEqual(i, val)

    # Test mutability of indexed
    # params involved in sum expression
    # and that params behave the same when initialized in
    # different ways
    def test_mutable_sum_expr(self):
        model = ConcreteModel()
        model.P = Param([1, 2], default=0.0, mutable=True)
        model.Q = Param([1, 2], initialize=0.0, mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = 0.0
        model.R[2] = 0.0
        model.x = Var()
        model.CON1 = Constraint(expr=model.P[1] + model.P[2] <= model.x)
        model.CON2 = Constraint(expr=model.Q[1] + model.Q[2] <= model.x)
        model.CON3 = Constraint(expr=model.R[1] + model.R[2] <= model.x)

        self.assertEqual(0.0, value(model.CON1[None].lower))
        self.assertEqual(0.0, value(model.CON2[None].lower))
        self.assertEqual(0.0, value(model.CON3[None].lower))

        model.P[1] = 3.0
        model.P[2] = 2.0
        model.Q[1] = 3.0
        model.Q[2] = 2.0
        model.R[1] = 3.0
        model.R[2] = 2.0

        self.assertEqual(5.0, value(model.CON1[None].lower))
        self.assertEqual(5.0, value(model.CON2[None].lower))
        self.assertEqual(5.0, value(model.CON3[None].lower))

    # Test mutability of indexed
    # params involved in prod expression
    # and that params behave the same when initialized in
    # different ways
    def test_mutable_prod_expr(self):
        model = ConcreteModel()
        model.P = Param([1, 2], initialize=0.0, mutable=True)
        model.Q = Param([1, 2], default=0.0, mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = 0.0
        model.R[2] = 0.0
        model.x = Var()
        model.CON1 = Constraint(expr=model.P[1] * model.P[2] <= model.x)
        model.CON2 = Constraint(expr=model.Q[1] * model.Q[2] <= model.x)
        model.CON3 = Constraint(expr=model.R[1] * model.R[2] <= model.x)

        self.assertEqual(0.0, value(model.CON1[None].lower))
        self.assertEqual(0.0, value(model.CON2[None].lower))
        self.assertEqual(0.0, value(model.CON3[None].lower))

        model.P[1] = 3.0
        model.P[2] = 2.0
        model.Q[1] = 3.0
        model.Q[2] = 2.0
        model.R[1] = 3.0
        model.R[2] = 2.0

        self.assertEqual(6.0, value(model.CON1[None].lower))
        self.assertEqual(6.0, value(model.CON2[None].lower))
        self.assertEqual(6.0, value(model.CON3[None].lower))

    # Test mutability of indexed
    # params involved in pow expression
    # and that params behave the same when initialized in
    # different ways
    def test_mutable_pow_expr(self):
        model = ConcreteModel()
        model.P = Param([1, 2], initialize=0.0, mutable=True)
        model.Q = Param([1, 2], default=0.0, mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = 0.0
        model.R[2] = 0.0
        model.x = Var()
        model.CON1 = Constraint(expr=model.P[1] ** model.P[2] <= model.x)
        model.CON2 = Constraint(expr=model.Q[1] ** model.Q[2] <= model.x)
        model.CON3 = Constraint(expr=model.R[1] ** model.R[2] <= model.x)

        self.assertEqual(1.0, value(model.CON1[None].lower))
        self.assertEqual(1.0, value(model.CON2[None].lower))
        self.assertEqual(1.0, value(model.CON3[None].lower))

        model.P[1] = 3.0
        model.P[2] = 2.0
        model.Q[1] = 3.0
        model.Q[2] = 2.0
        model.R[1] = 3.0
        model.R[2] = 2.0

        self.assertEqual(9.0, value(model.CON1[None].lower))
        self.assertEqual(9.0, value(model.CON2[None].lower))
        self.assertEqual(9.0, value(model.CON3[None].lower))

    # Test mutability of indexed
    # params involved in abs expression
    # and that params behave the same when initialized in
    # different ways
    def test_mutable_abs_expr(self):
        model = ConcreteModel()
        model.P = Param([1, 2], initialize=-1.0, mutable=True)
        model.Q = Param([1, 2], default=-1.0, mutable=True)
        model.R = Param([1, 2], mutable=True)
        model.R[1] = -1.0
        model.R[2] = -1.0
        model.x = Var()
        model.CON1 = Constraint(expr=abs(model.P[1]) <= model.x)
        model.CON2 = Constraint(expr=abs(model.Q[1]) <= model.x)
        model.CON3 = Constraint(expr=abs(model.R[1]) <= model.x)

        self.assertEqual(1.0, value(model.CON1[None].lower))
        self.assertEqual(1.0, value(model.CON2[None].lower))
        self.assertEqual(1.0, value(model.CON3[None].lower))

        model.P[1] = -3.0
        model.Q[1] = -3.0
        model.R[1] = -3.0

        self.assertEqual(3.0, value(model.CON1[None].lower))
        self.assertEqual(3.0, value(model.CON2[None].lower))
        self.assertEqual(3.0, value(model.CON3[None].lower))

    def test_getting_value_may_insert(self):
        # This test is from the discussion of github#300
        m = ConcreteModel()
        m.p = Param(mutable=True)
        self.assertFalse(None in m.p)
        # an assignment
        m.p.value = None
        self.assertTrue(None in m.p)

        m.q = Param()
        self.assertFalse(None in m.q)
        # an attempted read
        with self.assertRaises(ValueError):
            m.q.value
        self.assertFalse(None in m.q)

        m.qm = Param(mutable=True)
        self.assertFalse(None in m.qm)
        # an attempted read
        with self.assertRaises(ValueError):
            m.qm.value
        self.assertTrue(None in m.qm)

        m.r = Param([1], mutable=True)
        self.assertFalse(1 in m.r)
        # an attempted read
        m.r[1]
        self.assertTrue(1 in m.r)

    def test_using_None_in_params(self):
        # These are tests for use cases from github#300

        #
        # Scalar
        #
        m = ConcreteModel()
        m.p = Param(mutable=True)
        self.assertEqual(len(m.p), 0)
        self.assertEqual(len(m.p._data), 0)
        m.p = None
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p.value, None)
        m.p = 1
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertEqual(m.p.value, 1)

        m = ConcreteModel()
        m.p = Param(mutable=True, initialize=None)
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p.value, None)
        m.p = 1
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertEqual(m.p.value, 1)

        m = ConcreteModel()
        m.p = Param(mutable=True, default=None)
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 0)
        self.assertIs(m.p.value, None)
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        m.p = 1
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertEqual(m.p.value, 1)

        m = ConcreteModel()
        m.p = Param(mutable=False, initialize=None)
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p.value, None)

        m = ConcreteModel()
        m.p = Param(mutable=False, default=None)
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 0)
        self.assertIs(m.p.value, None)
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 0)

        #
        # Indexed
        #
        m = ConcreteModel()
        m.p = Param([1, 2], mutable=True)
        self.assertEqual(len(m.p), 0)
        self.assertEqual(len(m.p._data), 0)
        m.p[1] = None
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p[1].value, None)
        m.p[1] = 1
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertEqual(m.p[1].value, 1)

        m = ConcreteModel()
        m.p = Param([1, 2], mutable=True, initialize={1: None})
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p[1].value, None)
        m.p[2] = 1
        self.assertEqual(len(m.p), 2)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[1].value, None)
        self.assertEqual(m.p[2].value, 1)

        m = ConcreteModel()
        m.p = Param([1, 2], mutable=True, default=None)
        self.assertEqual(len(m.p), 2)
        self.assertEqual(len(m.p._data), 0)
        self.assertIs(m.p[1].value, None)
        self.assertEqual(len(m.p), 2)
        self.assertEqual(len(m.p._data), 1)
        m.p[2] = 1
        self.assertEqual(len(m.p), 2)
        self.assertEqual(len(m.p._data), 2)
        self.assertIs(m.p[1].value, None)
        self.assertEqual(m.p[2].value, 1)

        m = ConcreteModel()
        m.p = Param([1, 2], mutable=False, initialize={1: None})
        self.assertEqual(len(m.p), 1)
        self.assertEqual(len(m.p._data), 1)
        self.assertIs(m.p[1], None)

        m = ConcreteModel()
        m.p = Param([1, 2], mutable=False, default=None)
        self.assertEqual(len(m.p), 2)
        self.assertEqual(len(m.p._data), 0)
        self.assertIs(m.p[1], None)
        self.assertEqual(len(m.p), 2)
        self.assertEqual(len(m.p._data), 0)

    def test_immutable_nonfinite_indexing_sets(self):
        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, initialize={0: 1, 2: 3})
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 1)
        with self.assertRaisesRegex(
            ValueError, 'The Param value is undefined and no default value '
        ):
            m.p[1]
        self.assertEqual(m.p[2], 3)
        self.assertEqual(len(m.p._data), 2)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, initialize={0: 1, 2: 3}, default=4)
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 1)
        self.assertEqual(m.p[1], 4)
        self.assertEqual(m.p[2], 3)
        self.assertEqual(len(m.p._data), 2)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, initialize={0: 1, 2: 3}, default=lambda m, i: i * 10)
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 1)
        self.assertEqual(m.p[1], 10)
        self.assertEqual(m.p[2], 3)
        self.assertEqual(len(m.p._data), 2)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, initialize=lambda m, i: i * 10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0], 0)
        self.assertEqual(m.p[1], 10)
        self.assertEqual(m.p[2], 20)
        self.assertEqual(len(m.p._data), 3)  # initialize inserts values into the _data

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, initialize=10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0], 10)
        self.assertEqual(m.p[1], 10)
        self.assertEqual(m.p[2], 10)
        self.assertEqual(len(m.p._data), 3)  # initialize inserts values into the _data

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, default=100)
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0], 100)
        self.assertEqual(m.p[1], 100)
        self.assertEqual(m.p[2], 100)
        self.assertEqual(len(m.p._data), 0)

    def test_mutable_nonfinite_indexing_sets(self):
        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, mutable=True, initialize={0: 1, 2: 3})
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 1)
        with self.assertRaisesRegex(
            ValueError, 'The Param value is currently set to an invalid value'
        ):
            m.p[1].value
        self.assertEqual(m.p[2].value, 3)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, mutable=True, initialize={0: 1, 2: 3}, default=4)
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 1)
        self.assertEqual(m.p[1].value, 4)
        self.assertEqual(m.p[2].value, 3)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(
                Integers,
                mutable=True,
                initialize={0: 1, 2: 3},
                default=lambda m, i: i * 10,
            )
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 1)
        self.assertEqual(m.p[1].value, 10)
        self.assertEqual(m.p[2].value, 3)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(
                Integers, mutable=True, initialize=lambda m, i: i * 10, default=100
            )
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0].value, 0)
        self.assertEqual(m.p[1].value, 10)
        self.assertEqual(m.p[2].value, 20)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, mutable=True, initialize=10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0].value, 10)
        self.assertEqual(m.p[1].value, 10)
        self.assertEqual(m.p[2].value, 10)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        with LoggingIntercept() as LOG:
            m.p = Param(Integers, mutable=True, default=100)
        self.assertEqual(LOG.getvalue(), "")
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0].value, 100)
        self.assertEqual(m.p[1].value, 100)
        self.assertEqual(m.p[2].value, 100)
        self.assertEqual(len(m.p._data), 3)

    def test_dynamic_rules_receive_owning_block(self):
        # Callbacks evaluated on demand (a default= callback, or an
        # initialize= rule over a non-finite index) must receive the
        # owning block (not the Param) so they can reference sibling
        # components. Use a sub-block to distinguish the owning block
        # from the top-level model
        m = ConcreteModel()
        m.b = Block()
        m.b.offset = Param(initialize=100)

        m.b.p = Param(Integers, initialize={0: 1}, default=lambda b, i: b.offset + i)
        self.assertEqual(m.b.p[0], 1)
        self.assertEqual(m.b.p[5], 105)

        m.b.q = Param(Integers, mutable=True, default=lambda b, i: b.offset + i)
        self.assertEqual(value(m.b.q[5]), 105)

        m.b.r = Param(Integers, initialize=lambda b, i: b.offset * i)
        self.assertEqual(m.b.r[5], 500)

    def test_immutable_dynamic_indexing_sets(self):
        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, initialize={0: 1, 2: 3})
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 1)
        with self.assertRaisesRegex(
            ValueError, 'The Param value is undefined and no default value '
        ):
            m.p[1]
        self.assertEqual(m.p[2], 3)
        self.assertEqual(len(m.p._data), 2)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, initialize={0: 1, 2: 3}, default=4)
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 1)
        self.assertEqual(m.p[1], 4)
        self.assertEqual(m.p[2], 3)
        self.assertEqual(len(m.p._data), 2)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, initialize={0: 1, 2: 3}, default=lambda m, i: i * 10)
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 1)
        self.assertEqual(m.p[1], 10)
        self.assertEqual(m.p[2], 3)
        self.assertEqual(len(m.p._data), 2)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, initialize=lambda m, i: i * 10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 0)
        self.assertEqual(m.p[1], 10)
        self.assertEqual(m.p[2], 20)
        self.assertEqual(len(m.p._data), 3)  # initialize inserts values into the _data

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, initialize=10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0], 10)
        self.assertEqual(m.p[1], 10)
        self.assertEqual(m.p[2], 10)
        self.assertEqual(len(m.p._data), 3)  # initialize inserts values into the _data

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, default=100)
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0], 100)
        self.assertEqual(m.p[1], 100)
        self.assertEqual(m.p[2], 100)
        self.assertEqual(len(m.p._data), 0)

    def test_mutable_dynamic_indexing_sets(self):
        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, mutable=True, initialize={0: 1, 2: 3})
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 1)
        with self.assertRaisesRegex(
            ValueError, 'The Param value is currently set to an invalid value'
        ):
            m.p[1].value
        self.assertEqual(m.p[2].value, 3)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, mutable=True, initialize={0: 1, 2: 3}, default=4)
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 1)
        self.assertEqual(m.p[1].value, 4)
        self.assertEqual(m.p[2].value, 3)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(
                m.I, mutable=True, initialize={0: 1, 2: 3}, default=lambda m, i: i * 10
            )
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 1)
        self.assertEqual(m.p[1].value, 10)
        self.assertEqual(m.p[2].value, 3)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, mutable=True, initialize=lambda m, i: i * 10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 0)
        self.assertEqual(m.p[1].value, 10)
        self.assertEqual(m.p[2].value, 20)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, mutable=True, initialize=10, default=100)
        self.assertEqual(
            LOG.getvalue(),
            "Declaring Param 'p' with a universal initializer "
            "(constant or callback function) completely masks the default value\n",
        )
        m.I.add(1)
        self.assertEqual(len(m.p._data), 2)
        self.assertEqual(m.p[0].value, 10)
        self.assertEqual(m.p[1].value, 10)
        self.assertEqual(m.p[2].value, 10)
        self.assertEqual(len(m.p._data), 3)

        m = ConcreteModel()
        m.I = Set(initialize=[0, 2])
        with LoggingIntercept() as LOG:
            m.p = Param(m.I, mutable=True, default=100)
        self.assertEqual(LOG.getvalue(), "")
        m.I.add(1)
        self.assertEqual(len(m.p._data), 0)
        self.assertEqual(m.p[0].value, 100)
        self.assertEqual(m.p[1].value, 100)
        self.assertEqual(m.p[2].value, 100)
        self.assertEqual(len(m.p._data), 3)


# Add test methods for all intrinsic functions
assignTestsIndexedParamTests(MiscIndexedParamBehaviorTests, intrinsic_test_list)


if __name__ == "__main__":
    unittest.main()
