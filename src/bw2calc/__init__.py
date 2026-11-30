# flake8: noqa
__all__ = [
    "CachingLCA",
    "CalculationConfig",
    "DenseLCA",
    "JacobiGMRESLCA",
    "LCA",
    "MatrixConfig",
    "LeastSquaresLCA",
    "IterativeLCA",
    "MethodConfig",
    "MultiLCA",
    "FastScoresOnlyMultiLCA",
    "PartitionedMonteCarloLCA",
]

__version__ = "4.2.0"


import platform
import warnings

from packaging.version import Version

ARM = {"arm", "arm64", "aarch64_be", "aarch64", "armv8b", "armv8l"}
AMD_INTEL = {"ia64", "i386", "i686", "x86_64"}
UMFPACK_WARNING = """
It seems like you have an ARM architecture, but haven't installed scikit-umfpack:

    https://pypi.org/project/scikit-umfpack/

Installing it could give you much faster calculations.
"""
PYPARDISO_WARNING = """
It seems like you have an AMD/INTEL x64 architecture, but haven't installed pypardiso:

    https://pypi.org/project/pypardiso/

Installing it could give you much faster calculations.
"""

PYPARDISO, UMFPACK, KLU = False, False, False

try:
    # KLU via pyklu, from the `solvers` extra. Only used if chosen with
    # `CalculationConfig.direct_solver`, or by "auto" without PARDISO and UMFPACK.
    import PyKLU

    KLU = True
except ImportError:
    pass

# Probed whether or not pypardiso is installed, so that `direct_solver="umfpack"` works
# next to PARDISO.
_umfpack_import_error = None
try:
    import scikits.umfpack

    UMFPACK = True
except ModuleNotFoundError:
    pass
except ImportError as e:
    _umfpack_import_error = e

try:
    from pypardiso import factorized, spsolve

    PYPARDISO = True
except ImportError:
    pltf = platform.machine().lower()

    if _umfpack_import_error is not None:
        warnings.warn(
            f"scikit-umfpack found but couldn't be imported. Error: {_umfpack_import_error}"
        )
    elif UMFPACK or KLU:
        pass
    elif pltf in ARM:
        warnings.warn(UMFPACK_WARNING)
    elif pltf in AMD_INTEL:
        warnings.warn(PYPARDISO_WARNING)
    else:
        warnings.warn("No fast sparse solver found")

    from scipy.sparse.linalg import factorized, spsolve
try:
    from presamples import PackagesDataLoader
except ImportError:
    PackagesDataLoader = None


from bw2calc.caching_lca import CachingLCA
from bw2calc.calculation_config import CalculationConfig, MatrixConfig
from bw2calc.dense_lca import DenseLCA
from bw2calc.fast_scores import FastScoresOnlyMultiLCA
from bw2calc.iterative_lca import IterativeLCA
from bw2calc.jacobi_gmres_lca import JacobiGMRESLCA
from bw2calc.lca import LCA
from bw2calc.least_squares import LeastSquaresLCA
from bw2calc.method_config import MethodConfig
from bw2calc.multi_lca import MultiLCA
from bw2calc.partitioned_lca import PartitionedMonteCarloLCA
