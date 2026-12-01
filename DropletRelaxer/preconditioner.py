"""Preconditioners: map the energy gradient to a search direction
(SolverConfig.preconditioner).

The Sobolev preconditioner replaces the L2 gradient by the gradient in the
H1-type metric (I + alpha L): direction = (I + alpha L)^-1 gE, componentwise,
with L the graph Laplacian of the dome (built once per topology, factorized
once per relax() call).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import _fast
from .energy import build_laplacian


class SobolevPreconditioner:
    """(I + alpha L)^-1 with L the graph Laplacian of `problem`'s dome."""

    def __init__(self, problem, alpha):
        n = problem.n_verts
        if problem.native:
            L = build_laplacian(n, problem.dome_tris)
        else:
            L = _fast.laplacian_fast(n, problem.edges)
        M = (sp.identity(n, format="csr") + alpha * L).tocsc()
        self._solve = spla.factorized(M)

    def apply(self, g):
        """(I + alpha L)^-1 g for an (N, 3) array, all three columns in one solve."""
        return self._solve(np.ascontiguousarray(g))


class IdentityPreconditioner:
    """No preconditioning: the search direction is the gradient itself."""

    def __init__(self, problem=None):
        pass

    def apply(self, g):
        """A C-contiguous copy of g (the stepper may modify it in place)."""
        return np.array(g, dtype=float, order="C", copy=True)
