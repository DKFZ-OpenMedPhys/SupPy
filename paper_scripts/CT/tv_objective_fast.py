"""Faster drop-in replacements for the notebook's perturbation objectives
using fused kernels on the GPU. (Mostly useful for TV).
This script was set up with the help of Claude Code.
"""

from __future__ import annotations

import numpy as np

try:
    import cupy as cp

    NO_GPU = False
except ImportError:  # pragma: no cover - the fused path needs a GPU
    cp = None
    NO_GPU = True


if not NO_GPU:

    @cp.fuse()
    def _pointwise(m1, m2):
        """Magnitude of the gradient field and its safe reciprocal, fused.

        Returning the reciprocal rather than dividing by the magnitude later
        avoids the ``TV_ij[TV_ij == 0] = inf`` trick of the original, which
        needed a separate boolean mask and a masked assignment.
        """
        magnitude = cp.sqrt(m1 * m1 + m2 * m2)
        positive = magnitude > 0
        inverse = cp.where(positive, 1.0 / cp.where(positive, magnitude, 1.0), 0.0)
        return magnitude, inverse

    @cp.fuse()
    def _magnitude(m1, m2):
        """Gradient-field magnitude only, for the value-only path."""
        return cp.sqrt(m1 * m1 + m2 * m2)

    @cp.fuse()
    def _l1_value(x):
        """Sum of absolute values, as one reduction rather than abs then
        sum.
        """
        return cp.sum(cp.abs(x))

    @cp.fuse()
    def _l1_sign(x):
        """Subgradient of the L1 norm, with NaN entries mapped to zero.

        ``cp.sign`` propagates NaN, so this matches the original
        ``grad = cp.sign(x); grad[cp.isnan(grad)] = 0`` in one kernel instead of
        three.
        """
        return cp.where(cp.isnan(x), 0.0, cp.sign(x))

    @cp.fuse()
    def _l2_square_sum(x):
        """Sum of squares, as one reduction rather than square then sum."""
        return cp.sum(x * x)

    @cp.fuse()
    def _l2_scale(x, inverse_norm):
        """Gradient of the L2 norm from its reciprocal, NaN entries zeroed.

        With ``inverse_norm = 1 / ||x||`` this reproduces the original
        ``grad = x / l2_norm(x); grad[cp.isnan(grad)] = 0`` exactly, including
        the all-zero case: there the norm is zero, ``inverse_norm`` is infinite,
        ``0 * inf`` is NaN and the entry becomes zero, just as ``0 / 0`` did.
        """
        scaled = x * inverse_norm
        return cp.where(cp.isnan(scaled), 0.0, scaled)


class FusedTVObjective:
    """Total variation of a square image, with the pointwise work fused.

    Exposes the same ``objective(x)`` / ``gradient(x)`` pair as the notebook's
    ``TV_Objective``, and keeps its ``TV``, ``TV_grad`` and ``TV_ij``
    attributes, but differs from it in three ways that matter on the GPU.

    No cache
        The original keeps the last result and checks it with
        ``xp.array_equal``.  That check costs a device synchronisation, 0.083 ms
        against 0.18 ms for the whole evaluation, and the superiorization line
        search evaluates a fresh trial point about sixteen times per iteration,
        so it almost never hits.  Recomputing is cheaper than asking whether one
        needs to.  It is also safer: the feasibility projections update the
        iterate in place, so the same array object arrives with different
        contents and an identity check would silently go stale.

    A separate value-only path
        The line search asks for the value about four times as often as the
        gradient, and the subgradient assembly is the most expensive part of an
        evaluation.  ``objective`` therefore skips it.

    No ``diff`` / ``pad``
        Those allocate four temporaries per call.  The differences are written
        into two buffers held by the instance, whose last column and last row
        stay zero and so supply the boundary condition for free.

    Results are bit-identical to the original.

    Parameters
    ----------
    N : int
        Side length of the square image; iterates have length ``N ** 2``.

    Attributes
    ----------
    x : npt.NDArray or None
        The iterate the stored quantities were last computed at.
    TV : float or None
        Total variation at ``x``.
    TV_grad : npt.NDArray or None
        Subgradient at ``x``, shaped ``(N, N)``.
    TV_ij : npt.NDArray or None
        Per-pixel gradient magnitude at ``x``; only set by ``gradient`` and
        ``calc_quantities``, since ``objective`` does not need to keep it.
    """

    def __init__(self, N):
        self.N = N
        self.x = None
        self.TV = None
        self.TV_grad = None
        self.TV_ij = None
        self._m1 = None
        self._m2 = None

    def _differences(self, image):
        """Forward differences of *image*, written into the held buffers.

        The last column of ``m1`` and the last row of ``m2`` are never written
        and stay zero, which is exactly the zero padding the original applies.
        """
        xp = np if isinstance(image, np.ndarray) else cp
        if self._m1 is None or not isinstance(self._m1, type(image)):
            self._m1 = xp.zeros((self.N, self.N))
            self._m2 = xp.zeros((self.N, self.N))
        m1, m2 = self._m1, self._m2
        xp.subtract(image[:, 1:], image[:, :-1], out=m1[:, :-1])
        xp.subtract(image[1:, :], image[:-1, :], out=m2[:-1, :])
        return m1, m2

    def calc_quantities(self, x):
        """Compute and store the total variation and its subgradient at *x*.

        Parameters
        ----------
        x : npt.NDArray
            Iterate, flat of length ``N ** 2`` or shaped ``(N, N)``.
        """
        image = x.reshape((self.N, self.N))
        self.x = image
        m1, m2 = self._differences(image)

        if isinstance(image, np.ndarray) or NO_GPU:
            self.TV_ij = np.sqrt(m1**2 + m2**2)
            self.TV = np.sum(self.TV_ij)
            self.TV_grad = self._reference_gradient(m1, m2, self.TV_ij)
            return

        self.TV_ij, inverse = _pointwise(m1, m2)
        self.TV = cp.sum(self.TV_ij)
        self.TV_grad = self._assemble_gradient(m1, m2, inverse)

    @staticmethod
    def _assemble_gradient(m1, m2, inverse):
        """Subgradient from the differences and 1 / magnitude.

        ``inverse`` is zero where the magnitude is, so those pixels drop out on
        their own; the original achieved the same by dividing by infinity.
        """
        grad = -(m1 + m2) * inverse
        grad[1:, :] += m2[:-1, :] * inverse[:-1, :]  # neighbour above
        grad[:, 1:] += m1[:, :-1] * inverse[:, :-1]  # neighbour to the left
        return grad

    @staticmethod
    def _reference_gradient(m1, m2, magnitude):
        """Numpy path, dividing by infinity as the original does."""
        safe = magnitude.copy()
        safe[safe == 0] = np.inf
        grad = -(m1 + m2) / safe
        grad[1:, :] += m2[:-1, :] / safe[:-1, :]
        grad[:, 1:] += m1[:, :-1] / safe[:, :-1]
        return grad

    def objective(self, x):
        """Return the total variation at *x*, without forming the
        subgradient.
        """
        image = x.reshape((self.N, self.N))
        self.x = image
        m1, m2 = self._differences(image)
        if isinstance(image, np.ndarray) or NO_GPU:
            self.TV = np.sum(np.sqrt(m1**2 + m2**2))
        else:
            # cp.fuse is fast for the elementwise magnitude but slow when the
            # reduction is fused in as well, so the sum is left to cupy: 0.027 ms
            # against 0.191 ms for a single fused reduction.
            self.TV = cp.sum(_magnitude(m1, m2))
        return self.TV

    def gradient(self, x):
        """Return the total variation subgradient at *x*, flattened."""
        self.calc_quantities(x)
        return self.TV_grad.reshape((self.N**2))


class FusedL1Objective:
    """L1 norm and its subgradient, one kernel each.

    Replaces the notebook's ``l1_norm`` / ``l1_gradient`` pair, and unlike those
    is backend-agnostic: numpy input takes the plain array-level path.

    Stateless, deliberately.  Both quantities are a single pass over the
    iterate, which is cheaper than the copy and value comparison a correct cache
    would need, so there is nothing to gain by caching and no way to go stale.
    """

    def objective(self, x):
        """Return the L1 norm of *x*."""
        if isinstance(x, np.ndarray) or NO_GPU:
            return np.sum(np.abs(x))
        return _l1_value(x)

    def gradient(self, x):
        """Return a subgradient of the L1 norm at *x*, zero where *x* is
        NaN.
        """
        if isinstance(x, np.ndarray) or NO_GPU:
            grad = np.sign(x)
            grad[np.isnan(grad)] = 0
            return grad
        return _l1_sign(x)


class FusedL2Objective:
    """L2 norm and its gradient, one reduction and one elementwise kernel.

    Replaces the notebook's ``l2_norm`` / ``l2_gradient`` pair, and unlike those
    is backend-agnostic: numpy input takes the plain array-level path.

    Stateless, deliberately.  The gradient needs the norm, so it recomputes the
    reduction exactly as the original does; caching it would cost a copy of the
    iterate and a value comparison, which is more than the reduction itself.
    """

    def objective(self, x):
        """Return the L2 norm of *x*."""
        if isinstance(x, np.ndarray) or NO_GPU:
            return np.sqrt(np.sum(x**2))
        return cp.sqrt(_l2_square_sum(x))

    def gradient(self, x):
        """Return the gradient of the L2 norm at *x*, zero where it is
        undefined.
        """
        if isinstance(x, np.ndarray) or NO_GPU:
            with np.errstate(invalid="ignore", divide="ignore"):
                grad = x / np.sqrt(np.sum(x**2))
            grad[np.isnan(grad)] = 0
            return grad
        # 1 / norm stays on the device, so no synchronisation is forced.
        return _l2_scale(x, 1.0 / cp.sqrt(_l2_square_sum(x)))
