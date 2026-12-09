import warnings
from abc import ABC
from typing import List
import numpy as np
import numpy.typing as npt

try:
    import cupy as cp

    NO_GPU = False

except ImportError:
    NO_GPU = True
    cp = np

from suppy.feasibility._linear_algorithms import HyperslabFeasibility
from suppy.utils import LinearMapping


class HyperslabAlgorithm(HyperslabFeasibility, ABC):
    """
    The HyperslabAlgorithm class is used to find a feasible solution to a
    set of linear inequalities.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    proximity_flag : bool, optional
        A flag indicating whether to use proximity in the algorithm, by default True.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        proximity_flag: bool = True,
    ):
        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, proximity_flag)


class SequentialAMSHyperslab(HyperslabAlgorithm):
    """
    SequentialAMSHyperslab class for sequentially applying the AMS algorithm
    on hyperslabs.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    cs : None or List[int], optional
        The list of indices for the constraints, by default None.
    proximity_flag : bool, optional
        Flag to indicate if proximity should be considered, by default True.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        cs: None | List[int] = None,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, proximity_flag)
        xp = cp if self._use_gpu else np
        if cs is None:
            # row order on the host: GPU indices would need a device sync per row
            self.cs = np.arange(self.A.shape[0])
        else:
            self.cs = cs

    def _project(self, x: npt.NDArray) -> np.ndarray:
        """
        Projects the input array `x` onto the feasible region defined by the
        constraints.

        Parameters
        ----------
        x : npt.NDArray
            The input array to be projected.

        Returns
        -------
        npt.NDArray
            The projected array.
        """

        for i in self.cs:
            p_i = self.single_map(x, i)
            (res_li, res_ui) = self.bounds.single_residual(p_i, i)  # returns floats

            if res_ui < 0:
                self.A.update_step(
                    x, self.algorithmic_relaxation * self.inverse_row_norm[i] * res_ui, i
                )
            elif res_li < 0:
                self.A.update_step(
                    x, -1 * self.algorithmic_relaxation * self.inverse_row_norm[i] * res_li, i
                )
        return x


class SequentialWeightedAMSHyperslab(SequentialAMSHyperslab):
    """
    Sequential AMS for hyperslabs with constraint weights and weight decay.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds of the hyperslab.
    ub : npt.NDArray
        The upper bounds of the hyperslab.
    weights : None, list of float, or npt.NDArray, optional
        The weights assigned to each constraint. If None, default weights are
    used.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the
    iterate by default 1.0.
    weight_decay : float, optional
        Parameter that determines the rate at which the weights are reduced
        after each phase (weights * weight_decay). Default is 1.0.
    cs : None or list of int, optional
        The indices of the constraints to be considered. Default is None.
    proximity_flag : bool, optional
        Flag to indicate if proximity should be considered. Default is True.

    Attributes
    ----------
    weights : npt.NDArray
        The weights assigned to each constraint.
    weight_decay : float
        Decay rate for the weights.
    temp_weight_decay : float
        Initial value for weight decay.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        weights: None | List[float] | npt.NDArray = None,
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        weight_decay: float = 1.0,
        cs: None | List[int] = None,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, cs, proximity_flag)
        xp = cp if self._use_gpu else np
        self.weight_decay = weight_decay
        self.temp_weight_decay = 1.0

        if weights is None:
            self.weights = xp.ones(self.A.shape[0])
        else:
            self.weights = weights

    def _project(self, x: npt.NDArray) -> np.ndarray:
        """
        Projects the input array `x` onto a feasible region defined by the
        constraints.

        Parameters
        ----------
        x : npt.NDArray
            The input array to be projected.

        Returns
        -------
        npt.NDArray
            The projected array.

        Notes
        -----
        This method iteratively adjusts the input array `x` based on the constraints
        defined in `self.cs`. For each constraint, it computes the projection and
        checks if the constraints are violated. If a constraint is violated, it updates
        the array `x` using a weighted relaxation factor. The weight decay is applied
        to the temporary weight decay after each iteration.
        """

        weighted_relaxation = self.algorithmic_relaxation * self.temp_weight_decay

        for i in self.cs:

            p_i = self.single_map(x, i)

            (res_li, res_ui) = self.bounds.single_residual(p_i, i)  # returns floats

            if res_ui < 0:
                self.A.update_step(
                    x, weighted_relaxation * self.weights[i] * self.inverse_row_norm[i] * res_ui, i
                )
            elif res_li < 0:
                self.A.update_step(
                    x,
                    -1 * weighted_relaxation * self.weights[i] * self.inverse_row_norm[i] * res_li,
                    i,
                )

        self.temp_weight_decay *= self.weight_decay
        return x

    def _proximity(self, x: npt.NDArray, proximity_measures: List) -> list[float]:
        # violation of the constraints, 0 where they are met
        res = self.bounds.violation(self.map(x))
        measures = []
        for measure in proximity_measures:
            if isinstance(measure, tuple):
                if measure[0] == "p_norm":
                    measures.append((self.weights @ (res ** measure[1])) / (self.weights.sum()))
                else:
                    raise ValueError("Invalid proximity measure")
            elif isinstance(measure, str) and measure == "max_norm":
                measures.append(res.max())
            else:
                raise ValueError("Invalid proximity measure")
        return measures


class SimultaneousAMSHyperslab(HyperslabAlgorithm):
    """
    SimultaneousAMSHyperslab class for simultaneous application of the AMS
    algorithm on hyperslabs.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    weights : None or List[float], optional
        The weights for the constraints, by default None.
    proximity_flag : bool, optional
        Flag to indicate if proximity calculations should be performed, by default True.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        weights: None | List[float] = None,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, proximity_flag)

        xp = cp if self._use_gpu else np

        if weights is None:
            self.weights = xp.ones(self.A.shape[0]) / self.A.shape[0]
        else:
            weights = xp.asarray(weights)  # allow plain lists, per the type hint
            if xp.abs(weights.sum() - 1) > 1e-10:
                warnings.warn("Weights do not add up to 1! Renormalizing to 1...", stacklevel=2)
                self.weights = weights / weights.sum()
            else:
                self.weights = weights

    def _project(self, x: npt.NDArray) -> np.ndarray:
        # simultaneous projection
        xp = cp if self._use_gpu else np
        (res_l, res_u) = self.bounds.residual(self.map(x))
        # only the violated rows enter the update (determined once, one device sync)
        idx = xp.flatnonzero((res_u < 0) | (res_l < 0))
        # signed violation of these rows: < 0 above the upper bound, > 0 below the
        # lower bound
        res = xp.minimum(res_u[idx], 0) - xp.minimum(res_l[idx], 0)
        if idx.size > 0:
            x += self.algorithmic_relaxation * (
                self.weights[idx] * self.inverse_row_norm[idx] * res @ self.A[idx, :]
            )

        return x

    def _proximity(self, x: npt.NDArray, proximity_measures: List) -> list[float]:
        # violation of the constraints, 0 where they are met
        res = self.bounds.violation(self.map(x))
        measures = []
        for measure in proximity_measures:
            if isinstance(measure, tuple):
                if measure[0] == "p_norm":
                    measures.append(self.weights @ (res ** measure[1]))
                else:
                    raise ValueError("Invalid proximity measure")
            elif isinstance(measure, str) and measure == "max_norm":
                measures.append(res.max())
            else:
                raise ValueError("Invalid proximity measure")
        return measures


class SARTHyperslab(SimultaneousAMSHyperslab):
    """
    SART Hyperslab class for simultaneous application of the SART
    algorithm on hyperslabs.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    weights : None or List[float], optional
        The weights for the constraints, by default None.
    proximity_flag : bool, optional
        Flag to indicate if proximity calculations should be performed, by default True.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        weights: None | List[float] = None,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, weights, proximity_flag)
        self.inverse_linear_row_norm = 1 / self.A.row_norm(1, 1)
        self.inverse_linear_column_norm = 1 / self.A.column_norm(1, 1)

    def _project(self, x: npt.NDArray) -> np.ndarray:
        # SART projection
        xp = cp if self._use_gpu else np
        (res_l, res_u) = self.bounds.residual(self.map(x))
        # only the violated rows enter the update (determined once, one device sync)
        idx = xp.flatnonzero((res_u < 0) | (res_l < 0))
        # signed violation of these rows: < 0 above the upper bound, > 0 below the
        # lower bound
        res = xp.minimum(res_u[idx], 0) - xp.minimum(res_l[idx], 0)
        if idx.size > 0:
            x += (
                self.algorithmic_relaxation
                * self.inverse_linear_column_norm
                * (self.weights[idx] * self.inverse_linear_row_norm[idx] * res @ self.A[idx, :])
            )

        return x


class DROPHyperslab(SimultaneousAMSHyperslab):
    r"""
    Diagonally Relaxed Orthogonal Projections (DROP) algorithm for
    hyperslabs :math:`lb \leq Ax \leq ub`.

    Simultaneous projection in which the update of component :math:`j` is
    scaled by :math:`1/s_j` instead of averaging over all constraints, where
    :math:`s_j` is the number of nonzero entries in column :math:`j` of
    :math:`A`:

    .. math::

        x_j^{k+1} = x_j^k + \frac{\lambda}{s_j} \sum_{i=1}^m w_i
        \frac{(lb_i - \langle a^i, x^k \rangle)_+
        - (\langle a^i, x^k \rangle - ub_i)_+}{\|a^i\|_2^2} a^i_j.

    Components belonging to empty columns (:math:`s_j = 0`) are not updated.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    weights : None or List[float], optional
        Positive weights :math:`w_i` of the constraints in the update step,
        by default None (all weights 1). Unlike in
        :class:`SimultaneousAMSHyperslab` they are not normalized to sum to 1
        for the step; the normalized weights are used for the proximity.
    proximity_flag : bool, optional
        Flag to indicate if proximity calculations should be performed, by default True.

    Attributes
    ----------
    step_weights : npt.NDArray
        The (unnormalized) weights :math:`w_i` used in the update step.
    weights : npt.NDArray
        The weights normalized to sum to 1, used for the proximity.
    inv_nnz_counts : npt.NDArray
        :math:`1/s_j` for every column, 0 for empty columns.

    References
    ----------
    - [1] https://epubs.siam.org/doi/10.1137/050639399
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        weights: None | List[float] = None,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, None, proximity_flag)
        xp = cp if self._use_gpu else np

        if weights is None:
            self.step_weights = xp.ones(self.A.shape[0])
        else:
            self.step_weights = xp.asarray(weights, dtype=float)
            if self.step_weights.shape != (self.A.shape[0],):
                raise ValueError("The number of weights must equal the number of constraints.")
            self.weights = self.step_weights / self.step_weights.sum()

        # number of nonzero entries per column (explicitly stored zeros are ignored)
        if self.A.flag in ("scipy_sparse", "cupy_sparse"):
            nnz_counts = xp.bincount(
                self.A.A.indices,
                weights=(self.A.A.data != 0).astype(float),
                minlength=self.A.shape[1],
            )
        else:
            nnz_counts = (self.A.A != 0).sum(axis=0).astype(float)

        self.inv_nnz_counts = xp.where(
            nnz_counts > 0, 1 / xp.where(nnz_counts > 0, nnz_counts, 1), 0
        )

    def _project(self, x: npt.NDArray) -> np.ndarray:
        # DROP projection
        xp = cp if self._use_gpu else np
        (res_l, res_u) = self.bounds.residual(self.map(x))
        # only the violated rows enter the update (determined once, one device sync)
        idx = xp.flatnonzero((res_u < 0) | (res_l < 0))
        # signed violation of these rows: < 0 above the upper bound, > 0 below the
        # lower bound
        res = xp.minimum(res_u[idx], 0) - xp.minimum(res_l[idx], 0)
        if idx.size > 0:
            x += (
                self.algorithmic_relaxation
                * self.inv_nnz_counts
                * (self.step_weights[idx] * self.inverse_row_norm[idx] * res @ self.A[idx, :])
            )

        return x


class BlockIterativeAMSHyperslab(HyperslabAlgorithm):
    """
    Block Iterative AMS Algorithm for hyperslabs.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    weights : List[List[float]] or List[npt.NDArray]
        A list of lists or arrays representing the weights for each block. Each list/array should sum to 1.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    proximity_flag : bool, optional
        A flag indicating whether to use proximity measures, by default True.

    Raises
    ------
    ValueError
        If any of the weight lists do not sum to 1.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        weights: List[List[float]] | List[npt.NDArray],
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, proximity_flag)

        xp = cp if self._use_gpu else np

        # check that weights is a list of lists that add up to 1 each
        for el in weights:
            if xp.abs((xp.sum(el) - 1)) > 1e-10:
                raise ValueError("Weights do not add up to 1!")

        self.weights = []
        self.block_idxs = [
            xp.where(xp.array(el) > 0)[0] for el in weights
        ]  # get idxs that meet requirements

        # assemble a list of general weights
        self.total_weights = xp.zeros_like(weights[0])
        for el in weights:
            el = xp.asarray(el)
            self.weights.append(el[xp.array(el) > 0])  # remove non zero weights
            self.total_weights += el / len(weights)

    def _project(self, x: npt.NDArray) -> np.ndarray:
        # simultaneous projection
        xp = cp if self._use_gpu else np
        for el, block_idx in zip(self.weights, self.block_idxs):  # get mask and associated weights
            p = self.indexed_map(x, block_idx)
            (res_l, res_u) = self.bounds.indexed_residual(p, block_idx)
            # violated rows of the block (determined once, one device sync)
            idx = xp.flatnonzero((res_u < 0) | (res_l < 0))
            # signed violation of these rows: < 0 above the upper bound, > 0 below the
            # lower bound
            res = xp.minimum(res_u[idx], 0) - xp.minimum(res_l[idx], 0)
            if idx.size == 0:
                continue
            full_idx = block_idx[idx]

            x += self.algorithmic_relaxation * (
                self.inverse_row_norm[full_idx] * el[idx] * res @ self.A[full_idx, :]
            )

        return x

    def _proximity(self, x: npt.NDArray, proximity_measures: List) -> list[float]:
        # violation of the constraints, 0 where they are met
        res = self.bounds.violation(self.map(x))
        measures = []
        for measure in proximity_measures:
            if isinstance(measure, tuple):
                if measure[0] == "p_norm":
                    measures.append(self.total_weights @ (res ** measure[1]))
                else:
                    raise ValueError("Invalid proximity measure")
            elif isinstance(measure, str) and measure == "max_norm":
                measures.append(res.max())
            else:
                raise ValueError("Invalid proximity measure")
        return measures


class StringAveragedAMSHyperslab(HyperslabAlgorithm):
    """
    StringAveragedAMSHyperslab is a string averaged implementation of the
    AMS algorithm.

    Parameters
    ----------
    A : npt.NDArray or sparse.sparray
        Matrix for linear systems
    lb : npt.NDArray
        The lower bounds for the hyperslab.
    ub : npt.NDArray
        The upper bounds for the hyperslab.
    strings : List[List[int]]
        A list of lists, where each inner list represents a string of indices.
    algorithmic_relaxation : npt.NDArray or float, optional
        The relaxation parameter used by the algorithm, by default 1.0.
    relaxation : float, optional
        Outer relaxation parameter, applied to the entire solution of the iterate by default 1.0.
    weights : None or List[float], optional
        The weights for each string, by default None. If None, equal weights are assigned.
    proximity_flag : bool, optional
        A flag indicating whether to use proximity, by default True.
    """

    def __init__(
        self,
        A: npt.NDArray,
        lb: npt.NDArray,
        ub: npt.NDArray,
        strings: List[List[int]],
        algorithmic_relaxation: npt.NDArray | float = 1.0,
        relaxation: float = 1.0,
        weights: None | List[float] = None,
        proximity_flag: bool = True,
    ):

        super().__init__(A, lb, ub, algorithmic_relaxation, relaxation, proximity_flag)
        xp = cp if self._use_gpu else np
        self.strings = strings
        if weights is None:
            self.weights = xp.ones(len(strings)) / len(strings)
        else:
            if len(weights) != len(self.strings):
                raise ValueError("The number of weights must be equal to the number of strings.")
            self.weights = weights

    def _project(self, x):
        # string averaged projection
        x_c = x.copy()  # create a general copy of x
        x -= x  # reset x is this viable?
        for string, weight in zip(self.strings, self.weights):
            x_s = x_c.copy()  # generate a copy for individual strings
            for i in string:
                p_i = self.single_map(x_s, i)
                (res_li, res_ui) = self.bounds.single_residual(p_i, i)
                if res_ui < 0:
                    self.A.update_step(
                        x_s, self.algorithmic_relaxation * self.inverse_row_norm[i] * res_ui, i
                    )
                elif res_li < 0:
                    self.A.update_step(
                        x_s,
                        -1 * self.algorithmic_relaxation * self.inverse_row_norm[i] * res_li,
                        i,
                    )

            x += weight * x_s
        return x
