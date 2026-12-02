"""Normal superiorization algorithm."""
from typing import List, Callable
import numpy as np
import time
import numpy.typing as npt
from suppy.utils import ensure_float_array
from suppy.utils._array_helper import to_host_floats, stack_to_numpy
from suppy.perturbations import Perturbation
from ._sup import FeasibilityPerturbation
from suppy.projections import Projection

try:
    import cupy as cp

    NO_GPU = False
except ImportError:
    cp = np
    NO_GPU = True


class Superiorization(FeasibilityPerturbation):
    """
    Superiorization algorithm for constrained optimization problems.

    Parameters
    ----------
    basic : Callable
        The underlying feasibility seeking algorithm.
    perturbation_scheme : Perturbation
        The perturbation scheme to be used for superiorization.

    Attributes
    ----------
    basic : Callable
        The underlying feasibility seeking algorithm.
    perturbation_scheme : Perturbation
        The perturbation scheme to be used for superiorization.
    objective_tol : float
        Tolerance for the objective function value change to determine stopping criteria.
    prox_tol : float
        Tolerance for the constraint proximity value change to determine stopping criteria.
    _k : int
        The current iteration number.
    all_x : list | None
        List of all points achieved during the optimization process, only stored if requested by the user.
    all_function_values : list | None
        List of all objective function values achieved during the optimization process, only stored if requested by the user.
    all_x_function_reduction : list | None
        List of all points achieved via the function reduction step, only stored if requested by the user.
    all_function_values_function_reduction : list | None
        List of all objective function values achieved via the function reduction step, only stored if requested by the user.
    all_x_basic : list | None
        List of all points achieved via the basic feasibility seeking algorithm, only stored if requested by the user.
    all_function_values_basic : list | None
        List of all objective function values achieved via the basic feasibility seeking algorithm, only stored if requested by the user.
    """

    def __init__(
        self,
        basic: Projection,
        perturbation_scheme: Perturbation,
    ):

        super().__init__(basic)
        self.perturbation_scheme = perturbation_scheme

        # initialize some variables for the algorithms
        self._k = 0
        self.t = []
        self.t_it = []

        # initialize some arrays for storing of results
        self.all_x = []
        self.all_function_values = []  # array storing all objective function values
        self.proximities = []  # array storing all proximity function values

        self.all_x_function_reduction = []
        self.all_function_values_function_reduction = []
        self.proximities_function_reduction = []

        self.all_x_basic = []
        self.all_function_values_basic = []
        self.proximities_basic = []

    @ensure_float_array
    def solve(
        self,
        x_0: npt.NDArray,
        max_iter: int = 10,
        prox_tol: float = 1e-6,
        del_prox_tol: float = 1e-8,
        del_prox_n: int = 5,
        del_objective_tol: float = 1e-6,
        del_objective_n: int = 5,
        proximity_measures: List | None = None,
        storage: bool = False,
        storage_iters: List[int] | int | None = None,
        store_function_reduction: bool = False,
        alternative_stopping_criterion: Callable | None = None,
        alternative_stopping_criterion_initial_call: Callable | None = None,
        callback: Callable | None = None,
    ) -> np.ndarray:
        """
        Solve the optimization problem using the superiorization method.

        Parameters
        ----------
        x_0 : npt.NDArray
            Initial guess for the solution.
        max_iter : int, optional
            Maximum number of iterations to perform (default is 10).
        prox_tol : float, optional
            Tolerance for the constraint function value to determine stopping criteria, by default 1e-6.
        del_prox_tol : float, optional
            Tolerance for the proximity function value change to determine stopping criteria, by default 1e-8.
        del_prox_n : int, optional
            Number of iterations with proximity changes below the threshold to determine stopping criteria, by default 5.
        proximity_measures : List, optional
            The proximity measures to calculate, by default None. Right now only the first in the list is used to check the feasibility.
        del_objective_tol : float, optional
            Tolernace for the objective function value to determine stopping criteria, by default 1e-6.
        del_objective_n : int, optional
            Number of iterations with objective function changes below the threshold to determine stopping criteria, by default 5.
        storage : bool, optional
            If True, store intermediate results (default is False).
        storage_iters : List[int] or int, optional
            Controls which iterations are stored (when storage=True). If None, all iterations are stored.
            If a list of ints, only those iteration indices are stored (0 = initial point).
            If an int, storage occurs every that many iterations.
        store_function_reduction : bool, optional
            If True, store the intermediate iterate, function and proximity values
            obtained right after the perturbation (function reduction) step. If False, this
            intermediate snapshot is skipped; only the basic (post feasibility-step) values are
            recorded each iteration. The stopping criterion is unaffected as it is based on the
            basic iterates. Perturbation schemes that need the proximity after the
            perturbation (``requires_function_reduction_proximity``) receive it in either case.
        alternative_stopping_criterion : callable, optional
            Alternative stopping criterion
        alternative_stopping_criterion_initial_call : callable, optional
            Initial call for an alternative stopping criterion
        callback : callable, optional
            User-defined function called after each iteration as
            ``callback(x, k)``, where ``x`` is the current iterate and ``k`` the
            completed iteration index. If it returns a truthy value, the
            iteration stops. By default None.

        Returns
        -------
        npt.NDArray
            The superiorized solution.
        """

        def _should_store(idx):
            if storage_iters is None:
                return True
            if isinstance(storage_iters, int):
                return idx % storage_iters == 0
            return idx in storage_iters

        if proximity_measures is None:
            proximity_measures = [("p_norm", 2)]
        else:
            # TODO: check that proximity measures are valid
            _ = None
        # initialization of variables

        self.perturbation_scheme.reset()  # reset the perturbation scheme
        self.basic.reset()  # reset state of the basic algorithm (e.g. momentum)

        self._n_tol_objective = 0
        self._n_tol_prox = 0

        x = x_0

        # initial function and proximity values

        self._initial_storage(
            x,
            storage and _should_store(0),
            self.perturbation_scheme.func(x_0),
            self.basic.proximity(x_0, proximity_measures),
        )

        self._k = 0  # reset counter if necessary

        if alternative_stopping_criterion_initial_call is not None:
            stop = alternative_stopping_criterion_initial_call(x, self)
        else:
            stop = False  # criterion for stopping the algorithm

        # reset timing storage so repeated solve calls do not accumulate
        self.t = [0]
        self.t_it = []
        t_current = time.time()
        t_init = t_current

        # the proximity of the perturbed iterate is evaluated when it is stored or when the
        # perturbation scheme needs it in `post_step` (e.g. the adaptive step size)
        eval_p_perturbed = (
            store_function_reduction
            or self.perturbation_scheme.requires_function_reduction_proximity
        )

        while self._k < max_iter and not stop:
            self.perturbation_scheme.pre_step(
                x,
                last_proximity=self.proximities[-1],
                last_proximity_basic=self.proximities_basic[-1],
                last_proximity_function_reduction=self.proximities_function_reduction[-1],
                last_function_value=self.all_function_values[-1],
                last_function_value_basic=self.all_function_values_basic[-1],
            )  # perform any pre-step actions of the perturbation scheme

            # iterate at the start of the iteration, its objective value is known
            x_start = x.copy()

            # perform the perturbation schemes update step
            x = self.perturbation_scheme.perturbation_step(x)
            # objective value at the perturbed iterate (None if unknown and not stored)
            f_perturbed = self.perturbation_scheme.func_value_after_step(
                x, evaluate=store_function_reduction
            )
            if eval_p_perturbed:
                p_perturbed = self.basic.proximity(x, proximity_measures)
            else:
                p_perturbed = self.proximities_function_reduction[-1]
            if store_function_reduction:
                self.storage(
                    x,
                    kind="function_reduction",
                    storage=storage and _should_store(self._k + 1),
                    f=f_perturbed,
                    p=p_perturbed,
                )

            self.perturbation_scheme.post_step(
                x,
                last_proximity=self.proximities[-1],
                last_proximity_basic=self.proximities_basic[-1],
                last_proximity_function_reduction=p_perturbed,
                last_function_value=self.all_function_values[-1],
                last_function_value_basic=self.all_function_values_basic[-1],
            )  # perform any post-step actions of the perturbation scheme

            # last iterate with known objective value, compared after the basic step
            # (copied since the basic step may change x in place)
            if f_perturbed is not None:
                x_known, f_known = x.copy(), f_perturbed
            else:
                x_known, f_known = x_start, self.all_function_values_basic[-1]

            # perform basic step
            x = self.basic.step(x)

            # check current function and proximity values
            self.storage(
                x,
                kind="basic",
                storage=storage and _should_store(self._k + 1),
                f=self._func_after_basic_step(x, x_known, f_known),
                p=self.basic.proximity(x, proximity_measures),
            )

            self._k += 1

            # enable different stopping criteria for different superiorization algorithms
            if alternative_stopping_criterion is not None:
                stop = alternative_stopping_criterion(x, self)
            else:
                stop = self._stopping_criterion(
                    del_objective_tol, del_objective_n, prox_tol, del_prox_tol, del_prox_n
                )
            if callback is not None and callback(x, self._k):
                stop = True

            self._additional_action(x)
            self.t.append(time.time() - t_init)
            self.t_it.append(time.time() - t_current)
            t_current = time.time()
        self._post_step(x)

        return x

    def _stopping_criterion(
        self,
        del_objective_tol: float,
        del_objective_n: int,
        prox_tol: float,
        del_prox_tol: float,
        del_prox_n: int,
    ) -> bool:
        """
        Determine if the stopping criterion for the optimization process are
        met.

        Parameters
        ----------
        del_objective_tol : float, optional
            Tolernace for the objective function value to determine stopping criteria, by default 1e-6.
        del_objective_n : int, optional
            Number of iterations with objective function changes below the threshold to determine stopping criteria, by default 5.
        prox_tol : float, optional
            Tolerance for the constraint function value to determine stopping criteria, by default 1e-6.
        del_prox_tol : float, optional
            Tolerance for the proximity function value change to determine stopping criteria, by default 1e-8.
        del_prox_n : int, optional
            Number of iterations with proximity changes below the threshold to determine stopping criteria, by default 5.

        Returns
        -------
        bool
            True if the stopping criteria are met, False otherwise.
        """

        # all values needed below in one transfer to the host (a single device
        # synchronization on the GPU)
        f_prev, f_curr, p_prev, p_curr = to_host_floats(
            self.all_function_values_basic[-2],
            self.all_function_values_basic[-1],
            self.proximities_basic[-2][0],
            self.proximities_basic[-1][0],
        )

        stop_objective = False  # variable to check if the objective function criteria is met
        # check objective function criteria f_(k+1)-f_k<= (delta f)* is met in last n_tol_objective iterations
        # the stopping criterion is based on the basic (post feasibility-step) iterates so that it
        # is independent of whether the intermediate function_reduction values are stored
        if abs(f_prev - f_curr) / max(1, f_prev) < del_objective_tol:
            self._n_tol_objective += 1
        else:
            self._n_tol_objective = 0
        if (
            self._n_tol_objective >= del_objective_n
        ):  # n objective function changes below threshold
            stop_objective = True

        stop_prox = False  # variable to check if the proximity criteria is met
        # check if proximity values are below the threshold
        if p_curr < prox_tol:  # proximity below goal/tolerance
            stop_prox = True

        # check if the proximity changes are below tolerance level
        if abs(p_prev - p_curr) / max(1, p_prev) < del_prox_tol:
            self._n_tol_prox += 1
        else:
            self._n_tol_prox = 0
        if self._n_tol_prox >= del_prox_n:  # n proximity changes below threshold
            stop_prox = True

        # check if both criteria are met
        return stop_objective and stop_prox

    def _additional_action(self, x: npt.NDArray):
        """
        Perform an additional action on the input, in case it is needed.

        Parameters
        ----------
        x : npt.NDArray
            The current iterate

        Returns
        -------
        None
        """

    def _func_after_basic_step(self, x: npt.NDArray, x_known: npt.NDArray, f_known):
        """
        Objective value after the basic step.

        Reuses `f_known` if the iterate equals `x_known`, e.g. if the basic
        step did not change the (already feasible) perturbed iterate or the
        iteration returned to its starting point, otherwise evaluates the
        objective. The comparison costs one device synchronization on the
        GPU but can save an objective evaluation.

        Parameters
        ----------
        x : npt.NDArray
            The iterate after the basic step.
        x_known : npt.NDArray
            The last iterate whose objective value is known.
        f_known : float
            The objective value at `x_known`.

        Returns
        -------
        float
            The objective value at `x`.
        """
        xp = cp if isinstance(x, cp.ndarray) else np
        if xp.array_equal(x, x_known):
            return f_known
        return self.perturbation_scheme.func(x)

    def _initial_storage(self, x, storage, f, p):
        """
        Initializes storage for objective values and appends initial values.

        Parameters
        ----------
        x : array-like
            Initial values of the variables.
        f : array-like
            Initial values of the objective function.
        p : array-like
            Proximity function value
        """
        # reset objective values
        self.all_x = []
        self.all_function_values = []  # array storing all objective function values
        self.proximities = []  # array storing all proximity function values

        self.all_x_function_reduction = []
        self.all_function_values_function_reduction = []
        self.proximities_function_reduction = []

        self.all_x_basic = []
        self.all_function_values_basic = []
        self.proximities_basic = []

        # append initial values
        self.all_function_values.append(f)
        self.all_function_values_basic.append(f)
        self.all_function_values_function_reduction.append(f)

        self.proximities.append(p)
        self.proximities_basic.append(p)
        self.proximities_function_reduction.append(p)

        if storage and isinstance(x, np.ndarray):
            self.all_x.append(x.copy())
            self.all_x_basic.append(x.copy())
            self.all_x_function_reduction.append(x.copy())

        elif storage:
            self.all_x.append(x.get())
            self.all_x_basic.append(x.get())
            self.all_x_function_reduction.append(x.get())

    def storage(
        self,
        x: npt.NDArray,
        kind: str,
        storage: bool = True,
        f: float | None = None,
        p: list | None = None,
    ):
        """
        Stores the given values of x and f into the corresponding lists.

        Parameters
        ----------
        x : npt.NDArray
            The current value of the variable x to be stored.
        kind : str
            The type of storage to be used, either "function_reduction" or "basic".
        storage : bool, optional
            If True, store the values of x
        """

        # always store all function and proximity values
        self.all_function_values.append(f)
        self.proximities.append(p)
        if storage and isinstance(x, np.ndarray):
            self.all_x.append(x.copy())
        elif storage:
            self.all_x.append((x.get()))

        if kind == "function_reduction":
            self.all_function_values_function_reduction.append(f)
            self.proximities_function_reduction.append(p)

            if storage and isinstance(x, np.ndarray):
                self.all_x_function_reduction.append(x.copy())
            elif storage:
                self.all_x_function_reduction.append((x.get()))

        elif kind == "basic":
            self.all_function_values_basic.append(f)
            self.proximities_basic.append(p)

            if storage and isinstance(x, np.ndarray):
                self.all_x_basic.append(x.copy())
            elif storage:
                self.all_x_basic.append((x.get()))

        else:
            raise ValueError("Invalid storage type. Use 'function_reduction' or 'basic'.")

    def _post_step(self, x: npt.NDArray):
        """
        Perform an action after the optimization process has finished.

        Parameters
        ----------
        x : array-like
            The current value of the variable x.

        Returns
        -------
        None
        """

        self.all_x = np.array(self.all_x)
        self.all_x_function_reduction = np.array(self.all_x_function_reduction)
        self.all_x_basic = np.array(self.all_x_basic)

        # one transfer per list instead of one per stored value
        self.all_function_values = stack_to_numpy(self.all_function_values)
        self.all_function_values_function_reduction = stack_to_numpy(
            self.all_function_values_function_reduction
        )
        self.all_function_values_basic = stack_to_numpy(self.all_function_values_basic)
        self.proximities = stack_to_numpy(self.proximities)
        self.proximities_function_reduction = stack_to_numpy(self.proximities_function_reduction)
        self.proximities_basic = stack_to_numpy(self.proximities_basic)
