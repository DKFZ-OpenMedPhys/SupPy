import numpy as np
import pytest
import scipy.sparse as sparse
from suppy.feasibility import SequentialWeightedAMSHyperslab
from suppy.utils import LinearMapping


@pytest.fixture
def get_full_variables():
    A = np.array([[1, 1], [-1, 1], [1, 0], [0, 1]])
    lb = np.array([-2, -2, -3 / 2, -3 / 2])
    ub = -1 * lb
    return A, lb, ub


@pytest.fixture
def get_sparse_variables():
    A = sparse.csr_matrix([[1, 1], [-1, 1], [1, 0], [0, 1]])
    lb = np.array([-2, -2, -3 / 2, -3 / 2])
    ub = -1 * lb
    return A, lb, ub


@pytest.fixture
def get_SequentialWeightedAMSHyperslab_input(get_full_variables):
    A, lb, ub = get_full_variables
    return SequentialWeightedAMSHyperslab(A, lb, ub, algorithmic_relaxation=1.5), A, lb, ub


@pytest.fixture
def get_SequentialWeightedAMSHyperslab_input_sparse(get_sparse_variables):
    A, lb, ub = get_sparse_variables
    return SequentialWeightedAMSHyperslab(A, lb, ub, algorithmic_relaxation=1.5), A, lb, ub


def test_SequentialWeightedAMSHyperslab_constructor_no_weights_full(
    get_SequentialWeightedAMSHyperslab_input,
):
    """
    Test the SequentialWeightedAMSHyperslab constructor with no weights and
    full
    matrix.
    """
    alg, A, lb, ub = get_SequentialWeightedAMSHyperslab_input

    alg = SequentialWeightedAMSHyperslab(A, lb, ub, algorithmic_relaxation=1.5)
    assert np.array_equal(alg.A, A)
    assert np.array_equal(alg.bounds.l, lb)
    assert np.array_equal(alg.bounds.u, ub)
    assert np.array_equal(alg.cs, np.arange(len(A)))
    assert alg.algorithmic_relaxation == 1.5
    assert alg.relaxation == 1.0
    assert np.all(alg.weights == np.ones(len(A)))


def test_SequentialWeightedAMSHyperslab_constructor_no_weights_sparse(
    get_SequentialWeightedAMSHyperslab_input_sparse,
):
    """
    Test the SequentialWeightedAMSHyperslab constructor with no weights and
    sparse
    matrix.
    """
    alg, A, lb, ub = get_SequentialWeightedAMSHyperslab_input_sparse

    alg = SequentialWeightedAMSHyperslab(A, lb, ub, algorithmic_relaxation=1.5)

    assert isinstance(alg.A, LinearMapping)
    assert np.array_equal(alg.A.todense(), A.todense())
    assert np.array_equal(alg.bounds.l, lb)
    assert np.array_equal(alg.bounds.u, ub)
    assert np.array_equal(alg.cs, np.arange(A.shape[0]))
    assert alg.algorithmic_relaxation == 1.5
    assert alg.relaxation == 1.0
    assert np.all(alg.weights == np.ones(A.shape[0]))


def test_SequentialWeightedAMSHyperslab_constructor_custom_weights(get_full_variables):
    """Test the SequentialWeightedAMSHyperslab constructor with custom weights."""
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(
        A, lb, ub, algorithmic_relaxation=1.5, weights=np.ones(len(A))
    )

    assert isinstance(alg.A, LinearMapping)
    assert np.array_equal(alg.A, A)
    assert np.array_equal(alg.bounds.l, lb)
    assert np.array_equal(alg.bounds.u, ub)
    assert np.array_equal(alg.cs, np.arange(len(A)))
    assert alg.algorithmic_relaxation == 1.5
    assert alg.relaxation == 1.0
    assert np.all(alg.weights == np.ones(len(A)))
    assert alg.temp_weight_decay == 1.0

    # does weight decay work?


def test_SequentialWeightedAMSHyperslab_weight_decay_full(get_full_variables):
    """Test the weight decay of the SequentialWeightedAMSHyperslab class."""
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(A, lb, ub, weights=np.ones(len(A)), weight_decay=0.5)

    x_1 = np.array([2.0, 2.0])
    x_n = alg.step(x_1)
    assert np.all(abs(x_n - np.array([1, 1])) < 1e-10)
    assert np.array_equal(x_n, x_1)
    assert alg.temp_weight_decay == 0.5


def test_SequentialWeightedAMSHyperslab_weight_decay_sparse(get_sparse_variables):
    """Test the weight decay of the SequentialWeightedAMSHyperslab class."""
    A, lb, ub = get_sparse_variables
    alg = SequentialWeightedAMSHyperslab(A, lb, ub, weights=np.ones(A.shape[0]), weight_decay=0.5)

    x_1 = np.array([2.0, 2.0])
    x_n = alg.step(x_1)
    assert np.all(abs(x_n - np.array([1, 1])) < 1e-10)
    assert np.array_equal(x_n, x_1)
    assert alg.temp_weight_decay == 0.5


def test_SequentialWeightedAMSHyperslab_weight_decay_step_full(get_full_variables):
    """Test the weight decay of the SequentialWeightedAMSHyperslab class."""
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(
        A, lb, ub, algorithmic_relaxation=1.5, weights=np.ones(len(A))
    )
    alg.temp_weight_decay = 2 / 3
    assert alg.temp_weight_decay == 2 / 3

    x_1 = np.array([2.0, 2.0])
    x_2 = np.array([1.0, 3.0])
    x_3 = np.array([0.0, 3.0])
    x_4 = np.array([-2.0, 2.0])
    x_5 = np.array([-3.0, 0.0])

    x_n = alg.step(x_1)
    assert np.all(abs(x_n - np.array([1, 1])) < 1e-10)
    assert np.array_equal(x_n, x_1)

    # check that project gives the same result as step
    x_1 = np.array([2.0, 2.0])
    x_proj = alg.project(x_1)
    assert np.all(abs(x_proj - np.array([1, 1])) < 1e-10)
    assert np.array_equal(x_proj, x_1)
    assert np.array_equal(x_proj, x_n)

    x_n = alg.step(x_2)
    assert np.all(abs(x_n - np.array([0, 1.5])) < 1e-10)
    assert np.array_equal(x_n, x_2)

    x_n = alg.step(x_3)
    assert np.all(abs(x_n - np.array([0, 1.5])) < 1e-10)
    assert np.array_equal(x_n, x_3)

    x_n = alg.step(x_4)
    assert np.all(abs(x_n - np.array([-1, 1])) < 1e-10)
    assert np.array_equal(x_n, x_4)

    x_n = alg.step(x_5)
    assert np.all(abs(x_n - np.array([-1.5, 0])) < 1e-10)
    assert np.array_equal(x_n, x_5)


def test_SequentialWeightedAMSHyperslab_weight_decay_step_sparse(get_sparse_variables):
    """Test the weight decay of the SequentialWeightedAMSHyperslab class."""
    A, lb, ub = get_sparse_variables
    alg = SequentialWeightedAMSHyperslab(
        A, lb, ub, algorithmic_relaxation=1.5, weights=np.ones(A.shape[0])
    )
    alg.temp_weight_decay = 2 / 3
    assert alg.temp_weight_decay == 2 / 3

    x_1 = np.array([2.0, 2.0])
    x_2 = np.array([1.0, 3.0])
    x_3 = np.array([0.0, 3.0])
    x_4 = np.array([-2.0, 2.0])
    x_5 = np.array([-3.0, 0.0])

    x_n = alg.step(x_1)
    assert np.all(abs(x_n - np.array([1, 1])) < 1e-10)
    assert np.array_equal(x_n, x_1)

    # check that project gives the same result as step
    x_1 = np.array([2.0, 2.0])
    x_proj = alg.project(x_1)
    assert np.all(abs(x_proj - np.array([1, 1])) < 1e-10)
    assert np.array_equal(x_proj, x_1)
    assert np.array_equal(x_proj, x_n)

    x_n = alg.step(x_2)
    assert np.all(abs(x_n - np.array([0, 1.5])) < 1e-10)
    assert np.array_equal(x_n, x_2)

    x_n = alg.step(x_3)
    assert np.all(abs(x_n - np.array([0, 1.5])) < 1e-10)
    assert np.array_equal(x_n, x_3)

    x_n = alg.step(x_4)
    assert np.all(abs(x_n - np.array([-1, 1])) < 1e-10)
    assert np.array_equal(x_n, x_4)

    x_n = alg.step(x_5)
    assert np.all(abs(x_n - np.array([-1.5, 0])) < 1e-10)
    assert np.array_equal(x_n, x_5)


def test_SequentialWeightedAMSHyperslab_proximity_full(get_SequentialWeightedAMSHyperslab_input):
    """Test the proximity function of the SequentialWeightedAMSHyperslab class."""
    alg, A, lb, ub = get_SequentialWeightedAMSHyperslab_input

    x_1 = np.array([1.2, 1.2])
    x_2 = np.array([2.0, 2.0])
    x_3 = np.array([-1.2, -1.2])
    x_4 = np.array([-2.0, -2.0])
    x_5 = np.array([2.0, -2.0])

    prox_measures = []
    no_prox = alg.proximity(x_1, prox_measures)
    assert no_prox.size == 0

    prox_measures = [("p_norm", 2), "max_norm"]
    prox_1 = alg.proximity(x_1, prox_measures)
    prox_2 = alg.proximity(x_2, prox_measures)
    prox_3 = alg.proximity(x_3, prox_measures)
    prox_4 = alg.proximity(x_4, prox_measures)
    prox_5 = alg.proximity(x_5, prox_measures)

    assert np.abs(prox_1[0] - 0.04) < 1e-10
    assert np.abs(prox_1[1] - 0.4) < 1e-10

    assert np.abs(prox_2[0] - 9 / 8) < 1e-10
    assert np.abs(prox_2[1] - 2) < 1e-10

    assert np.abs(prox_3[0] - 0.04) < 1e-10
    assert np.abs(prox_3[1] - 0.4) < 1e-10

    assert np.abs(prox_4[0] - 9 / 8) < 1e-10
    assert np.abs(prox_4[1] - 2) < 1e-10

    assert np.abs(prox_5[0] - 9 / 8) < 1e-10
    assert np.abs(prox_5[1] - 2) < 1e-10


# ---------------------------------------------------------------------------
# SequentialWeightedAMSHyperslab: options and branches
# ---------------------------------------------------------------------------


def test_SequentialWeightedAMSHyperslab_weight_decay_accumulates(get_full_variables):
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(A, lb, ub, weights=np.ones(len(A)), weight_decay=0.5)
    assert alg.temp_weight_decay == 1.0
    # the decay is applied multiplicatively after every projection sweep
    alg.step(np.array([2.0, 2.0]))
    assert alg.temp_weight_decay == 0.5
    alg.step(np.array([2.0, 2.0]))
    assert alg.temp_weight_decay == 0.25


def test_SequentialWeightedAMSHyperslab_weighted_proximity(get_full_variables):
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(A, lb, ub, weights=np.array([2.0, 1.0, 1.0, 1.0]))
    # x = [2, 2]: residuals [2, 0, 0.5, 0.5];
    # p_norm 2: (w @ res^2) / w.sum() = (2*4 + 0 + 0.25 + 0.25) / 5 = 1.7
    prox = alg.proximity(np.array([2.0, 2.0]), [("p_norm", 2), "max_norm"])
    assert np.abs(prox[0] - 1.7) < 1e-10
    assert np.abs(prox[1] - 2.0) < 1e-10


# ---------------------------------------------------------------------------
# Property / invariant tests
# ---------------------------------------------------------------------------


def test_SequentialWeightedAMSHyperslab_defaults_match_sequential(get_full_variables):
    # with unit weights and no decay every update reduces to the plain
    # sequential AMS step
    from suppy.feasibility import SequentialAMSHyperslab

    A, lb, ub = get_full_variables
    alg_w = SequentialWeightedAMSHyperslab(A, lb, ub)
    alg_s = SequentialAMSHyperslab(A, lb, ub)
    rng = np.random.default_rng(42)
    for _ in range(5):
        x = 4 * rng.standard_normal(2)
        assert np.allclose(alg_w.project(x.copy()), alg_s.project(x.copy()))


def test_SequentialWeightedAMSHyperslab_project_idempotent_on_feasible(get_full_variables):
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(A, lb, ub)
    x = np.array([0.5, 0.5])
    assert np.array_equal(alg.project(x.copy()), x)


# ---------------------------------------------------------------------------
# Backend / dtype
# ---------------------------------------------------------------------------


def test_SequentialWeightedAMSHyperslab_solve_int_input(get_full_variables):
    A, lb, ub = get_full_variables
    alg = SequentialWeightedAMSHyperslab(A, lb, ub)
    # @ensure_float_array coerces the integer starting point to float64
    x_n = alg.solve(np.array([2, 2]), max_iter=100)
    assert np.issubdtype(x_n.dtype, np.floating)


def test_SequentialWeightedAMSHyperslab_cupy_backend(get_full_variables):
    cp = pytest.importorskip("cupy")
    try:
        cp.zeros(1)  # cupy can be installed without a usable GPU
    except Exception:
        pytest.skip("cupy installed but no usable GPU")

    A, lb, ub = get_full_variables
    x_np = SequentialWeightedAMSHyperslab(A, lb, ub).step(np.array([2.0, 2.0]))

    alg_cp = SequentialWeightedAMSHyperslab(cp.asarray(A), cp.asarray(lb), cp.asarray(ub))
    x_cp = alg_cp.step(cp.asarray([2.0, 2.0]))
    assert isinstance(x_cp, cp.ndarray)  # no silent device -> host transfer
    assert np.allclose(cp.asnumpy(x_cp), x_np, rtol=1e-10, atol=1e-12)
