import numpy as np
import pytest
import scipy.sparse as sparse
from suppy.feasibility import DROPHyperslab, SimultaneousAMSHyperslab

try:
    import cupy as cp

    NO_GPU = False
except ImportError:
    NO_GPU = True


@pytest.fixture
def get_full_variables():
    # column 0 appears in two rows, column 1 in one -> s = [2, 1]
    A = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    lb = -np.ones(3)
    ub = np.ones(3)
    return A, lb, ub


@pytest.fixture
def get_sparse_variables(get_full_variables):
    A, lb, ub = get_full_variables
    return sparse.csr_array(A), lb, ub


def drop_reference(A, lb, ub, x, lam=1.0, w=None):
    """Vectorized DROP step for dense A."""
    m = A.shape[0]
    w = np.ones(m) if w is None else np.asarray(w, dtype=float)
    p = A @ x
    res = np.maximum(lb - p, 0) - np.maximum(p - ub, 0)
    s = (A != 0).sum(axis=0)
    inv_s = np.where(s > 0, 1 / np.where(s > 0, s, 1), 0)
    return x + lam * inv_s * (A.T @ (w * res / np.sum(A**2, axis=1)))


# ---------------------------------------------------------------------------
# DROPHyperslab: constructor
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["get_full_variables", "get_sparse_variables"])
def test_DROPHyperslab_constructor(fixture, request):
    A, lb, ub = request.getfixturevalue(fixture)
    alg = DROPHyperslab(A, lb, ub)
    assert np.allclose(alg.inv_nnz_counts, np.array([0.5, 1.0]))
    assert np.allclose(alg.step_weights, np.ones(3))
    # proximity weights stay normalized as in SimultaneousAMSHyperslab
    assert np.allclose(alg.weights, np.ones(3) / 3)


def test_DROPHyperslab_explicit_zeros_ignored():
    # stored zero in row 2, column 0 must not be counted
    A = sparse.csr_array(
        (np.array([1.0, 1.0, 0.0, 1.0]), np.array([0, 0, 0, 1]), np.array([0, 1, 2, 4])),
        shape=(3, 2),
    )
    alg = DROPHyperslab(A, -np.ones(3), np.ones(3))
    assert np.allclose(alg.inv_nnz_counts, np.array([0.5, 1.0]))


def test_DROPHyperslab_empty_column():
    A = np.array([[1.0, 0.0], [1.0, 0.0]])
    alg = DROPHyperslab(A, -np.ones(2), np.ones(2))
    assert np.allclose(alg.inv_nnz_counts, np.array([0.5, 0.0]))
    proj = alg.project(np.array([3.0, 5.0]))
    # column 1 is not touched by any constraint
    assert np.allclose(proj, np.array([1.0, 5.0]))


def test_DROPHyperslab_wrong_weight_length(get_full_variables):
    A, lb, ub = get_full_variables
    with pytest.raises(ValueError):
        DROPHyperslab(A, lb, ub, weights=[1.0, 1.0])


# ---------------------------------------------------------------------------
# DROPHyperslab: projection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", ["get_full_variables", "get_sparse_variables"])
def test_DROPHyperslab_project_upper(fixture, request):
    A, lb, ub = request.getfixturevalue(fixture)
    alg = DROPHyperslab(A, lb, ub)
    # x = [2, 2]: all rows exceed ub by 1; A^T res = [-2, -1]; scaled by
    # 1/s = [1/2, 1] -> step [-1, -1]
    proj = alg.project(np.array([2.0, 2.0]))
    assert np.allclose(proj, np.array([1.0, 1.0]))


@pytest.mark.parametrize("fixture", ["get_full_variables", "get_sparse_variables"])
def test_DROPHyperslab_project_lower(fixture, request):
    A, lb, ub = request.getfixturevalue(fixture)
    alg = DROPHyperslab(A, lb, ub)
    # x = [-3, 0]: rows 0, 1 are 2 below lb; A^T res = [4, 0] -> step [2, 0]
    proj = alg.project(np.array([-3.0, 0.0]))
    assert np.allclose(proj, np.array([-1.0, 0.0]))


def test_DROPHyperslab_feasible_point_unchanged(get_full_variables):
    A, lb, ub = get_full_variables
    alg = DROPHyperslab(A, lb, ub)
    proj = alg.project(np.array([0.5, -0.5]))
    assert np.allclose(proj, np.array([0.5, -0.5]))


def test_DROPHyperslab_weights(get_full_variables):
    A, lb, ub = get_full_variables
    alg = DROPHyperslab(A, lb, ub, weights=[2.0, 1.0, 1.0])
    assert np.allclose(alg.weights, np.array([0.5, 0.25, 0.25]))
    # A^T (w * res) = [-3, -1]; scaled by [1/2, 1] -> [-1.5, -1]
    proj = alg.project(np.array([2.0, 2.0]))
    assert np.allclose(proj, np.array([0.5, 1.0]))


def test_DROPHyperslab_algorithmic_relaxation(get_full_variables):
    A, lb, ub = get_full_variables
    alg = DROPHyperslab(A, lb, ub, algorithmic_relaxation=0.5)
    proj = alg.project(np.array([2.0, 2.0]))
    assert np.allclose(proj, np.array([1.5, 1.5]))


def test_DROPHyperslab_relaxation(get_full_variables):
    A, lb, ub = get_full_variables
    alg = DROPHyperslab(A, lb, ub, relaxation=0.5)
    # unrelaxed result [1, 1]: [2, 2] + 0.5 * ([1, 1] - [2, 2]) = [1.5, 1.5]
    proj = alg.project(np.array([2.0, 2.0]))
    assert np.allclose(proj, np.array([1.5, 1.5]))


def test_DROPHyperslab_dense_matrix_equals_simultaneous():
    # for a matrix without zeros every s_j = m, so DROP equals the
    # simultaneous projection with weights 1/m
    rng = np.random.default_rng(0)
    A = rng.uniform(0.5, 1.5, size=(6, 4))
    lb, ub = -np.ones(6), np.ones(6)
    x = rng.normal(size=4) * 5
    drop = DROPHyperslab(A, lb, ub).project(x.copy())
    sim = SimultaneousAMSHyperslab(A, lb, ub).project(x.copy())
    assert np.allclose(drop, sim)


@pytest.mark.parametrize("use_sparse", [False, True])
def test_DROPHyperslab_matches_reference(use_sparse):
    rng = np.random.default_rng(1)
    A = rng.normal(size=(20, 8)) * (rng.uniform(size=(20, 8)) < 0.3)
    A[np.arange(20), np.arange(20) % 7] += 1.0  # no empty rows
    A[0, :] = 1.0  # guarantee overlap
    A[:, 7] = 0.0  # one empty column
    lb = -rng.uniform(0.1, 1.0, size=20)
    ub = rng.uniform(0.1, 1.0, size=20)
    w = rng.uniform(0.5, 2.0, size=20)
    x = rng.normal(size=8) * 3
    expected = drop_reference(A, lb, ub, x.copy(), lam=1.3, w=w)
    A_in = sparse.csr_array(A) if use_sparse else A
    alg = DROPHyperslab(A_in, lb, ub, algorithmic_relaxation=1.3, weights=w)
    assert np.allclose(alg.project(x.copy()), expected)


def test_DROPHyperslab_solve_converges(get_sparse_variables):
    A, lb, ub = get_sparse_variables
    alg = DROPHyperslab(A, lb, ub)
    x = alg.solve(np.array([10.0, -7.0]), max_iter=100)
    assert np.all(A @ x <= ub + 1e-8)
    assert np.all(A @ x >= lb - 1e-8)


def test_DROPHyperslab_proximity(get_full_variables):
    # inherited from SimultaneousAMSHyperslab with weights 1/3:
    # x = [2, 2] -> violations [1, 1, 1] -> p_norm 2 = 1
    A, lb, ub = get_full_variables
    alg = DROPHyperslab(A, lb, ub)
    prox = alg.proximity(np.array([2.0, 2.0]), [("p_norm", 2), "max_norm"])
    assert np.isclose(prox[0], 1.0)
    assert np.isclose(prox[1], 1.0)


@pytest.mark.skipif(NO_GPU, reason="CuPy not available")
@pytest.mark.parametrize("use_sparse", [False, True])
def test_DROPHyperslab_gpu_matches_cpu(use_sparse):
    import cupyx.scipy.sparse as csparse

    rng = np.random.default_rng(2)
    A = rng.normal(size=(20, 8)) * (rng.uniform(size=(20, 8)) < 0.3)
    A[np.arange(20), np.arange(20) % 8] += 1.0  # no empty rows
    lb = -rng.uniform(0.1, 1.0, size=20)
    ub = rng.uniform(0.1, 1.0, size=20)
    x = rng.normal(size=8) * 3
    cpu = DROPHyperslab(A, lb, ub).project(x.copy())
    A_gpu = csparse.csr_matrix(cp.asarray(A)) if use_sparse else cp.asarray(A)
    gpu = DROPHyperslab(A_gpu, cp.asarray(lb), cp.asarray(ub)).project(cp.asarray(x))
    assert np.allclose(gpu.get(), cpu, rtol=1e-10, atol=1e-12)
