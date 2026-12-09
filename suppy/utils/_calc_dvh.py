import numpy as np


def calc_dvh(dose, idxs: list):
    """
    Calculate cumulative dose-volume histograms (DVHs) for several
    structures.

    Parameters
    ----------
    dose : npt.NDArray
        Dose per voxel, flattened to a 1D array.
    idxs : list of npt.NDArray
        One array of voxel indices (into `dose`) per structure.

    Returns
    -------
    dvh : list of npt.NDArray
        For each structure, the fraction of its voxels that receive at least
        the dose of the corresponding entry in `dose_grid`.
    dose_grid : npt.NDArray
        The 1000 dose values at which the DVHs are evaluated, evenly spaced
        from 0 to 1.05 times the maximum dose.
    """
    d_max = np.max(dose)
    n = 1000
    dose_grid = np.linspace(0, 1.05 * d_max, n)
    dvh = []
    for struct in idxs:
        n_struct = dose[struct].shape[0]
        dvh.append((dose[struct, None] >= dose_grid).sum(axis=0) / n_struct)
    return dvh, dose_grid
