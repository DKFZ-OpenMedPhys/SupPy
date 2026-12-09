# Set up of scripts used in the paper
This file gives a quick introduction on how to reproduce the results of the paper
"GPU-accelerated superiorization on constrained physical problems with SupPy".
All calculations were run with SupPy v0.5.1.

## Overview: results in the paper and the scripts producing them

Runtimes are approximate and were measured on the hardware described in the paper
(NVIDIA RTX 3500 Ada Laptop GPU, Intel i9-13980HX). Figure and table numbers refer to the revised
manuscript. Input data are not part of the
repository; see the sections below for how to obtain or generate them.

| Result in the paper | Script | Input data | Approx. runtime |
|---|---|---|---|
| Seismic relative errors and reconstructions (Figures 1-3), SupPy DROP runtimes on CPU and GPU | `Seismic/seismic_tomography.ipynb` | `data_256_64_128_wave.mat` | ~10 min |
| Seismic data, AIR Tools II reference reconstruction and runtime | `Seismic/seismic_data_generation.m` (MATLAB, AIR Tools II) | – | minutes |
| Seismic least-squares references (trust-region solver: exact data, and noisy data with Tikhonov regularization, $\lambda = 5$) | `Seismic/seismic_reference_bounded_ls.py` | `data_256_64_128_wave.mat` | ~20 min |
| Seismic scaling study (Table 2, Figure 12) | `Seismic/generate_seismic_sweep.m`, then `Seismic/seismic_timing_study.py --backend gpu` / `--backend cpu`, figure with `plot_runtime_memory.py --case seismic` | generated sweep data | many hours (CPU) |
| CT experiments 1 and 2 (Table 6, Figures 4-7) | `CT/CT_Notebook_preprocessed.ipynb` | `CT.npz` (from `CT/get_impl.py`), `observation_test_000.hdf5`, `ground_truth_test_000.hdf5` | ~3 h (CPU runs; GPU runs a few minutes) |
| CT without preprocessing (Appendix B, Figure 14) | `CT/CT_Notebook.ipynb` | as above | ~3.5 h |
| CT study on 128 slices (Table 7 and numbers in the text) | `CT/ct_slice_study.py`, then `CT/evaluate_all_methods.py` | as above (all slices of the file) | ~45 min + a few minutes |
| Horseshoe phantom (Figure 8, Table 10, runtimes) | `Radiotherapy/Horseshoe/Horseshoe_Run.ipynb` | `TG119_full_beams_2.mat`, `TG119_full_beams_w_init.mat` (matRad, `horseshoe.m`), `TG119_results_infeasible.mat` (IPOPT reference) | ~4 min |
| Head-and-neck patient (Figure 10, Table 11, runtimes) | `Radiotherapy/Head_and_Neck/HN_Run.ipynb` | `data_new.mat` (matRad, `HN.m`), `opti_good.mat` (optimized reference, `HN.m`) | ~3 min |
| Radiotherapy scaling study (Table 5, Figure 13) | `Radiotherapy/Horseshoe_Sweep/setup_dij_resolution_sweep.m`, then `Radiotherapy/Horseshoe_Sweep/dij_sweep_timing_study.py --backend gpu` / `--backend cpu`, figure with `plot_runtime_memory.py --case rt` | generated dose-influence matrices | many hours (CPU) |

## Seismic Tomography

### Seismic analysis
The *seismic_tomography.ipynb* notebook in the seismic tomography folder was used to run the calculation in SupPy.
The data required was generated using the *seismic_data_generation.m* script, which was also used for timing of the DROP method. (Running requires installation/functionality of the [AIR Tools II library](https://github.com/jakobsj/AIRToolsII)). - Was run with Matlab R2026a.


### Seismic sweep
For the full benchmark sweep over the different resolutions
*generate_seismic_sweep.m* was used to set up the problem with different resolutions.
The full evaluation with SupPy then uses *seismic_sweep_runtime_study.py*.
Run with:

    python seismic_timing_study.py --backend gpu
    python seismic_timing_study.py --backend cpu


## CT reconstruction

### Algorithmic and Perturbation Comparisons

*CT_Notebook_preprocessed.ipynb* (results in the main text) and *CT_Notebook.ipynb* (appendix)

*CT_Notebook_preprocessed.ipynb* removes all rows of the system matrix with $\|a_i\| < 10^{-3}$
(empty rows and rays with very short intersection lengths) and runs ART with a relaxation
of `ART_LAMBDA = 0.05`; setting `ART_LAMBDA = 1.0` gives the values for ART with $\lambda = 1$
quoted in the appendix. *CT_Notebook.ipynb* is the original version without this preprocessing
(only empty rows removed, ART with $\lambda = 1$), used for the appendix figure.

The CT slice data was taken from the [LoDoPaB-CT](https://www.nature.com/articles/s41597-021-00893-z) dataset. In particular slice 14 from *observation_test_000.hdf5*.
The reconstruction matrix is not directly available but can be extracted from the astra toolbox.
In this case the *get_impl* file was used which is a condensed version of [this file](https://github.com/jleuschn/lodopab_tech_ref/blob/master/resimulate_observations.py) in the LoDoPaB-CT technical documentation.
For extraction either a small code snippet has to be inserted after line 146 in [this file](https://github.com/odlgroup/odl/blob/release-candidate/0.8.3/odl/tomo/backends/astra_cpu.py) of the odl library (v0.8.3), or a breakpoint can used.


Code snippet to insert:

    matrix_id = astra.projector.matrix(proj_id)
    S = astra.matrix.get(matrix_id)
    import scipy
    scipy.sparse.save_npz('CT',S)


### Sweep of 128 slices

For the full sweep of the 128 slices, the entire *observation_test_000.hdf5* file was used.
*ct_slice_study.py* was used to run the feasibility-seeking and Superiorization setups.
Afterwards *evaluate_all_methods.py* was run for the FBP comparison and calculation of the relevant metrics.

## Radiotherapy treatment planning

### Individual plan calculations
The calculation of geometry and dose-influence matrix requires the [matRad](https://github.com/e0404/matRad) treatment planning system. For TG119 and the head-and-neck patient the *horseshoe.m* and *HN.m* scripts can be used, respectively. The optimization reference shown for the head-and-neck patient can also be calculated by commenting out the appropriate section.

### Horseshoe-sweep

Setup of the dose-influence matrices used for the RT sweep was performed with the *setup_dij_resolution_sweep.m* script.
Afterwards the sweep on the radiotherapy example can be run with the following two commands:

    python dij_sweep_timing_study.py --backend gpu
    python dij_sweep_timing_study.py --backend cpu
