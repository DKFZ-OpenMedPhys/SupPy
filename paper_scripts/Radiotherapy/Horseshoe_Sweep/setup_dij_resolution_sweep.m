%% TG119 dose-influence matrix sweep for the SupPy scaling benchmark
%
% Generates a family of dose-influence matrices from the TG119 phantom at
% varying dose-grid resolutions (varies m, the number of voxels/rows) and
% varying bixel widths (varies n, the number of beamlets/columns), and saves
% each one together with the metadata needed for the scaling analysis
% (dimensions, nnz, sparsity, memory footprint, dose calculation time).
%
% Each configuration is saved as a separate .mat file so that individual
% cases can be loaded without holding the whole sweep in memory. A summary
% CSV is written at the end for direct use in the benchmark figure.
%
% Files are written with -v7.3 (HDF5), so they can be read from Python with
% h5py / scipy if you want to drive the sweep from SupPy directly.

clear; close all; clc;

%% matRad runtime configuration
matRad_rc;  % run from the matRad parent directory if this errors

matRad_cfg = MatRad_Config.instance();
matRad_cfg.logLevel = 2;  % quieter console output during the sweep

%% Output location
outDir = fullfile(pwd, 'dij_sweep');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

%% Sweep configuration
% doseGridRes : isotropic dose grid resolution in mm. Coarse -> fine.
%               Drives m (rows of A). The TG119 CT grid is 3 x 3 x 2.5 mm,
%               so going below that interpolates rather than adding real
%               information -- included only to extend the size axis.
% bixelWidths : beamlet width in mm. Drives n (columns of A). Small widths
%               give many more beamlets.
%
% Set sweepMode to 'resolution', 'bixel' or 'grid':
%   'resolution' - vary dose grid only, bixel fixed at bixelRef
%   'bixel'      - vary bixel width only, dose grid fixed at doseGridRef
%   'grid'       - full cross product (expensive; check disk space first)

sweepMode    = 'grid';
skipExisting = true;   % skip configurations whose .mat is already on disk

doseGridRes = [8 6 5 4 3 2.5 2];   % mm
bixelWidths = [10 7 5 4 3];        % mm

doseGridRef = 3;   % mm, used when sweeping bixel width only
bixelRef    = 5;   % mm, used when sweeping dose grid only

switch sweepMode
    case 'resolution'
        [resList, bixList] = deal(doseGridRes, bixelRef * ones(size(doseGridRes)));
    case 'bixel'
        [resList, bixList] = deal(doseGridRef * ones(size(bixelWidths)), bixelWidths);
    case 'grid'
        [R, B]  = meshgrid(doseGridRes, bixelWidths);
        resList = R(:)';
        bixList = B(:)';
    otherwise
        error('Unknown sweepMode: %s', sweepMode);
end

nConfigs = numel(resList);

%% Patient data
load('TG119.mat');   % provides ct, cst

%% Constraints and objectives
% Same setup as the single-resolution script. Kept here so that every saved
% dij ships with the cst it was generated against.
%
% cst row 1: Core (OAR), row 2: OuterTarget, row 3: Body

cst{1,6}    = {};
cst{1,6}{1} = DoseConstraints.matRad_MinMaxDVH(10, 0, 5);

cst{2,6}    = {};
cst{2,6}{1} = DoseConstraints.matRad_MinMaxDose(58, 68);
cst{2,6}{2} = DoseConstraints.matRad_MinMaxDVH(60, 95, 100);
cst{2,6}{3} = DoseConstraints.matRad_MinMaxDVH(65, 0, 5);

cst{3,6}    = {};
cst{3,6}{1} = DoseObjectives.matRad_MeanDose(100, 0);

%% Plan settings shared across all configurations
plnBase.radiationMode = 'photons';
plnBase.machine       = 'Generic';
plnBase.numOfFractions = 30;
plnBase.bioModel      = 'none';
plnBase.multScen      = 'nomScen';

plnBase.propStf.gantryAngles = 0:40:359;
plnBase.propStf.couchAngles  = zeros(1, numel(plnBase.propStf.gantryAngles));
plnBase.propStf.numOfBeams   = numel(plnBase.propStf.gantryAngles);
plnBase.propStf.isoCenter    = matRad_getIsoCenter(cst, ct, 0);

plnBase.propOpt.runDAO    = 0;
plnBase.propSeq.runSequencing = 1;

%% Sweep
summary = struct('config', {}, 'doseGridRes', {}, 'bixelWidth', {}, ...
                 'doseGridDim', {}, 'numVoxels', {}, 'numBixels', {}, ...
                 'm', {}, 'n', {}, 'nnz', {}, 'density', {}, ...
                 'nnzPerRow', {}, 'memGB', {}, 'calcTime', {}, 'file', {});

for iCfg = 1:nConfigs

    res = resList(iCfg);
    bix = bixList(iCfg);

    tag = sprintf('TG119_res%s_bix%s', ...
                  strrep(num2str(res), '.', 'p'), ...
                  strrep(num2str(bix), '.', 'p'));
    outFile = fullfile(outDir, [tag '.mat']);

    fprintf('\n=== [%d/%d] %s ===\n', iCfg, nConfigs, tag);
    fprintf('    dose grid %.4g mm | bixel width %.4g mm\n', res, bix);

    % Resume support: a long sweep is likely to be interrupted, and
    % recomputing a finished configuration wastes far more time than the
    % check costs. Set skipExisting = false to force recomputation.
    if skipExisting && exist(outFile, 'file')
        fprintf('    already on disk, skipping\n');
        try
            S = load(outFile, 'meta');
            summary(end+1) = struct( ...
                'config', tag, 'doseGridRes', S.meta.doseGridRes, ...
                'bixelWidth', S.meta.bixelWidth, ...
                'doseGridDim', mat2str(S.meta.doseGridDim), ...
                'numVoxels', prod(S.meta.doseGridDim), ...
                'numBixels', S.meta.n, ...
                'm', S.meta.m, 'n', S.meta.n, 'nnz', S.meta.nnz, ...
                'density', S.meta.density, 'nnzPerRow', S.meta.nnzPerRow, ...
                'memGB', S.meta.memGB, 'calcTime', S.meta.calcTime, ...
                'file', outFile);  %#ok<SAGROW>
        catch
            warning('matRad:metaLoad', ...
                    'Could not read metadata from %s; omitted from summary.', ...
                    outFile);
        end
        continue;
    end

    pln = plnBase;
    pln.propStf.bixelWidth = bix;
    pln.propDoseCalc.doseGrid.resolution.x = res;
    pln.propDoseCalc.doseGrid.resolution.y = res;
    pln.propDoseCalc.doseGrid.resolution.z = res;

    try
        stf = matRad_generateStf(ct, cst, pln);

        tCalc = tic;
        dij   = matRad_calcDoseInfluence(ct, cst, stf, pln);
        calcTime = toc(tCalc);

        % --- matrix metadata -------------------------------------------
        % Everything needed for the summary is copied into locals here so
        % that dij can be released from memory immediately after saving.
        A = dij.physicalDose{1};
        [m, n]    = size(A);
        nnzA      = nnz(A);
        density   = nnzA / (m * n);
        nnzPerRow = nnzA / m;

        doseGridDim = dij.doseGrid.dimensions;
        ctGridDim   = dij.ctGrid.dimensions;
        numBixels   = dij.totalNumOfBixels;
        clear A;

        % MATLAB sparse double: 8 B value + 8 B row index per nonzero,
        % plus 8 B per column pointer.
        memGB = (16 * nnzA + 8 * (n + 1)) / 2^30;

        fprintf('    A: %d x %d | nnz %d | density %.3g | nnz/row %.1f\n', ...
                m, n, nnzA, density, nnzPerRow);
        fprintf('    sparse memory %.2f GB | dose calc %.1f s\n', memGB, calcTime);

        % --- map cst onto the dose grid --------------------------------
        % Two steps, in this order:
        %
        % (1) Overlap priorities. TG119's Body VOI overlaps both the target
        %     and the core, so without this the Body mean-dose objective
        %     would include target voxels. matRad applies this internally
        %     during its own optimization, so skipping it here would mean
        %     SupPy solves a different problem than the matRad reference.
        %
        % (2) Grid resize. Voxel indices in cst refer to the CT grid, but
        %     the rows of A live on the dose grid. At the native 3 mm
        %     resolution these coincide and the omission is invisible; at
        %     other resolutions the indices address the wrong voxels.
        cstOnDoseGrid = cst;
        try
            cstOverlap    = matRad_setOverlapPriorities(cst);
            cstOnDoseGrid = matRad_resizeCstToGrid(cstOverlap, ...
                dij.ctGrid.x,   dij.ctGrid.y,   dij.ctGrid.z, ...
                dij.doseGrid.x, dij.doseGrid.y, dij.doseGrid.z);
        catch ME
            warning('matRad:cstMapping', ...
                ['Could not apply overlap priorities and/or resize cst to ' ...
                 'the dose grid (%s). Saving the raw CT-grid cst instead -- ' ...
                 'do NOT build constraints from it without mapping the VOI ' ...
                 'indices yourself.'], ME.message);
        end

        % --- save -------------------------------------------------------
        meta = struct('doseGridRes', res, 'bixelWidth', bix, ...
                      'doseGridDim', doseGridDim, 'ctGridDim', ctGridDim, ...
                      'm', m, 'n', n, 'nnz', nnzA, 'density', density, ...
                      'nnzPerRow', nnzPerRow, 'memGB', memGB, ...
                      'calcTime', calcTime, ...
                      'gantryAngles', pln.propStf.gantryAngles, ...
                      'matRadVersion', matRad_version());

        save(outFile, 'dij', 'cst', 'cstOnDoseGrid', 'pln', 'stf', 'ct', ...
             'meta', '-v7.3');

        % Release the matrix as soon as it is on disk. The finest
        % configurations are large enough that holding one while the next
        % dose calculation allocates its own would run the machine out of
        % RAM.
        clear dij cstOnDoseGrid cstOverlap stf;

        d = dir(outFile);
        fprintf('    saved %s (%.2f GB on disk)\n', outFile, d.bytes / 2^30);

        % --- summary row -----------------------------------------------
        summary(end+1) = struct( ...
            'config', tag, 'doseGridRes', res, 'bixelWidth', bix, ...
            'doseGridDim', mat2str(doseGridDim), ...
            'numVoxels', prod(doseGridDim), ...
            'numBixels', numBixels, ...
            'm', m, 'n', n, 'nnz', nnzA, 'density', density, ...
            'nnzPerRow', nnzPerRow, 'memGB', memGB, ...
            'calcTime', calcTime, 'file', outFile);  %#ok<SAGROW>

    catch ME
        warning('matRad:sweepConfig', ...
                'Configuration %s failed: %s', tag, ME.message);
    end

    clear dij A stf cstOnDoseGrid cstOverlap;
end

%% Summary tablea
