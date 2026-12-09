%% Script to set up the horseshoe plan


% Load Data
load('TG119.mat');


%% Assign Objectives and Constraints
cst{1,6}{1} = DoseConstraints.matRad_MinMaxDVH(10,0,5);
%cst{2,6} = [];
cst{2,6}{1} = DoseConstraints.matRad_MinMaxDose(58,68);
cst{2,6}{2} = DoseConstraints.matRad_MinMaxDVH(60,95,100);
cst{2,6}{3} = DoseConstraints.matRad_MinMaxDVH(65,0,5);

cst{3,6} = {};
cst{3,6}{1} = DoseObjectives.matRad_MeanDose(100,0);

%% Set up plan specifics
pln.radiationMode   = 'photons';
pln.machine         = 'Generic';
pln.numOfFractions  = 30;

pln.bioModel = 'none';
pln.multScen = 'nomScen';


pln.propStf.gantryAngles   = [0:40:359];
pln.propStf.couchAngles    = zeros(1,numel(pln.propStf.gantryAngles));
pln.propStf.bixelWidth     = 5;
pln.propStf.numOfBeams      = numel(pln.propStf.gantryAngles);
pln.propStf.isoCenter       = matRad_getIsoCenter(cst,ct,0);

% dose calculation settings
pln.propDoseCalc.doseGrid.resolution.x = 3; % [mm]
pln.propDoseCalc.doseGrid.resolution.y = 3; % [mm]
pln.propDoseCalc.doseGrid.resolution.z = 2.5; % [mm]

% Optimization settings
pln.propSeq.runSequencing = 1;
pln.propOpt.runDAO        = 0;

%% Generate Beam Geometry STF
stf = matRad_generateStf(ct,cst,pln);
dij = matRad_calcDoseInfluence(ct,cst,stf,pln);

%% Apply overlaps (required for SupPy)
cst_overlap = matRad_setOverlapPriorities(cst);

cst_resized = matRad_resizeCstToGrid(cst_overlap,dij.ctGrid.x,  dij.ctGrid.y,  dij.ctGrid.z,...
    dij.doseGrid.x,dij.doseGrid.y,dij.doseGrid.z);
