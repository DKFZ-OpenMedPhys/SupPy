%% Script to set up the Head and neck patient data for Superiorrization
load('HEAD_AND_NECK.mat');
%%
%% Infeasible constraints

cst{15,6}{1} = DoseConstraints.matRad_MinMaxDose(61,65);


cst{16,6}{1} = DoseConstraints.matRad_MinMaxDose(68,72);
%cst{16,6}{3} = DoseConstraints.matRad_MinMaxDVH(67.5,95,100);

cst{19,6}{1} = DoseConstraints.matRad_MinMaxDose(0,40);
cst{19,6}{2} = DoseConstraints.matRad_MinMaxDVH(10,0,5);

cst{13,6}{1} = DoseConstraints.matRad_MinMaxDose(0,40);
cst{13,6}{2} = DoseConstraints.matRad_MinMaxDVH(10,0,5);

cst{14,6}{1} = DoseConstraints.matRad_MinMaxDose(0,40);
cst{14,6}{2} = DoseConstraints.matRad_MinMaxDVH(10,0,5);

cst{7,6}{1} = DoseConstraints.matRad_MinMaxDose(0,40);
cst{7,6}{2} = DoseConstraints.matRad_MinMaxDVH(10,0,5);


cst{2,6}{1} = DoseConstraints.matRad_MinMaxDose(0,30);
cst{2,6}{2} = DoseConstraints.matRad_MinMaxDVH(10,0,5);


cst{17,6}{1} = DoseConstraints.matRad_MinMaxDose(0,65);
cst{17,6}{2} = DoseObjectives.matRad_MeanDose(100,0);

%% Optimization reference - Comment out to calculate (but turn above into comment)
% % use standard plan and add some objectives
%
% %Brain Stem
% cst{2,6}{1} = DoseObjectives.matRad_MaxDVH(100,10,5);
% cst{2,6}{2} = DoseObjectives.matRad_SquaredOverdosing(100,40);
%
% %Larynx
% cst{7,6}{1} = DoseObjectives.matRad_MaxDVH(100,10,5);
% cst{7,6}{2} = DoseObjectives.matRad_SquaredOverdosing(100,40);
%
% %Parotids
% cst{13,6}{1} = DoseObjectives.matRad_MaxDVH(100,10,5);
% cst{13,6}{2} = DoseObjectives.matRad_SquaredOverdosing(100,40);
% cst{14,6}{1} = DoseObjectives.matRad_MaxDVH(100,10,5);
% cst{14,6}{2} = DoseObjectives.matRad_SquaredOverdosing(100,40);
%
%
% %PTV stays
%
% %Skin
% %cst{17,6}{1} = DoseObjectives.matRad_SquaredOverdosing(100,
% %cst{17,6}{1} = DoseConstraints.matRad_MinMaxDose(0,70);
% %cst{17,6}{2} = DoseObjectives.matRad_MeanDose(100);
% cst{17,6} = [];
%
% %Spinal Cord
% cst{19,6}{1} = DoseObjectives.matRad_MaxDVH(100,10,5);
% cst{19,6}{2} = DoseObjectives.matRad_SquaredOverdosing(100,40);
%
% % cst{2,6}{1} = DoseObjectives.matRad_SquaredOverdosing(100,15);
%
% %cst{19,6}{1} = DoseObjectives.matRad_SquaredOverdosing(100,15);
%
% %cst{7,6}{1} = DoseObjectives.matRad_SquaredOverdosing(100,15);


%% Defin modality
pln.radiationMode   = 'photons';
pln.machine         = 'Generic';
pln.numOfFractions  = 30;
pln.bioModel = 'none';
pln.multScen = 'nomScen';

%% Set up beams
pln.propStf.gantryAngles   = [0:40:359];
pln.propStf.couchAngles    = zeros(1,numel(pln.propStf.gantryAngles));
pln.propStf.bixelWidth     = 5;
pln.propStf.numOfBeams      = numel(pln.propStf.gantryAngles);
pln.propStf.isoCenter       = matRad_getIsoCenter(cst,ct,0);

% dose calculation settings
pln.propDoseCalc.doseGrid.resolution.x = 3; % [mm]
pln.propDoseCalc.doseGrid.resolution.y = 3; % [mm]
pln.propDoseCalc.doseGrid.resolution.z = 5; % [mm]

% Optimization settings
pln.propSeq.runSequencing = 1;
pln.propOpt.runDAO        = 0;

%% Generate stf

stf = matRad_generateStf(ct,cst,pln);
%% Generate dose influence matrix

dij = matRad_calcDoseInfluence(ct,cst,stf,pln);
%% Calculate overlap priorities and resize constraints to dose grid

cst_overlap = matRad_setOverlapPriorities(cst);

cst_resized = matRad_resizeCstToGrid(cst_overlap,dij.ctGrid.x,  dij.ctGrid.y,  dij.ctGrid.z,...
    dij.doseGrid.x,dij.doseGrid.y,dij.doseGrid.z);


%% Optimization with reference plan
wInit = ones(9669,1);
tic;
resultGUI = matRad_fluenceOptimization(dij,cst,pln,wInit);
toc
