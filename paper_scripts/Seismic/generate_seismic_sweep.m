%% generate_seismic_sweep.m
% This script was setup with the help of Claude Code
% Generate seismicwavetomo test problems for a sweep over N, s and p.

clear, clc

%% ------------------------- Configuration -------------------------------

base  = struct('N',128,'s',64,'p',128);   % reference configuration (OAT)

Nlist = [32 64 128 256 512];   % image is N-by-N
slist = [16 32 64 128 256];    % number of sources
plist = [32 64 128 256 512];   % number of receivers

addNoise   = true;   % also store a noisy right-hand side
noiseLevel = 0.05;   % relative noise level

rng("default");                          % reproducible random numbers

outDir = fullfile(pwd,'seismic_data');   % output folder
rng(0);                                  % reproducible noise

%% ------------------------- Build config list ---------------------------
[NN,SS,PP] = ndgrid(Nlist,slist,plist);
cfg = [NN(:) SS(:) PP(:)];

nCfg = size(cfg,1);

if ~exist(outDir,'dir')
     mkdir(outDir);
 end
fprintf('%d configurations, saving to %s\n\n',nCfg,outDir);

%% ------------------------- Preallocate summary -------------------------
[Nreq,sreq,preq,sAct,pAct,m,n,nnzA,memMB,tGen,tSave] = deal(nan(nCfg,1));
status = strings(nCfg,1);
file   = strings(nCfg,1);

%% ------------------------- Sweep over configurations ----------------------------------
for i = 1:nCfg
    Nreq(i) = cfg(i,1);  sreq(i) = cfg(i,2);  preq(i) = cfg(i,3);
    fprintf('[%2d/%2d] N=%4d  s=%4d  p=%4d ... ',i,nCfg,Nreq(i),sreq(i),preq(i));

    try
        % --- Problem generation
        tg = tic;
        [A,b,x,sA,pA] = seismicwavetomo(Nreq(i),sreq(i),preq(i));
        tGen(i) = toc(tg);

        sAct(i) = sA;  pAct(i) = pA;          % function may adjust s,p
        [m(i),n(i)] = size(A);
        nnzA(i)     = nnz(A);
        w           = whos('A');
        memMB(i)    = w.bytes/2^20;

        % --- Noisy right-hand side
        b_noise = b + noiseLevel .* abs(b) .* randn(size(b));

        % --- Save data
        N = Nreq(i);  s = sA;  p = pA;
        file(i) = fullfile(outDir,sprintf('seismic_N%d_s%d_p%d.mat',N,s,p));
        ts = tic;
        save(file(i),'A','b','x','b_noise','N','s','p','noiseLevel','-v7.3');
        tSave(i) = toc(ts);

        status(i) = "ok";
        fprintf('gen %7.2fs | %d x %d | nnz %.2e | %.1f MB\n', ...
                tGen(i),m(i),n(i),nnzA(i),memMB(i));

    catch ME
        status(i) = string(ME.identifier);
        if status(i) == "", status(i) = "error"; end
        fprintf('FAILED: %s\n',ME.message);
    end

    clear A b x b_noise
end

%% ------------------------- Summary table -------------------------------
density = nnzA ./ (m .* n);
T = table(Nreq,sreq,preq,sAct,pAct,m,n,nnzA,density,memMB,tGen,tSave,status,file);
disp(T(:,1:end-1))

save(fullfile(outDir,'summary.mat'),'T','cfg','sweepMode','base','noiseLevel');
writetable(T,fullfile(outDir,'summary.csv'));

fprintf('\nDone. Summary written to %s\n',fullfile(outDir,'summary.csv'));
