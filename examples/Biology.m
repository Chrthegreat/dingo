modelDir = '/home/chrthegreat/coding/PolytopeSamplerMatlab/models_biology';
cd('/home/chrthegreat/coding/PolytopeSamplerMatlab'); 
initSampler

%names = ["GCA_005014075_1","GCA_008065455_1","GCA_008642415_1","GCA_008824125_1", ...
%    "GCA_016904695_1","GCA_018884305_1","GCA_018884365_1","GCA_019720795_1", ...
%    "iEcHS_1320","iECO103_1326","iECSE_1348","iEcE24377_1341","iECIAI1_1343", ...
%    "iJN1463","iEC55989_1330","iY75_1357","iEC1372_W3110","iEcDH1_1363", ...
%    "iEcolC_1368","iWFL_1372","iECDH1ME8569_1439","iECO26_1355","iEC1368_DH5a", ...
%    "iECW_1372","iEC1364_W","iLB1027_lipid","iETEC_1333","iECO111_1330","RECON1"];

names = ["iBWG_1329", "e_coli_core", "iML1515", "iSB619", "iEC1344_C", ...
         "iAT_PLT_636", "iYL1228", "iJO1366", ...
         "RECON1", "iJR904", "iJN746", "iAB_RBC_283", "iJN678", ...
         "iNF517", "iSDY_1059", "iAF1260", "iLB1027_lipid"];

for k = 1:numel(names)

    fprintf('\n===== [%d/%d] %s =====\n', k, numel(names), names(k));
    f = dir(fullfile(modelDir, names(k) + ".*"));
    model = readCbModel(fullfile(modelDir, f(1).name));

    P = struct;
    P.Aeq = model.S;
    P.beq = model.b;
    P.lb  = model.lb; 
    P.ub  = model.ub;

    o = sample(P, 1500);
    X = o.samples; rxns = model.rxns;
    save(fullfile(modelDir, names(k) + "_samples.mat"), 'X', 'rxns', '-v7.3');
end