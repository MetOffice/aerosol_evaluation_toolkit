## Function to create a dictionary that specifies path features for 1) model output, 2) data processing source, 3) observation directory, etc.
## NOTE: all namelist options should be lists, even for single model processing where list length is 1

def run_namelist():
    namelist_outputs = dict() #Blank dictionary
    # Example of creating a list of entries for multiple models. 
    namelist_outputs['model_paths'] = []; namelist_outputs['suite_ids'] = [] # Create empty lists within the dictionary
    namelist_outputs['model_paths'].append('/data/users/leighton.regayre/aerosol_evaluation/model_output/u-co779/'); namelist_outputs['suite_ids'].append('u-co779') ## Updated version first for contrast with earlier versions
    namelist_outputs['model_paths'].append('/data/users/leighton.regayre/aerosol_evaluation/model_output/u-di139/'); namelist_outputs['suite_ids'].append('u-di139')
    namelist_outputs['github_root_path']=['/data/users/leighton.regayre/aerosol_evaluation/']  ## github repository download loctaiton
    namelist_outputs['root_plot_path']=['/data/users/leighton.regayre/aerosol_evaluation/'] ## where plots will be generated - sub-directories will be created here. May be same as above or differ.
    namelist_outputs['pre_check_path']=['/data/users/leighton.regayre/aerosol_evaluation/pre_check/'] ## where pre-check can produce files - summarising stash available/missing, prior to running toolkit
    namelist_outputs['merged_figure_filename']=['merged.pdf'] ## all figures will be merged into this file within $root_plot_path/$suite_id(s combined)/ !! must be pdf
    namelist_outputs['model_version']=['GC5','CCN_diags'] ## model version text included in filenames and figure titles
    namelist_outputs['model_years']= [['2008'],['1989']] ## model years for each model in model_paths
    namelist_outputs['observation_years']=['2004','2005','2006','2008','2009','2010','2011'] ## applies to observations only - will apply to all models, regardless of model years!
    namelist_outputs['comparison_type']=['model_obs'] # Indicator of which type (of 3 cases) of comparison to make ['model_obs','model_model','model_model_obs']
    namelist_outputs['free_or_nudged']= ['free','free']# Recommendation for model-obs is nudged, but options built in for multi-year monthly mean calculations for free-running simulations
    namelist_outputs['l_average_obs_years']= [False,True] ## False/True for each model-obs comparison, overwritten as necessary
    namelist_outputs['l_average_model_years']= [False,False] ##  may be a list with distinct values for each model. If true, model_years should be consecutive
    namelist_outputs['i_mode_setup']=['2','2'] ## list of mode setups - for number concentrations and size distributions - options: 2==i_sussbcoc_5mode, 8==i_sussbcocdu_7mode, 10==ukca_mode_sussbcocntnh_5mode_7cpt, 11==i_solinsol_6mode, 12==ukca_mode_sussbcocduntnh_8mode_8cpt
    namelist_outputs['seasonal_only'] = ['T'] ## If T, will omit individual monthly mean figures for species concentrations (size distribution figures remain monthly)
    namelist_outputs['l_N50_augment']=['T'] ## broader use of N50 data, augmenting GASSP w/ N50 data processed from number size distribution data, see metadata for publication records
    return (namelist_outputs)


