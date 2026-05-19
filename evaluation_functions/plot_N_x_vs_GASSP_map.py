#!/use/bin/python

## Creates maps of aerosol number concentrations (N3, N30 and N50) a) GASSP vs model output, and/or b) model vs model
## a) optional averaging of model years and enforced observational mean for observational data when namelist:comparison_type is model_obs
## b) enforced model multi-year average, when namelist:comparison_type is model_model

## Each month plotted b/c ship campaigns need to be picked up and are observation year dependent
## GC5 evaluation highlighted model-obs discrepancies in Jan (N3:UK/US; N30; N50), Feb (N3: UK; N30; N50), Apr (N3: US/EU), Jun (N3: UK/US), Jul (N3: UK/US), 
## Sep (N3: US/China; N50: mixed), Oct (N3: UK/EU; N30: mixed), Nov (N3: UK/US; N30; N50: mixed), Dec (N3: UK; N30 && N50 Arctic low bias, North EU high bias)

## optional N50 augmentation (l_N50_augment) with values derived from number size distribution data (some innacuracies introduced at the benefit of but greater spatial coverage)

################################################################################################################################
## FIGURES
##
## a) Monthly mean figures split over 2* 3x2 panels, then 3x2 maps of seasons and half-years
## 
## b) bias maps (& if nudged or only a few years -> w/ proportion of observation years that overlap model year - marker overlay )
##
## c) If comparison_type is model_model, plot model differences as additional maps in seperate pdf
################################################################################################################################



# ------------------------------------------------------------------------------------------------------------------------------------------------------------------
#  one of the key scripts that can be run from the command line or slurm batch script, via the DRIVER script (github_root_dir/DRIVER_aerosol_evaluation_toolkit_XXX.sh)
# ------------------------------------------------------------------------------------------------------------------------------------------------------------------


import numpy as np
import iris
from iris.cube import CubeList
import matplotlib.pyplot as plt
import matplotlib as mp
import os  ## directory structures / locate and read files
from netCDF4 import Dataset as nd
import importlib ## for reading namelist dictionary
import pandas as pd
import sys 
from pathlib import Path
import matplotlib.backends.backend_pdf ## for saving all figures into single pdf
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract ## most not used
from matplotlib.colors import BoundaryNorm ## not currently used
import matplotlib.lines as mlines ## for adding bespoke markers to legends
from scipy.stats import pearsonr
from scipy import stats
from sklearn.metrics import r2_score
import itertools  ## to efficiently handle model suite-id pairs
import warnings ## to suppress specific, excessive runtime warnings
from iris.warnings import IrisUserWarning
from iris.warnings import IrisVagueMetadataWarning
import cf_units ## standardizing units


warnings.filterwarnings("ignore",message=".*'partition' will ignore the 'mask' of the MaskedArray.*",category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)



## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))


## TEMPORARY FOR TESTING CODE
#sys.path.append('/gws/nopw/j04/acure/lregayre/')
# to use above, need to change 'from ..aerosol_evaluation_toolkit.' to 'from aerosol_evaluation_toolkit.'
## END TEMPORARY

from aerosol_evaluation_toolkit.utilities.read_write_save import make_path
from aerosol_evaluation_toolkit.utilities.get_lat_lon import * ## latitude and longitude indices from actual lat/lon values read from observation files
from aerosol_evaluation_toolkit.plotting_functions.maps import *  ## maps of various configurations, scatterplots, etc.
from aerosol_evaluation_toolkit.utilities.read_namelist_mod import read_namelist ## Read namelist dictionary using path
from aerosol_evaluation_toolkit.utilities.os_functions import search_for_file_with_string ## search directory for filename containing specified string and return True/False
from aerosol_evaluation_toolkit.utilities.calculate_air_density import * # 'calc_air_density_cube', etc. - convert number mixing ratio to number concentration
from aerosol_evaluation_toolkit.utilities.calculate_mode_diameters import * ## species densities, 'calc_diameters_i_mode_setup_X', etc.
from aerosol_evaluation_toolkit.utilities.calculate_mode_number_concentration import * ## 'calc_N_conc_i_mode_setup_X' where X is index; function to calculate number concentrations (cm-3) per mode
from aerosol_evaluation_toolkit.utilities.lognormal_functions import * ## for size distributions and N3, N50, etc.
from aerosol_evaluation_toolkit.utilities.calculate_N_conc_greater_than_X import * ## NSD, N3, N30, N50
from aerosol_evaluation_toolkit.utilities.calculate_dust_6bin_number_concentration import * ## number concentration (cm-3) of dust 
from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA library function to locate filenames with long-version stash identifiers (in soft, symbolic links)
from aerosol_evaluation_toolkit.utilities.process_model_and_obs_data import * ## get_model_year_str, dictionary_initialization, obs_station_subsets, obs_station_data_compilation, average_obs_w_proportion, calculate_model_multiyear_mean, average_model_years, calculate_station_error_metrics_all_models, regrid_cube
from aerosol_evaluation_toolkit.plotting_functions.colorbar_automate import * ## get_cbar_limits, get, power_space, round_for_colorbar_limits, power_trigger functions, assign_power_divergent, assign_power_unidirectional, get_min_max_from_nested_dictionary, get_two_sets_min_mix_from_nested_dictionary, minimum_median_season_month_values_from_nested_dictionary, get_colorbar_ticks_months_only, get_colorbar_ticks (for seasons/months)


def main(): 
    # Read in the namelist dictionary - user based information
    work_dir = 'aerosol_evaluation_toolkit'  ## path relative to github_root_dir
    namelist_prefix_dir = 'namelists'
    namelist_str = 'namelist_aerosol_evaluation_toolkit_symbolic_link' ## the soft, symbolic link - will remain unchanged by the user (.py omitted)
    (namelist_outputs) = read_namelist(work_dir,namelist_prefix_dir,namelist_str) ## Function local to aerosol_evaluation_toolkit, reads user-defined specifications 
    github_root_path = namelist_outputs['github_root_path'][0] ## location of github repository, used as base to locate observational data (from repository)
    model_version = namelist_outputs['model_version']  ## list of free text elements describing suite(s)
    model_paths = namelist_outputs['model_paths'] ## list of paths to model directories where monthly mean data stored (location of soft, symbolic links)
    suite_ids = namelist_outputs['suite_ids'] ## list of model suite-id names
    nmodels = len(model_paths)
    model_years = namelist_outputs['model_years'] ## list of list(s) of model years to be processed for each model
    observation_years = namelist_outputs['observation_years'] ## single list of observation years to be processed
    obs_type = 'station_data' ### hard-coded to remove namelist item
    l_average_model_years = namelist_outputs['l_average_model_years'] ## True/False to indicate if specific model output is preferentially averaged across years prior to plotting 
    comparison_type = namelist_outputs['comparison_type'][0] ## single element read from a list - opions are 'model_obs', 'model_model' or 'model_model_obs' - see header of this file
    free_or_nudged = namelist_outputs['free_or_nudged'] ## list of descriptors for figure legends
    root_plot_path = namelist_outputs['root_plot_path'][0] ## any path user has write access to - where sub-directories will be made and figures stored
    extreme_variable_values_expected = 1 # used to adjust colorbar limits of model with obs overlaid 
    extreme_value_for_diffs = 2 ## 0==normal distribution of model-obs or model-model differences expected. 1==extremes likely, 2==extremes are problematic - Used to set colorbar limits
    seasonal_only = namelist_outputs['seasonal_only'][0] ## T/True/TRUE of other
    l_N50_augment = namelist_outputs['l_N50_augment'][0] ## T/True/TRUE of other
    mode_setups = namelist_outputs['i_mode_setup'] ## list of i_mode_setup indices
    dust_treatment_dictionary = dict(zip(['2','8','10','11','12'],['classic','mode','classic','solinsol','mode'])) ## for filename only
    print('\n Currently running plot_N_x_vs_GASSP_map.py \n')
    ## Target cube is passed into function to collate model data, so is read here even though may not be used
    ## Other cubes available, but probably not needed - remove before publication if same structure since units and other metadata ignored.
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=UserWarning, message="Unable to create instance of HybridHeightFactory. The source data contains no field(s) for 'orography'.")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    separator = '.'  # Custom separator for relative location identification (github requirement)
    target_path = os.path.join(work_dir, "target_cubes").replace(separator, '/') ## need '.' between folders to access relative to github_root_path
    target_cube=iris.load(ukl.Obtain_name(target_path,'nuc_sol'))
    if isinstance(target_cube, iris.cube.CubeList): ## just want the target cube
        target_cube = target_cube[0]
    ## years associated with a) model output and b) observational data, and user-defined free-text, used to define directory and pdf file names
    for model_name_local,model_version_local in zip(suite_ids,model_version):
        try:
            model_file_names_combined
        except:
            model_file_names_combined=model_name_local+'_'+model_version_local
        else:
            model_file_names_combined+='_AND_'+model_name_local+'_'+model_version_local
    nobs_years= len(observation_years) ## may be ignored depending on comparison_type
    if nobs_years > 1:
        obs_file_str=observation_years[0]+'_'+observation_years[-1] ## Text spans the year range - all files in same folder created using obs_year_str
    else:
        obs_file_str=observation_years[0]
    model_file_str= get_model_year_str(model_years,nmodels)
    ## var_cube_names have to be exact -- will only apply if matches the diagnostic calculated in stash
    var_cube_names=['number_concentration_of_particles_larger_than_diameter_3_nm','number_concentration_of_particles_larger_than_diameter_30_nm','number_concentration_of_particles_larger_than_diameter_50_nm']
    var_units='cm-3'
    var_units_text="$(cm^{-3})$"
    var_units_text_no_brackets = "$cm^{-3}$"
    month_list=['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'] ## LR - currently all months for all years (if multiple, or averaged) but may be distilled
    month_list_titles=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    month_indices=range(0,11)
    season_list= ['Dec-Feb','Mar-May','Jun-Aug','Sep-Nov','Oct-Mar','Apr-Sep'] ## seasons and half-year averages
    month_season_mapping={'DJF': season_list[0],'MAM':season_list[1],'JJA':season_list[2],'SON':season_list[3],'ONDJFM':season_list[4],'AMJJAS':season_list[5]} ## seasons and half-year values
    nseasons=len(season_list)
    nmonths = len(month_list)
    month_name_mapping={month_list_titles[0]: month_list[0], month_list_titles[1]: month_list[1], month_list_titles[2]: month_list[2], month_list_titles[3]: month_list[3], month_list_titles[4]: month_list[4], month_list_titles[5]: month_list[5], month_list_titles[6]: month_list[6], month_list_titles[7]: month_list[7], month_list_titles[8]: month_list[8], month_list_titles[9]: month_list[9], month_list_titles[10]: month_list[10], month_list_titles[11]: month_list[11]}
    #################
    ## Plot features
    #################
    l_reverse_lat_lon_shift=True
    l_sci_format_season=False  ## numeric type for colorbar xticks of seasons / half-years plots
    l_sci_format_month=False  ## for months plots
    suggested_var_dp=1 ## starting point for automation of colorbar labels - further refinement of xtixks follows
    # specific settings for legend where proprtions of observation years overlaid as marker
    legend_text_list=['All years','80% years','60% years','40% years','20% years']
    legend_marker_list=['o','_','|','+','x']
    value_to_marker_mapping = {100: 'o', 80: '_', 60: '|', 40: '+', 20: 'x'}
    ## colormaps for model-obs figures
    cmap_var= plt.get_cmap('viridis')
    cmap_diff= plt.get_cmap('PRGn_r') # The viridis colormap is recommended as being colorblind friendly, but for differences, need a divergent map
    ## Get standard N96 lat/lon from example file - for reading obs data
    N96_file= github_root_path+'/aerosol_evaluation_toolkit/utilities/N96_orography.nc'
    lat_list,lon_list=example_N96_lat_lon(N96_file)
    nlat=len(lat_list)
    nlon=len(lon_list)
    ###############################################################################################################################################################################
    ## Initialize nested dictionaries with the desired structure to accomodate all model output across all years and seasons, 
    ## then read all data and calculate multi-year averages as needed (default is to return original cubes)
    ###############################################################################################################################################################################
    CCN_3_all_models_months, CCN_30_all_models_months, CCN_50_all_models_months, CCN_3_all_models_seasons, CCN_30_all_models_seasons, CCN_50_all_models_seasons = get_all_aerosol_concentration_model_data(model_paths,month_list,season_list,model_years,suite_ids,target_cube,dust_treatment_dictionary,var_cube_names,var_units, mode_setups)
    ## Replace any nan values w/ zero
    for isuite,suite_id in enumerate(suite_ids):
        model_years_local= model_years[isuite]
        for imodel_year, model_year in enumerate(model_years_local):  ## Read model data for EACH YEAR (or single year) for EACH MODEL
            for imonth,month in enumerate(month_list):
                CCN_3_all_models_months[suite_id][model_year][month].data = np.nan_to_num(CCN_3_all_models_months[suite_id][model_year][month].data, nan=0.0)
                CCN_30_all_models_months[suite_id][model_year][month].data = np.nan_to_num(CCN_30_all_models_months[suite_id][model_year][month].data, nan=0.0)
                CCN_50_all_models_months[suite_id][model_year][month].data = np.nan_to_num(CCN_50_all_models_months[suite_id][model_year][month].data, nan=0.0)
            for iseason,season in enumerate(season_list):
                CCN_3_all_models_seasons[suite_id][model_year][season].data = np.nan_to_num(CCN_3_all_models_seasons[suite_id][model_year][season].data, nan=0.0)
                CCN_30_all_models_seasons[suite_id][model_year][season].data = np.nan_to_num(CCN_30_all_models_seasons[suite_id][model_year][season].data, nan=0.0)
                CCN_50_all_models_seasons[suite_id][model_year][season].data = np.nan_to_num(CCN_50_all_models_seasons[suite_id][model_year][season].data, nan=0.0)
    ## average across model years (if more than 1) - where l_average_model_years==True, else return unchanged - very quick (allows for consistent use of 'averaged_years' dictionaries hence)
    CCN_3_all_models_months_averaged_years= average_model_years(suite_ids,l_average_model_years, model_years, month_list, CCN_3_all_models_months, var_cube_names[0])
    CCN_30_all_models_months_averaged_years= average_model_years(suite_ids,l_average_model_years, model_years, month_list, CCN_30_all_models_months, var_cube_names[1])
    CCN_50_all_models_months_averaged_years= average_model_years(suite_ids,l_average_model_years, model_years, month_list, CCN_50_all_models_months, var_cube_names[2])
    CCN_3_all_models_seasons_averaged_years= average_model_years(suite_ids,l_average_model_years, model_years, season_list, CCN_3_all_models_seasons, var_cube_names[0])
    CCN_30_all_models_seasons_averaged_years= average_model_years(suite_ids,l_average_model_years, model_years, season_list, CCN_30_all_models_seasons, var_cube_names[1])
    CCN_50_all_models_seasons_averaged_years= average_model_years(suite_ids,l_average_model_years, model_years, season_list, CCN_50_all_models_seasons, var_cube_names[2])
    # Calculate metrics used for calculation colorbar limits - dictionary structure will be consistent across set of figures (models, years, seasons)
    # distinct metrics for seasons and months for each diameter
    minimum_median_month_CCN_3 = minimum_median_month_values_from_nested_dictionary(CCN_3_all_models_months_averaged_years, month_list)
    minimum_median_month_CCN_30 = minimum_median_month_values_from_nested_dictionary(CCN_30_all_models_months_averaged_years, month_list)
    minimum_median_month_CCN_50 = minimum_median_month_values_from_nested_dictionary(CCN_50_all_models_months_averaged_years, month_list)
    minimum_median_season_CCN_3,month6_3 = minimum_median_season_month_values_from_nested_dictionary(CCN_3_all_models_seasons_averaged_years, season_list)
    minimum_median_season_CCN_30,month6_30 = minimum_median_season_month_values_from_nested_dictionary(CCN_30_all_models_seasons_averaged_years, season_list)
    minimum_median_season_CCN_50,month6_50 = minimum_median_season_month_values_from_nested_dictionary(CCN_50_all_models_seasons_averaged_years, season_list)
    ## Specify unique min/max metrics for seasons and months - uses 99th percentile for variable if extreme_variable_values_expected==1
    colorbar_ticks_month_CCN_3,cmap_month_CCN_3 = get_colorbar_ticks_months_only(CCN_3_all_models_months_averaged_years,minimum_median_month_CCN_3, extreme_variable_values_expected,0) # 0 for alternative map choice
    colorbar_ticks_month_CCN_30,cmap_month_CCN_30 = get_colorbar_ticks_months_only(CCN_30_all_models_months_averaged_years,minimum_median_month_CCN_30, extreme_variable_values_expected,0)
    colorbar_ticks_month_CCN_50,cmap_month_CCN_50 = get_colorbar_ticks_months_only(CCN_50_all_models_months_averaged_years,minimum_median_month_CCN_50, extreme_variable_values_expected,0)
    colorbar_ticks_season_CCN_3,colorbar_ticks_month6_CCN_3,cmap_season_CCN_3,cmap_month6_CCN_3 = get_colorbar_ticks_seasons_months(CCN_3_all_models_seasons_averaged_years,minimum_median_season_CCN_3, minimum_median_month_CCN_3,extreme_variable_values_expected,0) ## 0 for alternative map choice
    colorbar_ticks_season_CCN_30,colorbar_ticks_month6_CCN_30,cmap_season_CCN_30,cmap_month6_CCN_30 = get_colorbar_ticks_seasons_months(CCN_30_all_models_seasons_averaged_years,minimum_median_season_CCN_30, minimum_median_month_CCN_30,extreme_variable_values_expected,0)
    colorbar_ticks_season_CCN_50,colorbar_ticks_month6_CCN_50,cmap_season_CCN_50,cmap_month6_CCN_50 = get_colorbar_ticks_seasons_months(CCN_50_all_models_seasons_averaged_years,minimum_median_season_CCN_50, minimum_median_month_CCN_50,extreme_variable_values_expected,0) ## 0 for alternative map choice
    ## colorbar tick labels have too many digits, so refine
    colorbar_ticks_month_CCN_3= round_to_2_sig_figs(colorbar_ticks_month_CCN_3)
    colorbar_ticks_month_CCN_30= round_to_2_sig_figs(colorbar_ticks_month_CCN_30)
    colorbar_ticks_month_CCN_50= round_to_2_sig_figs(colorbar_ticks_month_CCN_50)
    colorbar_ticks_season_CCN_3= round_to_2_sig_figs(colorbar_ticks_season_CCN_3)
    colorbar_ticks_season_CCN_30= round_to_2_sig_figs(colorbar_ticks_season_CCN_30)
    colorbar_ticks_season_CCN_50= round_to_2_sig_figs(colorbar_ticks_season_CCN_50)
    colorbar_ticks_month6_CCN_3= round_to_2_sig_figs(colorbar_ticks_month6_CCN_3)
    colorbar_ticks_month6_CCN_30= round_to_2_sig_figs(colorbar_ticks_month6_CCN_30)
    colorbar_ticks_month6_CCN_50= round_to_2_sig_figs(colorbar_ticks_month6_CCN_50)
    ## make integers
    colorbar_ticks_month_CCN_3 = [round(x) for x in colorbar_ticks_month_CCN_3]
    colorbar_ticks_month_CCN_30 = [round(x) for x in colorbar_ticks_month_CCN_30]
    colorbar_ticks_month_CCN_50 = [round(x) for x in colorbar_ticks_month_CCN_50]
    colorbar_ticks_season_CCN_3 = [round(x) for x in colorbar_ticks_season_CCN_3]
    colorbar_ticks_season_CCN_30 = [round(x) for x in colorbar_ticks_season_CCN_30]
    colorbar_ticks_season_CCN_50 = [round(x) for x in colorbar_ticks_season_CCN_50]
    colorbar_ticks_month6_CCN_3 = [round(x) for x in colorbar_ticks_month6_CCN_3]
    colorbar_ticks_month6_CCN_30 = [round(x) for x in colorbar_ticks_month6_CCN_30]
    colorbar_ticks_month6_CCN_50 = [round(x) for x in colorbar_ticks_month6_CCN_50]
    suite_id_to_free_or_nudged_mapping = dict(zip(suite_ids, free_or_nudged))
    #####################################################################################
    ## Read observation data - only seasons and key months are retained after averaging
    ## -- stored in pandas dataframes
    ####################################################################################
    if comparison_type!='model_model': ## skip if only performing model_to_model comparisons
        plot_dir= root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/' #obs_'+obs_file_str+'_vs_models_'+model_file_str+'/'
        if not os.path.exists(plot_dir):
            make_path(plot_dir) ## only tries to make path  -- passes if exception raised due to prior, otherwise makes as needed
        obs_data_directory = github_root_path+'/aerosol_evaluation_toolkit/observation_data/GASSP_data/N_conc/' 
        #####################################################################################
        ## Compile data into merged lists that align with month or season values
        ## where months are split into 2 sets according to what is planned to be plotted
        ## unique lists for months[0:6], months[6:12] and seasons
        #####################################################################################
        # CCN_3
        obs_month_part1_month_merged_list_CCN_3,obs_month_part1_value_merged_list_CCN_3,obs_month_part1_year_merged_list_CCN_3,obs_month_part1_ilat_merged_list_CCN_3,obs_month_part1_ilon_merged_list_CCN_3,obs_month_part1_ilev_merged_list_CCN_3=obs_array_data_subselection('/N3/N3_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[0:6],lon_list,lat_list,month_season_mapping)
        obs_month_part2_month_merged_list_CCN_3,obs_month_part2_value_merged_list_CCN_3,obs_month_part2_year_merged_list_CCN_3,obs_month_part2_ilat_merged_list_CCN_3,obs_month_part2_ilon_merged_list_CCN_3,obs_month_part2_ilev_merged_list_CCN_3=obs_array_data_subselection('/N3/N3_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[6:12],lon_list,lat_list,month_season_mapping)
        obs_season_month_merged_list_CCN_3,obs_season_value_merged_list_CCN_3,obs_season_year_merged_list_CCN_3,obs_season_ilat_merged_list_CCN_3,obs_season_ilon_merged_list_CCN_3,obs_season_ilev_merged_list_CCN_3=obs_array_data_subselection('/N3/N3_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,season_list,lon_list,lat_list,month_season_mapping)
        # CCN_30
        obs_month_part1_month_merged_list_CCN_30,obs_month_part1_value_merged_list_CCN_30,obs_month_part1_year_merged_list_CCN_30,obs_month_part1_ilat_merged_list_CCN_30,obs_month_part1_ilon_merged_list_CCN_30,obs_month_part1_ilev_merged_list_CCN_30=obs_array_data_subselection('/N30/N30_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[0:6],lon_list,lat_list,month_season_mapping)
        obs_month_part2_month_merged_list_CCN_30,obs_month_part2_value_merged_list_CCN_30,obs_month_part2_year_merged_list_CCN_30,obs_month_part2_ilat_merged_list_CCN_30,obs_month_part2_ilon_merged_list_CCN_30,obs_month_part2_ilev_merged_list_CCN_30=obs_array_data_subselection('/N30/N30_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[6:12],lon_list,lat_list,month_season_mapping)
        obs_season_month_merged_list_CCN_30,obs_season_value_merged_list_CCN_30,obs_season_year_merged_list_CCN_30,obs_season_ilat_merged_list_CCN_30,obs_season_ilon_merged_list_CCN_30,obs_season_ilev_merged_list_CCN_30=obs_array_data_subselection('/N30/N30_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,season_list,lon_list,lat_list,month_season_mapping)
        # CCN_50
        if l_N50_augment=='T':
            obs_month_part1_month_merged_list_CCN_50,obs_month_part1_value_merged_list_CCN_50,obs_month_part1_year_merged_list_CCN_50,obs_month_part1_ilat_merged_list_CCN_50,obs_month_part1_ilon_merged_list_CCN_50,obs_month_part1_ilev_merged_list_CCN_50=obs_array_data_subselection('/N50_augmented/N50_augmented_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[0:6],lon_list,lat_list,month_season_mapping)
            obs_month_part2_month_merged_list_CCN_50,obs_month_part2_value_merged_list_CCN_50,obs_month_part2_year_merged_list_CCN_50,obs_month_part2_ilat_merged_list_CCN_50,obs_month_part2_ilon_merged_list_CCN_50,obs_month_part2_ilev_merged_list_CCN_50=obs_array_data_subselection('/N50_augmented/N50_augmented_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[6:12],lon_list,lat_list,month_season_mapping)
            obs_season_month_merged_list_CCN_50,obs_season_value_merged_list_CCN_50,obs_season_year_merged_list_CCN_50,obs_season_ilat_merged_list_CCN_50,obs_season_ilon_merged_list_CCN_50,obs_season_ilev_merged_list_CCN_50=obs_array_data_subselection('/N50_augmented/N50_augmented_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,season_list,lon_list,lat_list,month_season_mapping)
        else: ## just use GASSP original N50 data (sparse)
            obs_month_part1_month_merged_list_CCN_50,obs_month_part1_value_merged_list_CCN_50,obs_month_part1_year_merged_list_CCN_50,obs_month_part1_ilat_merged_list_CCN_50,obs_month_part1_ilon_merged_list_CCN_50,obs_month_part1_ilev_merged_list_CCN_50=obs_array_data_subselection('/N50/N50_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[0:6],lon_list,lat_list,month_season_mapping)
            obs_month_part2_month_merged_list_CCN_50,obs_month_part2_value_merged_list_CCN_50,obs_month_part2_year_merged_list_CCN_50,obs_month_part2_ilat_merged_list_CCN_50,obs_month_part2_ilon_merged_list_CCN_50,obs_month_part2_ilev_merged_list_CCN_50=obs_array_data_subselection('/N50/N50_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,month_list[6:12],lon_list,lat_list,month_season_mapping)
            obs_season_month_merged_list_CCN_50,obs_season_value_merged_list_CCN_50,obs_season_year_merged_list_CCN_50,obs_season_ilat_merged_list_CCN_50,obs_season_ilon_merged_list_CCN_50,obs_season_ilev_merged_list_CCN_50=obs_array_data_subselection('/N50/N50_','_GASSP.nc',observation_years,obs_data_directory,'num',target_cube,season_list,lon_list,lat_list,month_season_mapping)
        ## convert lists into a pandas dataframe for month_part1 / month_part2 / season for each of CCN_3 / CCN_30 / CCN_50
        ## CCN_3
        observations_all_years_CCN_3_month_part1 = {'year': obs_month_part1_year_merged_list_CCN_3, 'month_season': obs_month_part1_month_merged_list_CCN_3, 'ilat': obs_month_part1_ilat_merged_list_CCN_3, 'ilon': obs_month_part1_ilon_merged_list_CCN_3, 'ilev': obs_month_part1_ilev_merged_list_CCN_3, 'value': obs_month_part1_value_merged_list_CCN_3}
        df_observations_all_years_CCN_3_month_part1= pd.DataFrame(observations_all_years_CCN_3_month_part1)
        df_unique_and_averaged_observations_all_years_CCN_3_month_part1=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_3_month_part1,nobs_years) ## note function differs from AOD which used station names 'name'
        observations_all_years_CCN_3_month_part2 = {'year': obs_month_part2_year_merged_list_CCN_3, 'month_season': obs_month_part2_month_merged_list_CCN_3, 'ilat': obs_month_part2_ilat_merged_list_CCN_3, 'ilon': obs_month_part2_ilon_merged_list_CCN_3, 'ilev': obs_month_part2_ilev_merged_list_CCN_3, 'value': obs_month_part2_value_merged_list_CCN_3}
        df_observations_all_years_CCN_3_month_part2= pd.DataFrame(observations_all_years_CCN_3_month_part2)
        df_unique_and_averaged_observations_all_years_CCN_3_month_part2=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_3_month_part2,nobs_years)
        observations_all_years_CCN_3_season = {'year': obs_season_year_merged_list_CCN_3, 'month_season': obs_season_month_merged_list_CCN_3, 'ilat': obs_season_ilat_merged_list_CCN_3, 'ilon': obs_season_ilon_merged_list_CCN_3, 'ilev': obs_season_ilev_merged_list_CCN_3, 'value': obs_season_value_merged_list_CCN_3}
        df_observations_all_years_CCN_3_season= pd.DataFrame(observations_all_years_CCN_3_season)
        df_unique_and_averaged_observations_all_years_CCN_3_season=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_3_season,nobs_years)
        ## CCN_30
        observations_all_years_CCN_30_month_part1 = {'year': obs_month_part1_year_merged_list_CCN_30, 'month_season': obs_month_part1_month_merged_list_CCN_30, 'ilat': obs_month_part1_ilat_merged_list_CCN_30, 'ilon': obs_month_part1_ilon_merged_list_CCN_30, 'ilev': obs_month_part1_ilev_merged_list_CCN_30, 'value': obs_month_part1_value_merged_list_CCN_30}
        df_observations_all_years_CCN_30_month_part1= pd.DataFrame(observations_all_years_CCN_30_month_part1)
        df_unique_and_averaged_observations_all_years_CCN_30_month_part1=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_30_month_part1,nobs_years)
        observations_all_years_CCN_30_month_part2 = {'year': obs_month_part2_year_merged_list_CCN_30, 'month_season': obs_month_part2_month_merged_list_CCN_30, 'ilat': obs_month_part2_ilat_merged_list_CCN_30, 'ilon': obs_month_part2_ilon_merged_list_CCN_30, 'ilev': obs_month_part2_ilev_merged_list_CCN_30, 'value': obs_month_part2_value_merged_list_CCN_30}
        df_observations_all_years_CCN_30_month_part2= pd.DataFrame(observations_all_years_CCN_30_month_part2)
        df_unique_and_averaged_observations_all_years_CCN_30_month_part2=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_30_month_part2,nobs_years)
        observations_all_years_CCN_30_season = {'year': obs_season_year_merged_list_CCN_30, 'month_season': obs_season_month_merged_list_CCN_30, 'ilat': obs_season_ilat_merged_list_CCN_30, 'ilon': obs_season_ilon_merged_list_CCN_30, 'ilev': obs_season_ilev_merged_list_CCN_30, 'value': obs_season_value_merged_list_CCN_30}
        df_observations_all_years_CCN_30_season= pd.DataFrame(observations_all_years_CCN_30_season)
        df_unique_and_averaged_observations_all_years_CCN_30_season=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_30_season,nobs_years)
        ## CCN_50
        observations_all_years_CCN_50_month_part1 = {'year': obs_month_part1_year_merged_list_CCN_50, 'month_season': obs_month_part1_month_merged_list_CCN_50, 'ilat': obs_month_part1_ilat_merged_list_CCN_50, 'ilon': obs_month_part1_ilon_merged_list_CCN_50, 'ilev': obs_month_part1_ilev_merged_list_CCN_50, 'value': obs_month_part1_value_merged_list_CCN_50}
        df_observations_all_years_CCN_50_month_part1= pd.DataFrame(observations_all_years_CCN_50_month_part1)
        df_unique_and_averaged_observations_all_years_CCN_50_month_part1=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_50_month_part1,nobs_years)
        observations_all_years_CCN_50_month_part2 = {'year': obs_month_part2_year_merged_list_CCN_50, 'month_season': obs_month_part2_month_merged_list_CCN_50, 'ilat': obs_month_part2_ilat_merged_list_CCN_50, 'ilon': obs_month_part2_ilon_merged_list_CCN_50, 'ilev': obs_month_part2_ilev_merged_list_CCN_50, 'value': obs_month_part2_value_merged_list_CCN_50}
        df_observations_all_years_CCN_50_month_part2= pd.DataFrame(observations_all_years_CCN_50_month_part2)
        df_unique_and_averaged_observations_all_years_CCN_50_month_part2=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_50_month_part2,nobs_years)
        observations_all_years_CCN_50_season = {'year': obs_season_year_merged_list_CCN_50, 'month_season': obs_season_month_merged_list_CCN_50, 'ilat': obs_season_ilat_merged_list_CCN_50, 'ilon': obs_season_ilon_merged_list_CCN_50, 'ilev': obs_season_ilev_merged_list_CCN_50, 'value': obs_season_value_merged_list_CCN_50}
        df_observations_all_years_CCN_50_season= pd.DataFrame(observations_all_years_CCN_50_season)
        df_unique_and_averaged_observations_all_years_CCN_50_season=average_obs_by_gridbox_w_proportion(df_observations_all_years_CCN_50_season,nobs_years)
        #####################################################################
        ## Calculate SNMB and other error metrics for model-obs comparison
        ## SNMB - positive implies model overestimates 
        ## symmetric (b/w obs and model to avoid near-zero aplification)
        ## (normalization equalizes differences in low/high obs value comparisons)
        ## RMSE - large error effects amplified by squaring
        ## Pearson correflation coefficient - strength of linear relationship b/w obs and model
        #####################################################################
        ## CCN_3
        SNMB_month_part1_CCN_3,RMSE_month_part1_CCN_3,pearson_month_part1_CCN_3= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_3_month_part1,CCN_3_all_models_months_averaged_years)
        SNMB_month_part2_CCN_3,RMSE_month_part2_CCN_3,pearson_month_part2_CCN_3= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_3_month_part2,CCN_3_all_models_months_averaged_years)
        SNMB_season_CCN_3,RMSE_season_CCN_3,pearson_season_CCN_3= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_3_season,CCN_3_all_models_seasons_averaged_years) ## note model dictionary for seasons (not months) used here
        ## CCN_30
        SNMB_month_part1_CCN_30,RMSE_month_part1_CCN_30,pearson_month_part1_CCN_30= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_30_month_part1,CCN_30_all_models_months_averaged_years)
        SNMB_month_part2_CCN_30,RMSE_month_part2_CCN_30,pearson_month_part2_CCN_30= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_30_month_part2,CCN_30_all_models_months_averaged_years)
        SNMB_season_CCN_30,RMSE_season_CCN_30,pearson_season_CCN_30= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_30_season,CCN_30_all_models_seasons_averaged_years) ## note model dictionary for seasons (not months) used here
        ## CCN_50
        SNMB_month_part1_CCN_50,RMSE_month_part1_CCN_50,pearson_month_part1_CCN_50= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_50_month_part1,CCN_50_all_models_months_averaged_years)
        SNMB_month_part2_CCN_50,RMSE_month_part2_CCN_50,pearson_month_part2_CCN_50= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_50_month_part2,CCN_50_all_models_months_averaged_years)
        SNMB_season_CCN_50,RMSE_season_CCN_50,pearson_season_CCN_50= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_CCN_50_season,CCN_50_all_models_seasons_averaged_years) ## note model dictionary for seasons not months used here
        ## RMSE values long and large, so round
        # month_part1
        for model,year_dictionaries in RMSE_month_part1_CCN_3.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_month_part1_CCN_3[model][year][month_season]!=None:
                        RMSE_month_part1_CCN_3[model][year][month_season] = round_to_2_sig_figs([RMSE_month_part1_CCN_3[model][year][month_season]])[0]
        for model,year_dictionaries in RMSE_month_part1_CCN_30.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_month_part1_CCN_30[model][year][month_season]!=None:
                        RMSE_month_part1_CCN_30[model][year][month_season] = round_to_2_sig_figs([RMSE_month_part1_CCN_30[model][year][month_season]])[0]
        for model,year_dictionaries in RMSE_month_part1_CCN_50.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_month_part1_CCN_50[model][year][month_season]!=None:
                        RMSE_month_part1_CCN_50[model][year][month_season] = round_to_2_sig_figs([RMSE_month_part1_CCN_50[model][year][month_season]])[0]
        # month_part2
        for model,year_dictionaries in RMSE_month_part2_CCN_3.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_month_part2_CCN_3[model][year][month_season]!=None:
                        RMSE_month_part2_CCN_3[model][year][month_season] = round_to_2_sig_figs([RMSE_month_part2_CCN_3[model][year][month_season]])[0]
        for model,year_dictionaries in RMSE_month_part2_CCN_30.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_month_part2_CCN_30[model][year][month_season]!=None:
                        RMSE_month_part2_CCN_30[model][year][month_season] = round_to_2_sig_figs([RMSE_month_part2_CCN_30[model][year][month_season]])[0]
        for model,year_dictionaries in RMSE_month_part2_CCN_50.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_month_part2_CCN_50[model][year][month_season]!=None:
                        RMSE_month_part2_CCN_50[model][year][month_season] = round_to_2_sig_figs([RMSE_month_part2_CCN_50[model][year][month_season]])[0]
        # season
        for model,year_dictionaries in RMSE_season_CCN_3.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_season_CCN_3[model][year][month_season]!=None:
                        RMSE_season_CCN_3[model][year][month_season] = round_to_2_sig_figs([RMSE_season_CCN_3[model][year][month_season]])[0]
        for model,year_dictionaries in RMSE_season_CCN_30.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_season_CCN_30[model][year][month_season]!=None:
                        RMSE_season_CCN_30[model][year][month_season] = round_to_2_sig_figs([RMSE_season_CCN_30[model][year][month_season]])[0]
        for model,year_dictionaries in RMSE_season_CCN_50.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if RMSE_season_CCN_50[model][year][month_season]!=None:
                        RMSE_season_CCN_50[model][year][month_season] = round_to_2_sig_figs([RMSE_season_CCN_50[model][year][month_season]])[0]
        ###################################################################################
        ## For CCN_3, CCN_30, CCN_50,
        ##
        ## Create 3x2 figures for
        ## 1/ months_part1 0-6 (Jan-Jun)
        ## 2/ months_part2 6-12 (Jul-Dec)
        ## 3/ seasons (4 w/ 2 half-years)
        ##
        ## Each figure shows either a) actual values with observations overlaid (for full map)
        ##                                          b) bias with proportion of years used
        ######################################################################################
        ######################################
        ## calculate obs subset for plotting
        ######################################
        ## CCN_3 month_part1
        month_season_list=month_list[0:6]
        obs_subsets_CCN_3_month_part1, obs_ilat_list_CCN_3_month_part1, obs_ilon_list_CCN_3_month_part1 = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_3_month_part1) ## dataframe subset and lists of lists
        ## CCN_3 month_part2
        month_season_list=month_list[6:12]
        obs_subsets_CCN_3_month_part2, obs_ilat_list_CCN_3_month_part2, obs_ilon_list_CCN_3_month_part2 = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_3_month_part2)
        ## CCN_3 season_list
        month_season_list=season_list
        obs_subsets_CCN_3_season, obs_ilat_list_CCN_3_season, obs_ilon_list_CCN_3_season = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_3_season)
        ## CCN_30 month_part1
        month_season_list=month_list[0:6]
        obs_subsets_CCN_30_month_part1, obs_ilat_list_CCN_30_month_part1, obs_ilon_list_CCN_30_month_part1 = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_30_month_part1) ## dataframe subset and lists of lists
        ## CCN_30 month_part2
        month_season_list=month_list[6:12]
        obs_subsets_CCN_30_month_part2, obs_ilat_list_CCN_30_month_part2, obs_ilon_list_CCN_30_month_part2 = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_30_month_part2)
        ## CCN_30 season_list
        month_season_list=season_list
        obs_subsets_CCN_30_season, obs_ilat_list_CCN_30_season, obs_ilon_list_CCN_30_season = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_30_season)
        ## CCN_50 month_part1
        month_season_list=month_list[0:6]
        obs_subsets_CCN_50_month_part1, obs_ilat_list_CCN_50_month_part1, obs_ilon_list_CCN_50_month_part1 = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_50_month_part1) ## dataframe subset and lists of lists
        ## CCN_50 month_part2
        month_season_list=month_list[6:12]
        obs_subsets_CCN_50_month_part2, obs_ilat_list_CCN_50_month_part2, obs_ilon_list_CCN_50_month_part2 = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_50_month_part2)
        ## CCN_50 season_list
        month_season_list=season_list
        obs_subsets_CCN_50_season, obs_ilat_list_CCN_50_season, obs_ilon_list_CCN_50_season = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_CCN_50_season)
        ##################################################
        ## initialize and add to pdf of multiple figures
        ## model_vs_obs
        ## CCN_3
        ##################################################
        var_local='N3'
        obs_source='GASSP'
        filename_out= plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        hspace_val_overplot=0.3 ## larger if units non-empty and x-ticklabels of colorbar have many digits - sets height space b/w sub-figures
        hspace_val_diff=0.3
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        #####################################################################################################
        ## Loop over model nested dictionary levels, get model data, and map with observations overlaid
        #####################################################################################################
        for model,year_dictionaries in CCN_3_all_models_seasons_averaged_years.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ## (CCN_3 month_part1) map with obervations overlaid
                month_season_list=month_list[0:6] ## part1
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_3_all_models_months_averaged_years,SNMB_month_part1_CCN_3,RMSE_month_part1_CCN_3,pearson_month_part1_CCN_3,'$N_{3}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_3_month_part1,obs_ilon_list_CCN_3_month_part1,obs_subsets_CCN_3_month_part1,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_3,cmap_month_CCN_3,var_units_text_no_brackets,l_sci_format_month,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_3_month_part1,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0) ## 0 for l_float so doesn't use float_dp_list functionality
                ## (CCN_3 month_part1) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_3,cmap_month_CCN_3,var_units_text,l_sci_format_month,suggested_var_dp) ## only needed for cbar_units list w/out brackets
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_shared_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_month,'$N_{3}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp) 
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_3_month_part1,obs_ilon_list_CCN_3_month_part1,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                ## (CCN_3 month part2) map w/ observation overlay
                month_season_list=month_list[6:12] ## part2
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_3_all_models_months_averaged_years,SNMB_month_part2_CCN_3,RMSE_month_part2_CCN_3,pearson_month_part2_CCN_3,'$N_{3}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_3_month_part2,obs_ilon_list_CCN_3_month_part2,obs_subsets_CCN_3_month_part2,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_3,cmap_month_CCN_3,var_units_text_no_brackets,l_sci_format_month,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_3_month_part2,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                ## (CCN_3 month_part2) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_3,cmap_month_CCN_3,var_units_text,l_sci_format_month,suggested_var_dp)
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_shared_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_month,'$N_{3}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_3_month_part2,obs_ilon_list_CCN_3_month_part2,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                ## (CCN_3 season and half-years) map w/ observation overlay
                month_season_list=season_list
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_3_all_models_seasons_averaged_years,SNMB_season_CCN_3,RMSE_season_CCN_3,pearson_season_CCN_3,'$N_{3}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_3_season,obs_ilon_list_CCN_3_season,obs_subsets_CCN_3_season,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_CCN_3,colorbar_ticks_month6_CCN_3,cmap_season_CCN_3,cmap_month6_CCN_3,var_units_text_no_brackets,var_units_text_no_brackets,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_3_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                else:
                    plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets_CCN_3_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                ## (CCN_3 season and half-year) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_CCN_3,colorbar_ticks_month6_CCN_3,cmap_season_CCN_3,cmap_month6_CCN_3,var_units_text,var_units_text_no_brackets,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_distinct_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_season,l_sci_format_season,'$N_{3}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_3_season,obs_ilon_list_CCN_3_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                else:
                    plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list_CCN_3_season,obs_ilon_list_CCN_3_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
        pdf.close()
        ##################################
        ## model_vs_obs CCN_30
        ##################################
        var_local='N30'
        obs_source='GASSP'
        filename_out= plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        hspace_val_overplot=0.3
        hspace_val_diff=0.3
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        #####################################################################################################
        ## Loop over model nested dictionary levels, get model data, and map with observations overlaid
        #####################################################################################################
        for model,year_dictionaries in CCN_30_all_models_seasons_averaged_years.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ## (CCN_30 month_part1) map with obervations overlaid
                month_season_list=month_list[0:6] ## part1
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_30_all_models_months_averaged_years,SNMB_month_part1_CCN_30,RMSE_month_part1_CCN_30,pearson_month_part1_CCN_30,'$N_{30}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_30_month_part1,obs_ilon_list_CCN_30_month_part1,obs_subsets_CCN_30_month_part1,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_30,cmap_month_CCN_30,var_units_text_no_brackets,l_sci_format_month,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_30_month_part1,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0) ## 0 for l_float
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_30,cmap_month_CCN_30,var_units_text,l_sci_format_month,suggested_var_dp)
                ## (CCN_30 month_part1) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_shared_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_month,'$N_{30}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_30_month_part1,obs_ilon_list_CCN_30_month_part1,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                ## (CCN_30 month part2) map w/ observation overlay
                month_season_list=month_list[6:12] ## part2
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_30_all_models_months_averaged_years,SNMB_month_part2_CCN_30,RMSE_month_part2_CCN_30,pearson_month_part2_CCN_30,'$N_{30}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_30_month_part2,obs_ilon_list_CCN_30_month_part2,obs_subsets_CCN_30_month_part2,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_30,cmap_month_CCN_30,var_units_text_no_brackets,l_sci_format_month,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_30_month_part2,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_30,cmap_month_CCN_30,var_units_text,l_sci_format_month,suggested_var_dp)
                ## (CCN_30 month_part2) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_shared_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_month,'$N_{30}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_30_month_part2,obs_ilon_list_CCN_30_month_part2,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                ## (CCN_30 season and half-years) map w/ observation overlay
                month_season_list=season_list
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_30_all_models_seasons_averaged_years,SNMB_season_CCN_30,RMSE_season_CCN_30,pearson_season_CCN_30,'$N_{30}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_30_season,obs_ilon_list_CCN_30_season,obs_subsets_CCN_30_season,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_CCN_30,colorbar_ticks_month6_CCN_30,cmap_season_CCN_30,cmap_month6_CCN_30,var_units_text_no_brackets,var_units_text_no_brackets,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_30_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                else:
                    plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets_CCN_30_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_CCN_30,colorbar_ticks_month6_CCN_30,cmap_season_CCN_30,cmap_month6_CCN_30,var_units_text_no_brackets,var_units_text,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                ## (CCN_30 season and half-year) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_distinct_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_season,l_sci_format_season,'$N_{30}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_30_season,obs_ilon_list_CCN_30_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                else:
                    plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list_CCN_30_season,obs_ilon_list_CCN_30_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
        pdf.close()
        ##################################
        ## model_vs_obs CCN_50
        ##################################
        var_local='N50'
        obs_source='GASSP'
        filename_out= plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        hspace_val_overplot=0.3
        hspace_val_diff=0.3
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        #####################################################################################################
        ## Loop over model nested dictionary levels, get model data, and map with observations overlaid
        #####################################################################################################
        for model,year_dictionaries in CCN_50_all_models_seasons_averaged_years.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ## (CCN_50 month_part1) map with obervations overlaid
                month_season_list=month_list[0:6] ## part1
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_50_all_models_months_averaged_years,SNMB_month_part1_CCN_50,RMSE_month_part1_CCN_50,pearson_month_part1_CCN_50,'$N_{50}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_50_month_part1,obs_ilon_list_CCN_50_month_part1,obs_subsets_CCN_50_month_part1,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_50,cmap_month_CCN_50,var_units_text_no_brackets,l_sci_format_month,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_50_month_part1,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0) ## 0 for l_float
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_50,cmap_month_CCN_50,var_units_text,l_sci_format_month,suggested_var_dp)
                ## (CCN_50 month_part1) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_shared_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_month,'$N_{50}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_50_month_part1,obs_ilon_list_CCN_50_month_part1,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                ## (CCN_50 month part2) map w/ observation overlay
                month_season_list=month_list[6:12] ## part2
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_50_all_models_months_averaged_years,SNMB_month_part2_CCN_50,RMSE_month_part2_CCN_50,pearson_month_part2_CCN_50,'$N_{50}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_50_month_part2,obs_ilon_list_CCN_50_month_part2,obs_subsets_CCN_50_month_part2,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_50,cmap_month_CCN_50,var_units_text_no_brackets,l_sci_format_month,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_50_month_part2,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_shared_cbar(colorbar_ticks_month_CCN_50,cmap_month_CCN_50,var_units_text,l_sci_format_month,suggested_var_dp)
                ## (CCN_50 month_part2) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_shared_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_month,'$N_{50}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_50_month_part2,obs_ilon_list_CCN_50_month_part2,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                ## (CCN_50 season and half-years) map w/ observation overlay
                month_season_list=season_list
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(CCN_50_all_models_seasons_averaged_years,SNMB_season_CCN_50,RMSE_season_CCN_50,pearson_season_CCN_50,'$N_{50}$ ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_CCN_50_season,obs_ilon_list_CCN_50_season,obs_subsets_CCN_50_season,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_CCN_50,colorbar_ticks_month6_CCN_50,cmap_season_CCN_50,cmap_month6_CCN_50,var_units_text_no_brackets,var_units_text_no_brackets,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_CCN_50_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                else:
                    plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets_CCN_50_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list= prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_CCN_50,colorbar_ticks_month6_CCN_50,cmap_season_CCN_50,cmap_month6_CCN_50,var_units_text,var_units_text_no_brackets,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                ## (CCN_50 season and half-year) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list= prepare_bias_lists_distinct_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_season,l_sci_format_season,'$N_{50}$',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp,suggested_var_dp)
                ## levels need to be rounded to 2 sf, then integers
                levels_list_revised=[]
                for ilist,level_list in enumerate(levels_list):
                    level_list= round_to_2_sig_figs(level_list)
                    level_list= [round(x) for x in level_list]
                    levels_list_revised.append(level_list)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_CCN_50_season,obs_ilon_list_CCN_50_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                else:
                    plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list_CCN_50_season,obs_ilon_list_CCN_50_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
        pdf.close()
    ##  end '!=model_model'
    ###################################################
    ## model - vs - model maps where requested
    ## Enforce averaging across model years!
    ## need to calculate and show average absolute difference 
    ## between model pairs
    ## used itertools.combinations to efficiently handle model pairs
    ###################################################
    extreme_variable_differences_expected=0 ## This may change b/w variables, but 0 for AOD, 0 for Nd
    if comparison_type!='model_obs' and nmodels>1: ## skip if no interest in model-to-model comparisons
        plot_dir= root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/'#+model_file_str+'/'
        if not os.path.exists(plot_dir):
            make_path(plot_dir)
        ## Enforce model average across years
        l_average_model_years_enforced=[True for _ in l_average_model_years]
        CCN_3_all_models_months_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,month_list,CCN_3_all_models_months,var_cube_names[0])
        CCN_3_all_models_seasons_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,season_list,CCN_3_all_models_seasons,var_cube_names[0])
        CCN_30_all_models_months_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,month_list,CCN_30_all_models_months,var_cube_names[1])
        CCN_30_all_models_seasons_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,season_list,CCN_30_all_models_seasons,var_cube_names[1])
        CCN_50_all_models_months_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,month_list,CCN_50_all_models_months,var_cube_names[2])
        CCN_50_all_models_seasons_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,season_list,CCN_50_all_models_seasons,var_cube_names[2])
        #####################################################################
        ## Create a nested dictionaries for pairs of models
        ## so highest level is the name pair combination
        ## model pair nested dictionary structure otherwise identical to single-model versions
        #####################################################################
        ## bind pairs of models (any model dictionary will do, as only using first level)
        model_pair_absolute_differences_CCN_3_months_part1 = get_model_pair_absolute_differences(CCN_3_all_models_months_forced_averaged_years,month_list[0:6],nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_3_months_part2 = get_model_pair_absolute_differences(CCN_3_all_models_months_forced_averaged_years,month_list[6:12],nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_3_seasons = get_model_pair_absolute_differences(CCN_3_all_models_seasons_forced_averaged_years,season_list,nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_30_months_part1 = get_model_pair_absolute_differences(CCN_30_all_models_months_forced_averaged_years,month_list[0:6],nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_30_months_part2 = get_model_pair_absolute_differences(CCN_30_all_models_months_forced_averaged_years,month_list[6:12],nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_30_seasons = get_model_pair_absolute_differences(CCN_30_all_models_seasons_forced_averaged_years,season_list,nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_50_months_part1 = get_model_pair_absolute_differences(CCN_50_all_models_months_forced_averaged_years,month_list[0:6],nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_50_months_part2 = get_model_pair_absolute_differences(CCN_50_all_models_months_forced_averaged_years,month_list[6:12],nlat,nlon,lat_list)
        model_pair_absolute_differences_CCN_50_seasons = get_model_pair_absolute_differences(CCN_50_all_models_seasons_forced_averaged_years,season_list,nlat,nlon,lat_list)
        ## Get actual and proportional difference cubes for model pairs. Also, minium median values for colorbars
        ## CCN_3
        model_pair_actual_differences_CCN_3_months_part1,model_pair_proportional_differences_CCN_3_months_part1,minimum_median_for_actual_difference_CCN_3_months_part1,minimum_median_for_proportional_difference_CCN_3_months_part1,free_nudged_pairs_CCN_3_months_part1= get_pair_actual_and_proportional_differences(CCN_3_all_models_months_forced_averaged_years,month_list[0:6],free_or_nudged)
        model_pair_actual_differences_CCN_3_months_part2,model_pair_proportional_differences_CCN_3_months_part2,minimum_median_for_actual_difference_CCN_3_months_part2,minimum_median_for_proportional_difference_CCN_3_months_part2,free_nudged_pairs_CCN_3_months_part2= get_pair_actual_and_proportional_differences(CCN_3_all_models_months_forced_averaged_years,month_list[6:12],free_or_nudged)
        model_pair_actual_differences_CCN_3_seasons,model_pair_proportional_differences_CCN_3_seasons,minimum_median_for_actual_difference_CCN_3_seasons,minimum_median_for_proportional_difference_CCN_3_seasons,free_nudged_pairs_CCN_3_seasons= get_pair_actual_and_proportional_differences(CCN_3_all_models_seasons_forced_averaged_years,season_list,free_or_nudged)
        ## CCN_30
        model_pair_actual_differences_CCN_30_months_part1,model_pair_proportional_differences_CCN_30_months_part1,minimum_median_for_actual_difference_CCN_30_months_part1,minimum_median_for_proportional_difference_CCN_30_months_part1,free_nudged_pairs_CCN_30_months_part1= get_pair_actual_and_proportional_differences(CCN_30_all_models_months_forced_averaged_years,month_list[0:6],free_or_nudged)
        model_pair_actual_differences_CCN_30_months_part2,model_pair_proportional_differences_CCN_30_months_part2,minimum_median_for_actual_difference_CCN_30_months_part2,minimum_median_for_proportional_difference_CCN_30_months_part2,free_nudged_pairs_CCN_30_months_part2= get_pair_actual_and_proportional_differences(CCN_30_all_models_months_forced_averaged_years,month_list[6:12],free_or_nudged)
        model_pair_actual_differences_CCN_30_seasons,model_pair_proportional_differences_CCN_30_seasons,minimum_median_for_actual_difference_CCN_30_seasons,minimum_median_for_proportional_difference_CCN_30_seasons,free_nudged_pairs_CCN_30_seasons= get_pair_actual_and_proportional_differences(CCN_30_all_models_seasons_forced_averaged_years,season_list,free_or_nudged)
        ## CCN_50
        model_pair_actual_differences_CCN_50_months_part1,model_pair_proportional_differences_CCN_50_months_part1,minimum_median_for_actual_difference_CCN_50_months_part1,minimum_median_for_proportional_difference_CCN_50_months_part1,free_nudged_pairs_CCN_50_months_part1= get_pair_actual_and_proportional_differences(CCN_50_all_models_months_forced_averaged_years,month_list[0:6],free_or_nudged)
        model_pair_actual_differences_CCN_50_months_part2,model_pair_proportional_differences_CCN_50_months_part2,minimum_median_for_actual_difference_CCN_50_months_part2,minimum_median_for_proportional_difference_CCN_50_months_part2,free_nudged_pairs_CCN_50_months_part2= get_pair_actual_and_proportional_differences(CCN_50_all_models_months_forced_averaged_years,month_list[6:12],free_or_nudged)
        model_pair_actual_differences_CCN_50_seasons,model_pair_proportional_differences_CCN_50_seasons,minimum_median_for_actual_difference_CCN_50_seasons,minimum_median_for_proportional_difference_CCN_50_seasons,free_nudged_pairs_CCN_50_seasons= get_pair_actual_and_proportional_differences(CCN_50_all_models_seasons_forced_averaged_years,season_list,free_or_nudged)
        ####################################################################
        ## At this stage, we have nested dictionaries of model pairs
        ## model_pair_absolute_differences (months_part1 / months_part2 / seasons) - (single value per model pair)
        ## model_pair_actual_differences (as above) - (cubes per model pair)
        ## model_pair_proportional_differences (as above) - (cubes per model pair)
        ## dictionaries have identical structure, except deepest level
        ####################################################################
        ##
        ############################################################################################################################
        ## Automate calculation of colorbar levels, using power to rescale as appropriate according to
        ## a) ratio of absolute median to range AND for 2D (divergent) colorbars, b) relative size of negative min and positive max
        ############################################################################################################################
        extreme_variable_differences=2
        nticks=10
        ## CCN_3 months_part1
        colorbar_ticks_actual_difference_CCN_3_months_part1,cmap_actual_difference_CCN_3_months_part1 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_3_months_part1,minimum_median_for_actual_difference_CCN_3_months_part1,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_3_months_part1 = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_3_months_part1)
        colorbar_ticks_actual_difference_CCN_3_months_part1= [round(x) for x in colorbar_ticks_actual_difference_CCN_3_months_part1]
        colorbar_ticks_proportional_difference_CCN_3_months_part1,cmap_proportional_difference_CCN_3_months_part1 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_3_months_part1,minimum_median_for_proportional_difference_CCN_3_months_part1,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_3_months_part1 = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_3_months_part1)
        #CCN_3 months_part2
        colorbar_ticks_actual_difference_CCN_3_months_part2,cmap_actual_difference_CCN_3_months_part2 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_3_months_part2,minimum_median_for_actual_difference_CCN_3_months_part2,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_3_months_part2 = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_3_months_part2)
        colorbar_ticks_actual_difference_CCN_3_months_part2= [round(x) for x in colorbar_ticks_actual_difference_CCN_3_months_part2]
        colorbar_ticks_proportional_difference_CCN_3_months_part2,cmap_proportional_difference_CCN_3_months_part2 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_3_months_part2,minimum_median_for_proportional_difference_CCN_3_months_part2,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_3_months_part2 = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_3_months_part2)
        #CCN_3 seasons
        colorbar_ticks_actual_difference_CCN_3_seasons,cmap_actual_difference_CCN_3_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_3_seasons,minimum_median_for_actual_difference_CCN_3_seasons,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_3_seasons = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_3_seasons)
        colorbar_ticks_actual_difference_CCN_3_seasons= [round(x) for x in colorbar_ticks_actual_difference_CCN_3_seasons]
        colorbar_ticks_proportional_difference_CCN_3_seasons,cmap_proportional_difference_CCN_3_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_3_seasons,minimum_median_for_proportional_difference_CCN_3_seasons,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_3_seasons = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_3_seasons)
        ## CCN_30 months_part1
        colorbar_ticks_actual_difference_CCN_30_months_part1,cmap_actual_difference_CCN_30_months_part1 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_30_months_part1,minimum_median_for_actual_difference_CCN_30_months_part1,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_30_months_part1 = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_30_months_part1)
        colorbar_ticks_actual_difference_CCN_30_months_part1= [round(x) for x in colorbar_ticks_actual_difference_CCN_30_months_part1]
        colorbar_ticks_proportional_difference_CCN_30_months_part1,cmap_proportional_difference_CCN_30_months_part1 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_30_months_part1,minimum_median_for_proportional_difference_CCN_30_months_part1,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_30_months_part1 = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_30_months_part1)
        #CCN_30 months_part2
        colorbar_ticks_actual_difference_CCN_30_months_part2,cmap_actual_difference_CCN_30_months_part2 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_30_months_part2,minimum_median_for_actual_difference_CCN_30_months_part2,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_30_months_part2 = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_30_months_part2)
        colorbar_ticks_actual_difference_CCN_30_months_part2= [round(x) for x in colorbar_ticks_actual_difference_CCN_30_months_part2]
        colorbar_ticks_proportional_difference_CCN_30_months_part2,cmap_proportional_difference_CCN_30_months_part2 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_30_months_part2,minimum_median_for_proportional_difference_CCN_30_months_part2,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_30_months_part2 = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_30_months_part2)
        #CCN_30 seasons
        colorbar_ticks_actual_difference_CCN_30_seasons,cmap_actual_difference_CCN_30_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_30_seasons,minimum_median_for_actual_difference_CCN_30_seasons,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_30_seasons = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_30_seasons)
        colorbar_ticks_actual_difference_CCN_30_seasons= [round(x) for x in colorbar_ticks_actual_difference_CCN_30_seasons]
        colorbar_ticks_proportional_difference_CCN_30_seasons,cmap_proportional_difference_CCN_30_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_30_seasons,minimum_median_for_proportional_difference_CCN_30_seasons,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_30_seasons = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_30_seasons)
        ## CCN_50 months_part1
        colorbar_ticks_actual_difference_CCN_50_months_part1,cmap_actual_difference_CCN_50_months_part1 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_50_months_part1,minimum_median_for_actual_difference_CCN_50_months_part1,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_50_months_part1 = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_50_months_part1)
        colorbar_ticks_actual_difference_CCN_50_months_part1= [round(x) for x in colorbar_ticks_actual_difference_CCN_50_months_part1]
        colorbar_ticks_proportional_difference_CCN_50_months_part1,cmap_proportional_difference_CCN_50_months_part1 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_50_months_part1,minimum_median_for_proportional_difference_CCN_50_months_part1,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_50_months_part1 = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_50_months_part1)
        #CCN_50 months_part2
        colorbar_ticks_actual_difference_CCN_50_months_part2,cmap_actual_difference_CCN_50_months_part2 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_50_months_part2,minimum_median_for_actual_difference_CCN_50_months_part2,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_50_months_part2 = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_50_months_part2)
        colorbar_ticks_actual_difference_CCN_50_months_part2= [round(x) for x in colorbar_ticks_actual_difference_CCN_50_months_part2]
        colorbar_ticks_proportional_difference_CCN_50_months_part2,cmap_proportional_difference_CCN_50_months_part2 = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_50_months_part2,minimum_median_for_proportional_difference_CCN_50_months_part2,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_50_months_part2 = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_50_months_part2)
        #CCN_50 seasons
        colorbar_ticks_actual_difference_CCN_50_seasons,cmap_actual_difference_CCN_50_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_CCN_50_seasons,minimum_median_for_actual_difference_CCN_50_seasons,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_CCN_50_seasons = round_to_2_sig_figs(colorbar_ticks_actual_difference_CCN_50_seasons)
        colorbar_ticks_actual_difference_CCN_50_seasons= [round(x) for x in colorbar_ticks_actual_difference_CCN_50_seasons]
        colorbar_ticks_proportional_difference_CCN_50_seasons,cmap_proportional_difference_CCN_50_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_CCN_50_seasons,minimum_median_for_proportional_difference_CCN_50_seasons,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_CCN_50_seasons = round_to_2_sig_figs(colorbar_ticks_proportional_difference_CCN_50_seasons)
        #############################################################
        ## Plotting begins for model-model
        ## multiple figures in distinct pdf for each CCN diameter
        #############################################################
        # CCN 3 nm
        filename_out= plot_dir+'N3_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed, as will be recreated')
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        ## CCN_3  actual differences
        hspace_val_diff=0.1
        ## CCN_3 months_part1 actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_3_months_part1.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ############################################
                ## make lists of lists for routine plotting
                ############################################
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_3_months_part1,model_pair_absolute_differences_CCN_3_months_part1,1, f"N_3 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_3_months_part1[model]})",model, year,'abs.',month_list[0:6],'actual') # month_season_list changes for each call
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_3_months_part1
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_3_months_part1
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_3 months_part1 proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_3_months_part1.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_3_months_part1,model_pair_absolute_differences_CCN_3_months_part1,1, f"N_3 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_3_months_part1[model]})",model, year,'abs.', month_list[0:6],'proportional') 
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_3_months_part1
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_3_months_part1
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_3 months_part2 actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_3_months_part2.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ############################################
                ## make lists of lists for routine plotting
                ############################################
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_3_months_part2,model_pair_absolute_differences_CCN_3_months_part2,1, f"N_3 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_3_months_part2[model]})",model, year,'abs.',month_list[6:12],'actual')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_3_months_part2
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_3_months_part2
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_3 months_part2 proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_3_months_part2.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_3_months_part2,model_pair_absolute_differences_CCN_3_months_part2,1, f"N_3 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_3_months_part2[model]})",model, year,'abs.', month_list[6:12],'proportional')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_3_months_part2
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_3_months_part2
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_3 seasons actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_3_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ############################################
                ## make lists of lists for routine plotting
                ############################################
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_3_seasons,model_pair_absolute_differences_CCN_3_seasons,1, f"N_3 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_3_seasons[model]})",model, year,'abs.',season_list,'actual')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_3_seasons
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_3_seasons
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_3 seasons proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_3_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_3_seasons,model_pair_absolute_differences_CCN_3_seasons,1, f"N_3 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_3_seasons[model]})",model, year,'abs.', season_list,'proportional')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_3_seasons
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_3_seasons
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        pdf.close()
        ## CCN 30 nm
        filename_out= plot_dir+'N30_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed, as will be recreated')
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        ## CCN_30  actual differences
        hspace_val_diff=0.1
        ## CCN_30 months_part1 actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_30_months_part1.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_30_months_part1,model_pair_absolute_differences_CCN_30_months_part1,1, f"N_30 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_30_months_part1[model]})",model, year,'abs.',month_list[0:6],'actual') # month_season_list changes for each call
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_30_months_part1
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_30_months_part1
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_30 months_part1 proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_30_months_part1.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_30_months_part1,model_pair_absolute_differences_CCN_30_months_part1,1, f"N_30 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_30_months_part1[model]})",model, year,'abs.', month_list[0:6],'proportional') 
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_30_months_part1
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_30_months_part1
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_30 months_part2 actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_30_months_part2.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_30_months_part2,model_pair_absolute_differences_CCN_30_months_part2,1, f"N_30 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_30_months_part2[model]})",model, year,'abs.',month_list[6:12],'actual')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_30_months_part2
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_30_months_part2
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_30 months_part2 proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_30_months_part2.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_30_months_part2,model_pair_absolute_differences_CCN_30_months_part2,1, f"N_30 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_30_months_part2[model]})",model, year,'abs.', month_list[6:12],'proportional')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_30_months_part2
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_30_months_part2
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_30 seasons actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_30_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_30_seasons,model_pair_absolute_differences_CCN_30_seasons,1, f"N_30 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_30_seasons[model]})",model, year,'abs.',season_list,'actual')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_30_seasons
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_30_seasons
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_30 seasons proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_30_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_30_seasons,model_pair_absolute_differences_CCN_30_seasons,1, f"N_30 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_30_seasons[model]})",model, year,'abs.', season_list,'proportional')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_30_seasons
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_30_seasons
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        pdf.close()
        ## CCN 50 nm
        filename_out= plot_dir+'N50_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed, as will be recreated')
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        ## CCN_50  actual differences
        hspace_val_diff=0.1
        ## CCN_50 months_part1 actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_50_months_part1.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_50_months_part1,model_pair_absolute_differences_CCN_50_months_part1,1, f"N_50 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_50_months_part1[model]})",model, year,'abs.',month_list[0:6],'actual') # month_season_list changes for each call
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_50_months_part1
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_50_months_part1
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_50 months_part1 proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_50_months_part1.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_50_months_part1,model_pair_absolute_differences_CCN_50_months_part1,1, f"N_50 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_50_months_part1[model]})",model, year,'abs.', month_list[0:6],'proportional') 
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_50_months_part1
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_50_months_part1
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_50 months_part2 actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_50_months_part2.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_50_months_part2,model_pair_absolute_differences_CCN_50_months_part2,1, f"N_50 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_50_months_part2[model]})",model, year,'abs.',month_list[6:12],'actual')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_50_months_part2
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_50_months_part2
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_50 months_part2 proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_50_months_part2.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_50_months_part2,model_pair_absolute_differences_CCN_50_months_part2,1, f"N_50 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_50_months_part2[model]})",model, year,'abs.', month_list[6:12],'proportional')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_50_months_part2
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_50_months_part2
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_50 seasons actual differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_50_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_CCN_50_seasons,model_pair_absolute_differences_CCN_50_seasons,1, f"N_50 ({model[0]} - {model[1]} {free_nudged_pairs_CCN_50_seasons[model]})",model, year,'abs.',season_list,'actual')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_CCN_50_seasons
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_CCN_50_seasons
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units_text_no_brackets
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0 ## will force ignore of float_dp_list
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        ## CCN_50 seasons proportional differences
        for model,year_dictionaries in model_pair_actual_differences_CCN_50_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_model_title_lists(model_pair_proportional_differences_CCN_50_seasons,model_pair_absolute_differences_CCN_50_seasons,1, f"N_50 ({model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_CCN_50_seasons[model]})",model, year,'abs.', season_list,'proportional')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_CCN_50_seasons
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_CCN_50_seasons
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                l_float=0
                float_dp_list=automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        pdf.close()
        ## end '!=model_obs'
    ## end main




    

##############################################
## variable-specific functions needed by main
##############################################


def read_or_calculate_Nx(year,month,model_path,dust_treatment,filepath_model_month,target_cube,var_units, mode_setup):
    '''
    Read number concentration greater than X dry diameter
    Either a) directly from stash items 38437, 38700 and 38701 (sourced automatically if available)
    b) from file if previously calculated for mode/bin concentrations (checked automatically)
    Otherwise calculate here and save for future use elsehwere in toolkit

    Dry diameter can be 3, 30, 50 nm
    
    mode_setup is an integer index that determines the mode_sigma dictionary to be passed to 'calculate_mode_Nx'
    '''
    warnings.filterwarnings("ignore", category=UserWarning, message="Unable to create instance of HybridHeightFactory. The source data contains no field(s) for 'orography'.")
    ilev=0 ## unless otherwise defined, consider concentrations at surface
    l_calc_N_3=0
    l_calc_N_30=0
    l_calc_N_50=0
    N_3_file= ukl.Obtain_name(filepath_model_month,'m01s38i437') ## returns path as string if exists
    N_30_file= ukl.Obtain_name(filepath_model_month,'m01s38i700') ## returns path as string if exists
    N_50_file= ukl.Obtain_name(filepath_model_month,'m01s38i701') ## returns path as string if exists
    if not os.path.exists(model_path+'/python_processed/'+year):
        make_path(model_path+'/python_processed/'+year)
    if len(N_3_file)==0:
        l_calc_N_3=1
    else:
        N_3_cube=iris.load(N_3_file)
        if isinstance(N_3_cube, iris.cube.CubeList):
            N_3_cube = N_3_cube[0]
        if N_3_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
            N_3_cube=regrid_cube(N_3_cube,target_cube)
    if len(N_30_file)==0:
        l_calc_N_30=1
    else:
        N_30_cube=iris.load(N_30_file)
        if isinstance(N_30_cube, iris.cube.CubeList):
            N_30_cube = N_30_cube[0]
        if N_30_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
            N_30_cube=regrid_cube(N_30_cube,target_cube)
    if len(N_50_file)==0:
        l_calc_N_50=1
    else:
        N_50_cube=iris.load(N_50_file)
        if isinstance(N_50_cube, iris.cube.CubeList):
            N_50_cube = N_50_cube[0]
        if N_50_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
            N_50_cube=regrid_cube(N_50_cube,target_cube)
    ## test for any case where values need to be calculated, then calculate size distribution and number concentrations as needed
    if any((l_calc_N_3,l_calc_N_30,l_calc_N_50))==1:
        ## READ MODE NUMBER CONCENTRATIONS AND POSSIBLY BIN CONCENTRATIONS, COMPILE AND CALCULATE AS NEEDED
        ## From ukca_mode_setup.F90 ! Specify fixed geometric standard deviation for each mode
        ## glomap_variables_local%sigmag=[1.59,1.59,1.40,2.0,1.59,1.59,2.0,1.8] -- changes for i_mode_setup==12
        if mode_setup==2 or mode_setup==10:
            mode_sigmas = {'soluble_nucleation': 1.59, 'soluble_aitken': 1.59, 'soluble_accumulation': 1.4, 'soluble_coarse': 2.0, 'insoluble_aitken': 1.59}    
        elif mode_setup==8:
            mode_sigmas = {'soluble_nucleation': 1.59, 'soluble_aitken': 1.59, 'soluble_accumulation': 1.4, 'soluble_coarse': 2.0, 'insoluble_aitken': 1.59, 'insoluble_accumulation': 1.59, 'insoluble_coarse': 2.0}
        elif mode_setup==11: ## solinsol, so ins_ait removed
            mode_sigmas = {'soluble_nucleation': 1.59, 'soluble_aitken': 1.59, 'soluble_accumulation': 1.4, 'soluble_coarse': 2.0, 'insoluble_accumulation': 1.59, 'insoluble_coarse': 2.0}
        elif mode_setup==12:
            mode_sigmas = {'soluble_nucleation': 1.59, 'soluble_aitken': 1.59, 'soluble_accumulation': 1.4, 'soluble_coarse': 2.0, 'insoluble_aitken': 1.59, 'insoluble_accumulation': 1.59, 'insoluble_coarse': 1.59, 'insoluble_supercoarse': 1.8} ## note ins_cor has 1.59 sigma
        else:
            print('i_mode_setup: '+str(mode_setup)+' not yet aligned to aerosol evaluation toolkit')
        modes = mode_sigmas.keys() # descriptors only
        ###################################################################################################
        ## Convert modal number mixing ratio (i.e. volume mixing ratio) values into concentrations (cm-3)
        ## 3D fields, or read in where available - first 3 lines calculated regardless
        ###################################################################################################
        air_density,particle_density_of_air=calc_air_density_cube(filepath_model_month)
        if mode_setup==2:
            number_conc_cubes=calc_N_conc_i_mode_setup_2(filepath_model_month,particle_density_of_air,modes)
            diameter_cubes=calc_diameters_i_mode_setup_2(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes) ## (m)
        if mode_setup==8:
            number_conc_cubes=calc_N_conc_i_mode_setup_8(filepath_model_month,particle_density_of_air,modes)
            diameter_cubes=calc_diameters_i_mode_setup_8(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes) ## (m)
        if mode_setup==10:
            number_conc_cubes=calc_N_conc_i_mode_setup_10(filepath_model_month,particle_density_of_air,modes)
            diameter_cubes=calc_diameters_i_mode_setup_10(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes) ## (m)
        if mode_setup==11:
            number_conc_cubes=calc_N_conc_i_mode_setup_11(filepath_model_month,particle_density_of_air,modes)
            diameter_cubes=calc_diameters_i_mode_setup_11(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes) ## (m)
        if mode_setup==12:
            number_conc_cubes=calc_N_conc_i_mode_setup_12(filepath_model_month,particle_density_of_air,modes)
            diameter_cubes=calc_diameters_i_mode_setup_12(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes) ## (m)
        if dust_treatment!='classic': ## modal dust so read or calculate concentrations as needed (without dust bins) -- note "dust_treatment" no longer comes from namelist - defined here
            N_total_cube = np.sum([cube for cube in number_conc_cubes.values()])
            if l_calc_N_3: ## need to calculate b/c STASH was not present BUT may have already been post-processed elsewhere
                model_N_3_file= model_path+'/python_processed/'+year+'/N_3_'+year+month+'_'+dust_treatment+'_dust.nc' 
                if os.path.exists(model_N_3_file):
                    N_3_cube= iris.load_cube(model_N_3_file)
                    if isinstance(N_3_cube, iris.cube.CubeList):
                        N_3_cube = N_3_cube[0]
                else:
                    N_3_cube= calculate_mode_Nx(1.5e-9,number_conc_cubes,diameter_cubes,mode_sigmas,N_total_cube)
                    if N_3_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
                        N_3_cube=regrid_cube(N_3_cube,target_cube)
                    N_3_cube.data
                    iris.save(N_3_cube,model_N_3_file)
            if l_calc_N_30: ## need to calculate b/c STASH was not present BUT may have already been post-processed elsewhere
                model_N_30_file= model_path+'/python_processed/'+year+'/N_30_'+year+month+'_'+dust_treatment+'_dust.nc' 
                if os.path.exists(model_N_30_file):
                    N_30_cube= iris.load_cube(model_N_30_file)
                    if isinstance(N_30_cube, iris.cube.CubeList):
                        N_30_cube = N_30_cube[0]
                else:
                    N_30_cube= calculate_mode_Nx(15.0e-9,number_conc_cubes,diameter_cubes,mode_sigmas,N_total_cube)
                    if N_30_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
                        N_30_cube=regrid_cube(N_30_cube,target_cube)
                    N_30_cube.data
                    iris.save(N_30_cube,model_N_30_file)
            if l_calc_N_50: ## need to calculate b/c STASH was not present BUT may have already been post-processed elsewhere
                model_N_50_file= model_path+'/python_processed/'+year+'/N_50_'+year+month+'_'+dust_treatment+'_dust.nc' 
                if os.path.exists(model_N_50_file):
                    N_50_cube= iris.load_cube(model_N_50_file)
                    if isinstance(N_50_cube, iris.cube.CubeList):
                        N_50_cube = N_50_cube[0]
                else:
                    N_50_cube= calculate_mode_Nx(25.0e-9,number_conc_cubes,diameter_cubes,mode_sigmas,N_total_cube)
                    if N_50_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
                        N_50_cube=regrid_cube(N_50_cube,target_cube)
                    N_50_cube.data
                    iris.save(N_50_cube,model_N_50_file)
        else: #if dust_treatment=='bin':
            N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,dust_N_total=calculate_dust_6bin_N_conc(filepath_model_month,air_density)
            N_total_no_dust = np.sum([cube for cube in number_conc_cubes.values()])
            N_total_cube = N_total_no_dust+dust_N_total
            ## 6 dust bins
            nbin=6
            bin_sigma_list=[1.59,1.59,1.59,2.0,2.0,2.0] ## Assumed bin widths (for merging with modal structure) - only needed/used where dust_treatment==bin
            bin_median_radii = [0.112/2,0.356/2,1.12/2,3.56/2,11.2/2,35.6/2] ## 6 bin radii (um) - Values here from table 3 of AJones doc 'Dust_CLASSIC_into_modes.doc'
            if l_calc_N_3: ## need to calculate b/c STASH was not present BUT may have already been post-processed elsewhere
                model_N_3_file= model_path+'/python_processed/'+year+'/N_3_'+year+month+'_'+dust_treatment+'_dust.nc' 
                if os.path.exists(model_N_3_file):
                    N_3_cube= iris.load_cube(model_N_3_file)
                    if isinstance(N_3_cube, iris.cube.CubeList):
                        N_3_cube = N_3_cube[0]
                else:
                    N_3_cube= calculate_mode_6bin_Nx(1.5e-9,number_conc_cubes,diameter_cubes,mode_sigmas,N_total_cube,N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,bin_median_radii,bin_sigma_list)
                    if N_3_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
                        N_3_cube=regrid_cube(N_3_cube,target_cube)
                    N_3_cube.data
                    iris.save(N_3_cube,model_N_3_file)
            if l_calc_N_30: ## need to calculate b/c STASH was not present BUT may have already been post-processed elsewhere
                model_N_30_file= model_path+'/python_processed/'+year+'/N_30_'+year+month+'_'+dust_treatment+'_dust.nc' 
                if os.path.exists(model_N_30_file):
                    N_30_cube= iris.load_cube(model_N_30_file)
                    if isinstance(N_30_cube, iris.cube.CubeList):
                        N_30_cube = N_30_cube[0]
                else:
                    N_30_cube= calculate_mode_6bin_Nx(15.0e-9,number_conc_cubes,diameter_cubes,mode_sigmas,N_total_cube,N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,bin_median_radii,bin_sigma_list)
                    if N_30_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
                        N_30_cube=regrid_cube(N_30_cube,target_cube)
                    N_30_cube.data
                    iris.save(N_30_cube,model_N_30_file)
            if l_calc_N_50: ## need to calculate b/c STASH was not present BUT may have already been post-processed elsewhere
                model_N_50_file= model_path+'/python_processed/'+year+'/N_50_'+year+month+'_'+dust_treatment+'_dust.nc' 
                if os.path.exists(model_N_50_file):
                    N_50_cube= iris.load_cube(model_N_50_file)
                    if isinstance(N_50_cube, iris.cube.CubeList):
                        N_50_cube = N_50_cube[0]
                else:
                    N_50_cube= calculate_mode_6bin_Nx(25.0e-9,number_conc_cubes,diameter_cubes,mode_sigmas,N_total_cube,N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,bin_median_radii,bin_sigma_list)
                    if N_50_cube.shape not in {(86,144,192), (85,144,192), (144,192)}:
                        N_50_cube=regrid_cube(N_50_cube,target_cube)
                    N_50_cube.data
                    iris.save(N_50_cube,model_N_50_file)
    if N_3_cube.data.shape[0]==86:
        N_3_cube = N_3_cube[1:, ...]
        #N_3_cube.data = N_3_cube.data[1:, ...]  # removing first layer, which is an identical copy of the 2nd later - specified like this so shape matches pressure
    if N_3_cube.data.shape[0]==85:
        N_3_cube= N_3_cube[ilev,:]
    if N_30_cube.data.shape[0]==86:
        N_30_cube = N_30_cube[1:, ...]
        #N_30_cube.data = N_30_cube.data[1:, ...]  # removing first layer, which is an identical copy of the 2nd later - specified like this so shape matches pressure
    if N_30_cube.data.shape[0]==85:
        N_30_cube= N_30_cube[ilev,:]
    if N_50_cube.data.shape[0]==86:
        N_50_cube = N_50_cube[1:, ...]
        #N_50_cube.data = N_50_cube.data[1:, ...]  # removing first layer, which is an identical copy of the 2nd later - specified like this so shape matches pressure
    if N_50_cube.data.shape[0]==85:
        N_50_cube= N_50_cube[ilev,:]
    # standardize units before returning
    target_units = cf_units.Unit(var_units)
    # N3
    try:
        N_3_cube.convert_units(target_units)
    except:
        N_3_cube.units = target_units
    # N30
    try:
        N_30_cube.convert_units(target_units)
    except:
        N_30_cube.units = target_units
    # N50
    try:
        N_50_cube.convert_units(target_units)
    except:
        N_50_cube.units = target_units
    return(N_3_cube,N_30_cube,N_50_cube)





def get_all_aerosol_concentration_model_data(model_paths,month_list,season_list,model_years,suite_ids,target_cube,dust_treatment_dictionary,var_cube_names,var_units, mode_setups):
    '''
    Read each year of model data and calculate seasonal means. Averaging happens elsewhere if l_average_model_years
    This function call read_or_calculate_Nx (defined above) and inserts model data cubes into dictionary structure

    Below, CCN_X_all_models_seasons/months are nested dictionaries with keys representing suite-id (model), year (individual years) and month/season (specific to variable)
    '''
    CCN_3_all_models_months= dictionary_initialization(suite_ids,model_years,month_list) ## function to return empty nested dictionary with 3 levels
    CCN_30_all_models_months= dictionary_initialization(suite_ids,model_years,month_list) 
    CCN_50_all_models_months= dictionary_initialization(suite_ids,model_years,month_list) 
    CCN_3_all_models_seasons= dictionary_initialization(suite_ids,model_years,season_list)
    CCN_30_all_models_seasons= dictionary_initialization(suite_ids,model_years,season_list)
    CCN_50_all_models_seasons= dictionary_initialization(suite_ids,model_years,season_list)
    for imodel,model_path in enumerate(model_paths):
        print(imodel)
        model_years_local=model_years[imodel]
        suite_id=suite_ids[imodel]
        model_path=model_paths[imodel]
        imode = int(mode_setups[imodel])
        dust_treatment=dust_treatment_dictionary[mode_setups[imodel]]
        for imodel_year, model_year in enumerate(model_years_local):  ## Read model data for EACH YEAR (or single year) for EACH MODEL
            for imonth,month in enumerate(month_list):
                print(month)
                filepath_model_month = model_path +'/'+model_year+'/'+model_year+month+'/'  ## Atomic-MASS extraction, with soft, symbolic links containing long-form stash identifiers
                print(filepath_model_month)
                N_3_cube,N_30_cube,N_50_cube=read_or_calculate_Nx(model_year,month,model_path,dust_treatment,filepath_model_month,target_cube,var_units, imode)
                CCN_3_all_models_months[suite_id][model_year][month]=N_3_cube
                CCN_30_all_models_months[suite_id][model_year][month]=N_30_cube
                CCN_50_all_models_months[suite_id][model_year][month]=N_50_cube
                ## reneame month cubes
                CCN_3_all_models_months[suite_id][model_year][month].rename(var_cube_names[0])
                CCN_30_all_models_months[suite_id][model_year][month].rename(var_cube_names[1])
                CCN_50_all_models_months[suite_id][model_year][month].rename(var_cube_names[2])
            ## seasonal means so outside month loop
            print('Calculating seasonal means for '+model_path)
            ## DJF (month_list[0,1,11])
            CCN_3_season_subset= CubeList([CCN_3_all_models_months[suite_id][model_year][month_list[0]],CCN_3_all_models_months[suite_id][model_year][month_list[1]],CCN_3_all_models_months[suite_id][model_year][month_list[11]]])
            CCN_30_season_subset= CubeList([CCN_30_all_models_months[suite_id][model_year][month_list[0]],CCN_30_all_models_months[suite_id][model_year][month_list[1]],CCN_30_all_models_months[suite_id][model_year][month_list[11]]])
            CCN_50_season_subset= CubeList([CCN_50_all_models_months[suite_id][model_year][month_list[0]],CCN_50_all_models_months[suite_id][model_year][month_list[1]],CCN_50_all_models_months[suite_id][model_year][month_list[11]]])
            ## Removing all attributes that might differ between cubes, before merging cubes
            for cube in CCN_3_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_3_seasonal_subet= CCN_3_season_subset.merge_cube()
            CCN_3_all_models_seasons[suite_id][model_year]['Dec-Feb']= merged_cube_CCN_3_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_30_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_30_seasonal_subet= CCN_30_season_subset.merge_cube()
            CCN_30_all_models_seasons[suite_id][model_year]['Dec-Feb']= merged_cube_CCN_30_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_50_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_50_seasonal_subet= CCN_50_season_subset.merge_cube()
            CCN_50_all_models_seasons[suite_id][model_year]['Dec-Feb']= merged_cube_CCN_50_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## MAM (month_list[2,3,4])
            CCN_3_season_subset= CubeList([CCN_3_all_models_months[suite_id][model_year][month_list[2]],CCN_3_all_models_months[suite_id][model_year][month_list[3]],CCN_3_all_models_months[suite_id][model_year][month_list[4]]])
            CCN_30_season_subset= CubeList([CCN_30_all_models_months[suite_id][model_year][month_list[2]],CCN_30_all_models_months[suite_id][model_year][month_list[3]],CCN_30_all_models_months[suite_id][model_year][month_list[4]]])
            CCN_50_season_subset= CubeList([CCN_50_all_models_months[suite_id][model_year][month_list[2]],CCN_50_all_models_months[suite_id][model_year][month_list[3]],CCN_50_all_models_months[suite_id][model_year][month_list[4]]])
            for cube in CCN_3_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_3_seasonal_subet= CCN_3_season_subset.merge_cube()
            CCN_3_all_models_seasons[suite_id][model_year]['Mar-May']= merged_cube_CCN_3_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_30_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_30_seasonal_subet= CCN_30_season_subset.merge_cube()
            CCN_30_all_models_seasons[suite_id][model_year]['Mar-May']= merged_cube_CCN_30_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_50_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_50_seasonal_subet= CCN_50_season_subset.merge_cube()
            CCN_50_all_models_seasons[suite_id][model_year]['Mar-May']= merged_cube_CCN_50_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## JJA (month_list[5,6,7])
            CCN_3_season_subset= CubeList([CCN_3_all_models_months[suite_id][model_year][month_list[5]],CCN_3_all_models_months[suite_id][model_year][month_list[6]],CCN_3_all_models_months[suite_id][model_year][month_list[7]]])
            CCN_30_season_subset= CubeList([CCN_30_all_models_months[suite_id][model_year][month_list[5]],CCN_30_all_models_months[suite_id][model_year][month_list[6]],CCN_30_all_models_months[suite_id][model_year][month_list[7]]])
            CCN_50_season_subset= CubeList([CCN_50_all_models_months[suite_id][model_year][month_list[5]],CCN_50_all_models_months[suite_id][model_year][month_list[6]],CCN_50_all_models_months[suite_id][model_year][month_list[7]]])
            for cube in CCN_3_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_3_seasonal_subet= CCN_3_season_subset.merge_cube()
            CCN_3_all_models_seasons[suite_id][model_year]['Jun-Aug']= merged_cube_CCN_3_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_30_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_30_seasonal_subet= CCN_30_season_subset.merge_cube()
            CCN_30_all_models_seasons[suite_id][model_year]['Jun-Aug']= merged_cube_CCN_30_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_50_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_50_seasonal_subet= CCN_50_season_subset.merge_cube()
            CCN_50_all_models_seasons[suite_id][model_year]['Jun-Aug']= merged_cube_CCN_50_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## SON (month_list[8,9,10])
            CCN_3_season_subset= CubeList([CCN_3_all_models_months[suite_id][model_year][month_list[8]],CCN_3_all_models_months[suite_id][model_year][month_list[9]],CCN_3_all_models_months[suite_id][model_year][month_list[10]]])
            CCN_30_season_subset= CubeList([CCN_30_all_models_months[suite_id][model_year][month_list[8]],CCN_30_all_models_months[suite_id][model_year][month_list[9]],CCN_30_all_models_months[suite_id][model_year][month_list[10]]])
            CCN_50_season_subset= CubeList([CCN_50_all_models_months[suite_id][model_year][month_list[8]],CCN_50_all_models_months[suite_id][model_year][month_list[9]],CCN_50_all_models_months[suite_id][model_year][month_list[10]]])
            for cube in CCN_3_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_3_seasonal_subet= CCN_3_season_subset.merge_cube()
            CCN_3_all_models_seasons[suite_id][model_year]['Sep-Nov']= merged_cube_CCN_3_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_30_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_30_seasonal_subet= CCN_30_season_subset.merge_cube()
            CCN_30_all_models_seasons[suite_id][model_year]['Sep-Nov']= merged_cube_CCN_30_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_50_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_50_seasonal_subet= CCN_50_season_subset.merge_cube()
            CCN_50_all_models_seasons[suite_id][model_year]['Sep-Nov']= merged_cube_CCN_50_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## Oct-Mar (month_list[0,1,2,9,10,11])
            CCN_3_season_subset= CubeList([CCN_3_all_models_months[suite_id][model_year][month_list[0]],CCN_3_all_models_months[suite_id][model_year][month_list[1]],CCN_3_all_models_months[suite_id][model_year][month_list[2]],CCN_3_all_models_months[suite_id][model_year][month_list[9]],CCN_3_all_models_months[suite_id][model_year][month_list[10]],CCN_3_all_models_months[suite_id][model_year][month_list[11]]])
            CCN_30_season_subset= CubeList([CCN_30_all_models_months[suite_id][model_year][month_list[0]],CCN_30_all_models_months[suite_id][model_year][month_list[1]],CCN_30_all_models_months[suite_id][model_year][month_list[2]],CCN_30_all_models_months[suite_id][model_year][month_list[9]],CCN_30_all_models_months[suite_id][model_year][month_list[10]],CCN_30_all_models_months[suite_id][model_year][month_list[11]]])
            CCN_50_season_subset= CubeList([CCN_50_all_models_months[suite_id][model_year][month_list[0]],CCN_50_all_models_months[suite_id][model_year][month_list[1]],CCN_50_all_models_months[suite_id][model_year][month_list[2]],CCN_50_all_models_months[suite_id][model_year][month_list[9]],CCN_50_all_models_months[suite_id][model_year][month_list[10]],CCN_50_all_models_months[suite_id][model_year][month_list[11]]])
            for cube in CCN_3_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_3_seasonal_subet= CCN_3_season_subset.merge_cube()
            CCN_3_all_models_seasons[suite_id][model_year]['Oct-Mar']= merged_cube_CCN_3_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_30_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_30_seasonal_subet= CCN_30_season_subset.merge_cube()
            CCN_30_all_models_seasons[suite_id][model_year]['Oct-Mar']= merged_cube_CCN_30_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_50_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_50_seasonal_subet= CCN_50_season_subset.merge_cube()
            CCN_50_all_models_seasons[suite_id][model_year]['Oct-Mar']= merged_cube_CCN_50_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## Apr-Sep (month_list[3,4,5,6,7,8])
            CCN_3_season_subset= CubeList([CCN_3_all_models_months[suite_id][model_year][month_list[3]],CCN_3_all_models_months[suite_id][model_year][month_list[4]],CCN_3_all_models_months[suite_id][model_year][month_list[5]],CCN_3_all_models_months[suite_id][model_year][month_list[6]],CCN_3_all_models_months[suite_id][model_year][month_list[7]],CCN_3_all_models_months[suite_id][model_year][month_list[8]]])
            CCN_30_season_subset= CubeList([CCN_30_all_models_months[suite_id][model_year][month_list[3]],CCN_30_all_models_months[suite_id][model_year][month_list[4]],CCN_30_all_models_months[suite_id][model_year][month_list[5]],CCN_30_all_models_months[suite_id][model_year][month_list[6]],CCN_30_all_models_months[suite_id][model_year][month_list[7]],CCN_30_all_models_months[suite_id][model_year][month_list[8]]])
            CCN_50_season_subset= CubeList([CCN_50_all_models_months[suite_id][model_year][month_list[3]],CCN_50_all_models_months[suite_id][model_year][month_list[4]],CCN_50_all_models_months[suite_id][model_year][month_list[5]],CCN_50_all_models_months[suite_id][model_year][month_list[6]],CCN_50_all_models_months[suite_id][model_year][month_list[7]],CCN_50_all_models_months[suite_id][model_year][month_list[8]]])
            for cube in CCN_3_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_3_seasonal_subet= CCN_3_season_subset.merge_cube()
            CCN_3_all_models_seasons[suite_id][model_year]['Apr-Sep']= merged_cube_CCN_3_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_30_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_30_seasonal_subet= CCN_30_season_subset.merge_cube()
            CCN_30_all_models_seasons[suite_id][model_year]['Apr-Sep']= merged_cube_CCN_30_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            for cube in CCN_50_season_subset:
                for key in ["Conventions", "source"]:
                    if key in cube.attributes:
                        del cube.attributes[key]
            merged_cube_CCN_50_seasonal_subet= CCN_50_season_subset.merge_cube()
            CCN_50_all_models_seasons[suite_id][model_year]['Apr-Sep']= merged_cube_CCN_50_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## rename season cubes
            for iseason, season in enumerate(season_list):
                CCN_3_all_models_seasons[suite_id][model_year][season].rename(var_cube_names[0])
                CCN_30_all_models_seasons[suite_id][model_year][season].rename(var_cube_names[1])
                CCN_50_all_models_seasons[suite_id][model_year][season].rename(var_cube_names[2])
    return(CCN_3_all_models_months, CCN_30_all_models_months, CCN_50_all_models_months, CCN_3_all_models_seasons, CCN_30_all_models_seasons, CCN_50_all_models_seasons)




def get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years):
    '''
    Subset observational pandas dataframe according to values in month_season_list
    Returns observational subsets as list, along with lists of lists of ilat and ilon values where observation data exists for that month_season value
    '''
    # dataframe subset determined by month or season value
    obs_subset_0=df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[0]]
    obs_subset_1=df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[1]]
    obs_subset_2=df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[2]]
    obs_subset_3=df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[3]]
    obs_subset_4=df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[4]]
    obs_subset_5=df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[5]]
    obs_subsets=[obs_subset_0,obs_subset_1,obs_subset_2,obs_subset_3,obs_subset_4,obs_subset_5] # list of lists
    # ilat/ilon - needed for overplotting obs - ilev extension could be added here in future
    obs_ilat_list_0= obs_subset_0['ilat'].astype(int).tolist()
    obs_ilon_list_0= obs_subset_0['ilon'].astype(int).tolist()
    obs_ilat_list_1= obs_subset_1['ilat'].astype(int).tolist()
    obs_ilon_list_1= obs_subset_1['ilon'].astype(int).tolist()
    obs_ilat_list_2= obs_subset_2['ilat'].astype(int).tolist()
    obs_ilon_list_2= obs_subset_2['ilon'].astype(int).tolist()
    obs_ilat_list_3= obs_subset_3['ilat'].astype(int).tolist()
    obs_ilon_list_3= obs_subset_3['ilon'].astype(int).tolist()
    obs_ilat_list_4= obs_subset_4['ilat'].astype(int).tolist()
    obs_ilon_list_4= obs_subset_4['ilon'].astype(int).tolist()
    obs_ilat_list_5= obs_subset_5['ilat'].astype(int).tolist()
    obs_ilon_list_5= obs_subset_5['ilon'].astype(int).tolist()
    obs_ilat_list=[obs_ilat_list_0,obs_ilat_list_1,obs_ilat_list_2,obs_ilat_list_3,obs_ilat_list_4,obs_ilat_list_5]
    obs_ilon_list=[obs_ilon_list_0,obs_ilon_list_1,obs_ilon_list_2,obs_ilon_list_3,obs_ilon_list_4,obs_ilon_list_5]
    return(obs_subsets,obs_ilat_list,obs_ilon_list)






def make_model_lists_w_obs_diffs(model_nested_dictionary,SNMB_dictionary,RMSE_dictionary,pearson_dictionary,supertitle,model,year,obs_ilat_list,obs_ilon_list,obs_subset,value_to_marker_mapping,free_or_nudged_text,month_season_list):
    '''
    Collate lists of data for plotting 3x2 sub-figures
    applies to all options a) model_obs difference, b) model_obs bias and c) model_model differences

    model_nested_dictionary has levels 1) model name, 2) year, 3) month_season, 4) N96 data cube
    other dictionaries have identical structure apart from the deepest level, which is a single value
    model and year are passed so correct cubes and error metrics can be accessed
    supertitle is the intended overarching figure title (probably variable name)
    lists of cube data and titles are returned
    obs data included here with ilat ilon and values for model-obs difference calculations and composite lists for plotting
    value_to_marker_mapping is related to proportion of obs years available compared to span of observation years
    '''
    ## use of error metrics with same dictionary structure as model data
    cube_list=[]
    title_list=[]
    obs_diff_list=[]
    obs_marker_list=[]
    for imonth_season, month_season in enumerate(month_season_list):
        cube_local=model_nested_dictionary[model][year][month_season]
        ## Test cube shape
        if cube_local.data.shape[0] == 85 or cube_local.data.shape[0] == 86:
            cube_local = cube_local[0,:]
        cube_list.append(cube_local)
        ## Sometimes no values, so do not print if missing
        if month_season in SNMB_dictionary[model][year]:
            # RMSE and Pearson sometimes 'None'
            if RMSE_dictionary[model][year][month_season]!=None:
                title = (f"[{month_season}]  \n" f"SNMB: {np.round(SNMB_dictionary[model][year][month_season], 1)}, " f"RMSE: {np.round(RMSE_dictionary[model][year][month_season], 1)}, " f"Pearson: {np.round(pearson_dictionary[model][year][month_season], 2)}")
            else:
                title = (f"[{month_season}]  \n" f"SNMB: {np.round(SNMB_dictionary[model][year][month_season], 1)}, " f"RMSE: N/A, Pearson: N/A")
        else:
            title = (f"[{month_season}]  \n")
        title_list.append(title)
        obs_diff_list.append(cube_local.data[obs_ilat_list[imonth_season],obs_ilon_list[imonth_season]] - obs_subset[imonth_season]['value'].tolist())
        obs_marker_list.append([value_to_marker_mapping[value] for value in obs_subset[imonth_season]['proportion_of_years'].tolist()])
    title_list.append(supertitle)
    return(cube_list,title_list,obs_diff_list,obs_marker_list)



def make_model_model_title_lists(model_nested_dictionary,model_nested_dictionary_metric,accuracy,supertitle,model,year,diff_type_text,month_season_list,actual_or_proportional):
    '''
    Returns lists of lists of cubes and titles for plotting uses only
    '''
    cube_list=[]
    title_list=[]
    for imonth_season, month_season in enumerate(month_season_list):
        cube_local= model_nested_dictionary[model][year][month_season]
        cube_list.append(cube_local)
        if hasattr(model_nested_dictionary_metric[model][year][month_season], "data"):
            title_list.append(f' [{month_season}] {actual_or_proportional} difference \n Mean {diff_type_text}. difference: '+str(np.round(model_nested_dictionary_metric[model][year][month_season].data,accuracy)))
        else:
            title_list.append(f' [{month_season}] {actual_or_proportional} difference \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year][month_season][0],accuracy)))
    title_list.append(supertitle)
    return(cube_list,title_list)



def prepare_overlay_plot_shared_cbar(colorbar_ticks, cmap, var_units, l_sci_format, suggested_var_dp):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model overlaid with observation data figures
    '''
    levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks # chaining assignments
    levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
    cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap
    cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units
    cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format
    l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    float_dp_list=automate_rounding(levels_list,suggested_var_dp) ## Function automates increment of dp's until no repetition, or reaches 3 dp (max size available)
    return(levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list)


def prepare_bias_lists_shared_cbar(obs_diff_list,even_levels_needed,extreme_value_for_diffs,l_sci_format,var_title_text,model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model bias figures
    '''
    min_obs_diff=1e9
    max_obs_diff=-1e9
    for imonth in np.arange(len(obs_diff_list)):  ## shared colorbars across all months here
        ## some months contain no obs, so empty obs_diff_list
        if len(obs_diff_list[imonth])==0 :
            min_local = 1e9
            max_local= -1e9
        else:
            min_local=np.min(obs_diff_list[imonth])
            max_local=np.max(obs_diff_list[imonth])
        if min_local<min_obs_diff:
            min_obs_diff=min_local
        if max_local>max_obs_diff:
            max_obs_diff=max_local
    if min_obs_diff>0 or max_obs_diff<0: ## unidirectional colorbar
        colorbar_ticks_obs_difference,cmap_obs_difference= get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_unidirectional(1),0,even_levels_needed,extreme_value_for_diffs) ## power==1
    else:
        colorbar_ticks_obs_difference,cmap_obs_difference= get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_divergent(1,np.abs(min_obs_diff),np.abs(max_obs_diff)),0,even_levels_needed,extreme_value_for_diffs)
    levels1 = levels2 = levels3 = levels4=levels5=levels6= colorbar_ticks_obs_difference
    levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
    cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_obs_difference
    cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format
    l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    title_list[6]=var_title_text+' bias  ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')' ## replacing overarching figure supertitle from earlier plot
    float_dp_list=automate_rounding(levels_list,suggested_var_dp)
    return(levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list)




def prepare_overlay_plot_distinct_cbar(colorbar_ticks_a, colorbar_ticks_b, cmap_a, cmap_b, var_units_a, var_units_b, l_sci_format_a, l_sci_format_b, suggested_var_dp_a, suggested_var_dp_b):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model overlaid with observation data figures, where 2 distinct colorbars are needed
    '''
    levels1= levels2 = levels3 = levels4 = colorbar_ticks_a
    levels5 = levels6 = colorbar_ticks_b
    levels_list=[levels1, levels2, levels3, levels4, levels5, levels6]
    levels_list_subset_a= [levels1, levels2, levels3, levels4]
    levels_list_subset_b= [levels5, levels6]
    float_dp_list_a = automate_rounding(levels_list_subset_a,suggested_var_dp_a)
    float_dp_list_b = automate_rounding(levels_list_subset_b,suggested_var_dp_b)
    float_dp_list= float_dp_list_a + float_dp_list_b
    cmap1= cmap2 = cmap3 = cmap4 = cmap_a
    cmap5 = cmap6 = cmap_b
    cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 =  var_units_a
    cbar_units5 = cbar_units6 = var_units_b
    cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 =  l_sci_format_a
    l_sci_format5 = l_sci_format6 = l_sci_format_b
    l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    return(levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list)


def prepare_bias_lists_distinct_cbar(obs_diff_list,even_levels_needed,extreme_value_for_diffs,l_sci_format_a,l_sci_format_b,var_title_text,model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp_a,suggested_var_dp_b):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model bias figures, where 2 distinct colorbars are needed
    '''
    ## first 4 figures
    min_obs_diff=1e9
    max_obs_diff=-1e9
    for imonth in np.arange(len(obs_diff_list)-2):  ## shared colorbars across all months except final 2
        ## some months contain no obs, so empty obs_diff_list
        if len(obs_diff_list[imonth])==0 :
            min_local = 1e9
            max_local= -1e9
        else:
            min_local=np.min(obs_diff_list[imonth])
            max_local=np.max(obs_diff_list[imonth])
        if min_local<min_obs_diff:
            min_obs_diff=min_local
        if max_local>max_obs_diff:
            max_obs_diff=max_local
    if min_obs_diff>0 or max_obs_diff<0:
        colorbar_ticks_obs_difference_a,cmap_obs_difference_a= get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_unidirectional(1),0,even_levels_needed,extreme_value_for_diffs) ## power==1 as appropriate for bias figures, 8 levels, returned as 8 
    else:
        colorbar_ticks_obs_difference_a,cmap_obs_difference_a= get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_divergent(1,np.abs(min_obs_diff),np.abs(max_obs_diff)),0,even_levels_needed-1,extreme_value_for_diffs) ## 7 ticks returned as 13 w/ 0 centre, 0 extreme
    ## final 2 figures
    min_obs_diff=1e9
    max_obs_diff=-1e9
    for imonth in (np.arange(2)+4):  ## shared colorbars across all months except final 2
        ## some months contain no obs, so empty obs_diff_list
        if len(obs_diff_list[imonth])==0 :
            min_local = 1e9
            max_local= -1e9
        else:
            min_local=np.min(obs_diff_list[imonth])
            max_local=np.max(obs_diff_list[imonth])
        if min_local<min_obs_diff:
            min_obs_diff=min_local
        if max_local>max_obs_diff:
            max_obs_diff=max_local
    if min_obs_diff>0 or max_obs_diff<0:
        colorbar_ticks_obs_difference_b,cmap_obs_difference_b= get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_unidirectional(1),0,even_levels_needed,extreme_value_for_diffs) ## power==1 as appropriate for bias figures, 8 levels, returned as 8 
    else:
        colorbar_ticks_obs_difference_b,cmap_obs_difference_b= get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_divergent(1,np.abs(min_obs_diff),np.abs(max_obs_diff)),0,even_levels_needed-1,extreme_value_for_diffs) ## 7 ticks returned as 13 w/ 0 centre, 0 extreme
    levels1 = levels2 = levels3 = levels4 = colorbar_ticks_obs_difference_a
    levels5 = levels6 = colorbar_ticks_obs_difference_b
    levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
    levels_list_subset_a= [levels1, levels2, levels3, levels4]
    levels_list_subset_b= [levels5, levels6]
    float_dp_list_a = automate_rounding(levels_list_subset_a,suggested_var_dp_a)
    float_dp_list_b = automate_rounding(levels_list_subset_b,suggested_var_dp_b)
    float_dp_list= float_dp_list_a + float_dp_list_b
    cmap1= cmap2 = cmap3 = cmap4 = cmap_obs_difference_a
    cmap5 = cmap6 = cmap_obs_difference_b
    cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4  = l_sci_format_a
    l_sci_format5 = l_sci_format6 = l_sci_format_b
    l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    title_list[6]=var_title_text+' bias  ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')' ## replacing overarching figure supertitle from simple map
    return(levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list)


def get_model_pair_absolute_differences(model_dictionary,month_or_season_list,nlat,nlon,lat_list):
    '''
    Takes a 3 level dictionary containing cubes (multi-year averaging enforced here)
    Returns absolute global-mean differences in model pairs as dictionary with same structure, where model pairs replaces model items
    '''
    #########################################################
    ## Area weighted model-model differences need to be calculated
    ## within model pairs loop below - weights consistent
    #########################################################
    weights_area=np.zeros((nlat,nlon))
    latr = np.deg2rad(lat_list)
    for ilon in np.arange(nlon):
        weights_area[:,ilon] = np.cos(latr)
    weights_mean= np.mean(weights_area)
    weights_rescaled= weights_area/weights_mean
    model_pairs = itertools.combinations(model_dictionary.keys(), 2)  ## NOTE, iteration tools are exhausted after single use, so need to be remade each time
    model_pair_absolute_differences= {}
    for model1, model2 in model_pairs:
        model_pair_absolute_differences[(model1,model2)]= {}
        model1_data= model_dictionary[model1]
        model2_data= model_dictionary[model2]
        for year1, months_or_seasons_model1 in model1_data.items(): ## year strings for models may already be multi-year
            for year2, months_or_seasons_model2 in model2_data.items():
                year_pair=f"{year1}_vs_{year2}"
                if year_pair not in model_pair_absolute_differences[(model1,model2)]:
                    model_pair_absolute_differences[(model1,model2)][year_pair]= {}
                for month_season in month_or_season_list:
                    cube_model1= months_or_seasons_model1[month_season]
                    cube_model2= months_or_seasons_model2[month_season]
                    absolute_difference_cube= np.abs(cube_model1.data - cube_model2.data)
                    weighted_difference= np.sum(absolute_difference_cube*weights_rescaled)/(nlat*nlon)
                    if month_season not in model_pair_absolute_differences[(model1,model2)][year_pair]:
                        model_pair_absolute_differences[(model1,model2)][year_pair][month_season] = []
                    model_pair_absolute_differences[(model1,model2)][year_pair][month_season].append(weighted_difference)
    return(model_pair_absolute_differences)




def get_pair_actual_and_proportional_differences(dictionary_all_models_months_seasons_forced_averaged_years,month_season_list,free_or_nudged):
    '''
    Takes a 3 level dictionary containing cubes (multi-year averaging enforced here)
    Returns cubes of differences in model pairs as dictionary with same structure, where model pairs replaces model items
    '''
    free_nudged_pairs={}
    models=list(dictionary_all_models_months_seasons_forced_averaged_years.keys()) ## any nested dictionary will do. Used for model indexing (idx1, idx2) to access corresponding nested dictionary levels
    model_pairs = itertools.combinations(dictionary_all_models_months_seasons_forced_averaged_years.keys(), 2)
    for model1, model2 in model_pairs:
        idx1, idx2 = models.index(model1), models.index(model2)
        combined_string= f"{free_or_nudged[idx1]}_vs_{free_or_nudged[idx2]}"
        free_nudged_pairs[(model1,model2)]=combined_string
    model_pairs = itertools.combinations(dictionary_all_models_months_seasons_forced_averaged_years.keys(), 2) 
    ## empty dictionaries to contain nested elements
    model_pair_actual_differences= {}
    model_pair_proportional_differences= {}
    ####################################################################################
    ## Calculate model pair actual differences and proportional differences
    ## and store in nested dictionaries - also calculate minimum medians for colorbars
    ####################################################################################
    minimum_median_for_actual_difference=1e9
    minimum_median_for_proportional_difference= 1e9
    for model1, model2 in model_pairs:
        model_pair_actual_differences[(model1, model2)] = {}
        model_pair_proportional_differences[(model1, model2)] = {}
        model1_data = dictionary_all_models_months_seasons_forced_averaged_years[model1]
        model2_data = dictionary_all_models_months_seasons_forced_averaged_years[model2]
        for year1, months_seasons_model1 in model1_data.items():
            for year2, months_seasons_model2 in model2_data.items():
                year_pair=f"{year1}_vs_{year2}"
                if year_pair not in model_pair_actual_differences[(model1,model2)]:
                    model_pair_actual_differences[(model1, model2)][year_pair] = {}
                if year_pair not in model_pair_proportional_differences[(model1,model2)]:
                    model_pair_proportional_differences[(model1, model2)][year_pair] = {}
                for month_season in month_season_list:
                    # Extract cubes for the relevant season
                    cube_model1 = months_seasons_model1[month_season]
                    cube_model2 = months_seasons_model2[month_season]
                    # Compute the difference
                    actual_difference_cube = cube_model1 - cube_model2
                    proportional_difference_cube = actual_difference_cube / cube_model2 *100  # percentage
                    if np.median(np.abs(actual_difference_cube.data))<=minimum_median_for_actual_difference:
                        minimum_median_for_actual_difference= np.median(np.abs(actual_difference_cube.data))
                        #print(f"new minimum for actual difference median: {minimum_median_for_actual_difference}")
                    if np.median(np.abs(proportional_difference_cube.data))<=minimum_median_for_proportional_difference:
                        minimum_median_for_proportional_difference= np.median(np.abs(proportional_difference_cube.data))
                        #print(f"new minimum for proportional difference median: {minimum_median_for_proportional_difference}")
                    # Store the cubes in the nested dictionary at deepest level
                    model_pair_actual_differences[(model1, model2)][year_pair][month_season] = actual_difference_cube
                    model_pair_proportional_differences[(model1, model2)][year_pair][month_season] = proportional_difference_cube
    return(model_pair_actual_differences,model_pair_proportional_differences,minimum_median_for_actual_difference,minimum_median_for_proportional_difference,free_nudged_pairs)


def get_cbar_using_ratio_range_to_median_of_diff(dictionary_model_pair_differences,minimum_median_diff,extreme_variable_values_expected,nticks,alternative_cmap):
    '''
    Automate colorbar features using properties of model pair differences
    '''
    min_difference,max_difference= get_min_max_from_nested_dictionary(dictionary_model_pair_differences,extreme_variable_values_expected)
    range_of_difference= max_difference - min_difference
    ratio_difference_median_to_range= minimum_median_diff / range_of_difference *100
    ## assign power values, and calculate colorbar ticks accordingly. cmap will be unidirectional or divergent depending on values to be plotted
    if min_difference > 0 or max_difference < 0: # unidirectional colorbar required
        colorbar_ticks_diff,cmap_diff= get_cbar_limits(min_difference,max_difference,assign_power_unidirectional(ratio_difference_median_to_range),alternative_cmap,nticks,extreme_variable_values_expected)
    else:
        colorbar_ticks_diff,cmap_diff= get_cbar_limits(min_difference,max_difference,assign_power_divergent(ratio_difference_median_to_range,np.abs(min_difference),np.abs(max_difference)),alternative_cmap,nticks,extreme_variable_values_expected)
    return(colorbar_ticks_diff,cmap_diff)



if __name__ == "__main__": #If called from the command line as a script then run the "main" function
        main()























































