#!/use/bin/python

## Creates maps of Aerosol Optical Depth - a) AeroNet vs model output, and/or b) model vs model
## a) optional averaging of model years and enforced observational mean for observational data when namelist:comparison_type is model_obs
## b) enforced model multi-year average when necessary, where namelist:comparison/_type is model_model

## Only plots 380 and 1020 nm wavelengths. Very similar comparison b/w 380 and 440, and b/w 870 and 1020 in GC5. Sparse AeroNet data at other wavelengths
## Seasons plus
## Mar: b/c regional biases differ in North and South of Europe
## Jul: b/c i) regional biases differ in North and South of North America, and ii) biases in Asia and South Europe contrast w/ Mar

################################################################################################################################
## FIGURES
##
## a)  -> seasonal mean values (3x2 figure) w/  b) specific months - Mar / Jul - based on existing biases in GC5
## 
## b) bias maps (& if nudged or only few years -> w/ proportion of observation years that overlap model year - marker overlay )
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
import pandas as pd ## observations stored in pandas dataframes
import sys 
from pathlib import Path
import matplotlib.backends.backend_pdf ## for saving all figures into single pdf
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract ## most not currently used
from matplotlib.colors import BoundaryNorm  ## not currently used 
import matplotlib.lines as mlines ## for adding bespoke markers to legends
from scipy.stats import pearsonr 
from scipy import stats
from sklearn.metrics import r2_score
import warnings ## to suppress specific, excessive runtime warnings
from iris.warnings import IrisUserWarning
from iris.warnings import IrisVagueMetadataWarning
import itertools ## to efficiently handle model suite-id pairs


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
        break

## TEMPORARY FOR TESTING CODE
#sys.path.append('/gws/nopw/j04/acure/lregayre/')
# to use above, need to change 'from ..aerosol_evaluation_toolkit.' to 'from aerosol_evaluation_toolkit.'
## END TEMPORARY

from aerosol_evaluation_toolkit.utilities.read_write_save import make_path
from aerosol_evaluation_toolkit.utilities.get_lat_lon import * ## lat and lon cube indices from observation data lat/lon values, also 'example_N96_lat_lon'
from aerosol_evaluation_toolkit.plotting_functions.maps import *  ## maps of various configurations, scatterplots, etc.
from aerosol_evaluation_toolkit.utilities.read_namelist_mod import read_namelist ## Read namelist dictionary using path
from aerosol_evaluation_toolkit.utilities.os_functions import search_for_file_with_string ## search directory for filename containing specified string and return True/False
from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA library function to identify file by long-version stash id in filename
from aerosol_evaluation_toolkit.utilities.process_model_and_obs_data import * ## get_model_year_str, dictionary_initialization, obs_station_subsets, obs_station_data_compilation, average_obs_w_proportion, calculate_model_multiyear_mean, average_model_years, calculate_station_error_metrics_all_models
from aerosol_evaluation_toolkit.plotting_functions.colorbar_automate import * ## get_cbar_limits, get, power_space, round_for_colorbar_limits, power_trigger functions, assign_power_divergent, assign_power_unidirectional, get_min_max_from_nested_dictionary, get_two_sets_min_mix_from_nested_dictionary, minimum_median_season_month_values_from_nested_dictionary



def main(): 
    # Read in the namelist dictionary - user based information
    work_dir= 'aerosol_evaluation_toolkit'  ## folder within github_root_path 
    namelist_prefix_dir = 'namelists'
    namelist_str = 'namelist_aerosol_evaluation_toolkit_symbolic_link' ## the soft, symbolic link - will remain unchanged by the user (.py omitted)
    (namelist_outputs) = read_namelist(work_dir,namelist_prefix_dir,namelist_str) ## Function local to aerosol_evaluation_toolkit, reads user-defined specifications 
    github_root_path= namelist_outputs['github_root_path'][0] ## location of github repository, used as base to locate observational data (from repository)
    model_version= namelist_outputs['model_version']  ## list of free text elements describing suite(s)
    model_paths = namelist_outputs['model_paths'] ## list of paths to model directories where monthly mean data stored (location of soft, symbolic links)
    suite_ids = namelist_outputs['suite_ids'] ## list of model suite-id names
    nmodels= len(model_paths)
    model_years=namelist_outputs['model_years'] ## list of list(s) of model years to be processed for each model
    observation_years=namelist_outputs['observation_years'] ## single list of observation years to be processed
    obs_type = 'station_data' ## hard-coded to remove namelist item
    l_average_model_years= namelist_outputs['l_average_model_years'] ## True/False to indicate if specific model output is preferentially averaged across years prior to plotting 
    comparison_type=namelist_outputs['comparison_type'][0] ## single element read from a list - opions are 'model_obs', 'model_model' or 'model_model_obs' - see header of this file
    free_or_nudged= namelist_outputs['free_or_nudged'] ## list of descriptors for figure legends
    root_plot_path=namelist_outputs['root_plot_path'][0] ## any path user has write access to - where sub-directories will be made and figures stored
    extreme_variable_values_expected =1 # variable-specific, used to adjust colorbar limits of model with obs overlaid 
    extreme_value_for_diffs=0 ## variable-specific. Sets colorbar limits on model-obs difference comparison figures
    seasonal_only = namelist_outputs['seasonal_only'][0] ## T/True/TRUE of other
    mode_setups = namelist_outputs['i_mode_setup'] ## indices matching i_mode_setup - used to identify appropriate AOD stash
    ## Target cube is passed into function to collate model data, so is read here even though may not be used
    print('\n Currently running plot_AOD_vs_AERONET_map.py \n')
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=UserWarning, message="Unable to create instance of HybridHeightFactory. The source data contains no field(s) for 'orography'.")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    separator = '.'  # Custom separator for relative location identification (github requirement)
    target_path = os.path.join(work_dir, "target_cubes").replace(separator, '/')
    target_cube=iris.load(ukl.Obtain_name(target_path,'AOD_N96'))
    if isinstance(target_cube, iris.cube.CubeList): ## just the target cube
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
    ## AOD specific features
    hspace_val=0.08
    var='AOD'
    var_cube_name='aod' ## for both 380 and 1020 nm files
    var_units=''
    month_list=['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'] ## LR - currently all months for all years (if multiple, or averaged) but may be distilled
    month_list_titles=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    month_indices=range(0,11)
    nmonths = len(month_list)
    season_list= ['Dec-Feb','Mar-May','Jun-Aug','Sep-Nov','Mar','Jul'] ## chosen based on existing contrasts in regional biases
    month_season_mapping={'DJF': season_list[0],'MAM':season_list[1],'JJA':season_list[2],'SON':season_list[3],'MAR':season_list[4],'JUL':season_list[5]}
    l_sci_format_season=False  ## numeric type for colorbars
    l_sci_format_month=False
    suggested_AOD_dp=1 ## starting point for automation of colorbar labels
    ## Figure features - some specific to AOD, others for overlaying proportion of years included in obs data average
    ## original code used prescribed levels for figures - now colorbar levels are automatically calcualted
    ## colormaps for model-obs figures - prescribed colormaps still used
    cmap_var= plt.get_cmap('viridis')
    cmap_diff= plt.get_cmap('PRGn_r') # The viridis colormap is recommended as being colorblind friendly, but for differences, need a divergent map
    proportion_legend_text_list=['All years','80% years','60% years','40% years','20% years']
    proportion_obs_marker_overlay_list=['o','_','|','+','x']
    ## Get standard N96 lat/lon from example file - for reading obs data
    N96_file= github_root_path+'/aerosol_post_processing/aerosol_evaluation_toolkit/utilities/N96_orography.nc'
    lat_list,lon_list=example_N96_lat_lon(N96_file)
    nlat=len(lat_list)
    nlon=len(lon_list)
    ###############################################################################################################################################################################
    ## AOD data exists for all months, so UNLIKE aerosol_size_distribution.py (where model data only read at times where observations were available),
    ## this code reads all required model data for specified suite_id and model_year values, then average across SEASONS and retain KEY MONTHS
    ## Mar: b/c regional biases differ in North and South of Europe
    ## Jul: b/c regional biases differ in North and South of North America - biases in Asia and South Europe contrast w/ Mar
    ##
    ## Initialize nested dictionaries with the desired structure to accomodate all model output across all years and seasons, then read all data and calculate multi-year averages as needed (default is to return original cubes)
    ###############################################################################################################################################################################
    AOD380_all_models_seasons= dictionary_initialization(suite_ids,model_years,season_list) ## function to return empty nested dictionary with 3 levels of names
    AOD1020_all_models_seasons= dictionary_initialization(suite_ids,model_years,season_list)
    AOD380_all_models_seasons,AOD1020_all_models_seasons= get_all_AOD_model_data(AOD380_all_models_seasons,AOD1020_all_models_seasons,model_paths,month_list,model_years,suite_ids,model_version,namelist_outputs,target_cube, mode_setups) ## allocate model data
    AOD380_all_models_seasons_averaged_years= average_model_years(suite_ids,l_average_model_years,model_years,season_list,AOD380_all_models_seasons,'odtotal_380nm') ## average model data across years if user specified l_average_model_years
    AOD1020_all_models_seasons_averaged_years= average_model_years(suite_ids,l_average_model_years,model_years,season_list,AOD1020_all_models_seasons,'odtotal_1020nm')
    ## Calculating metrics used for calculation colorbar limits - will be consistent across set of figures (models, years, seasons)
    ## distinct metrics for seasons and months for AOD 380 and 1020
    minimum_median_season_AOD380, minimum_median_month_AOD380 = minimum_median_season_month_values_from_nested_dictionary(AOD380_all_models_seasons_averaged_years, season_list)
    minimum_median_season_AOD1020, minimum_median_month_AOD1020 = minimum_median_season_month_values_from_nested_dictionary(AOD1020_all_models_seasons_averaged_years, season_list)
    ## Specify unique min/max metrics for seasons and months - uses 99th percentile for variable if extreme_variable_values_expected==1
    colorbar_ticks_season_AOD380,colorbar_ticks_month_AOD380,cmap_season_AOD380,cmap_month_AOD380 = get_colorbar_ticks_seasons_months(AOD380_all_models_seasons_averaged_years,minimum_median_season_AOD380, minimum_median_month_AOD380,extreme_variable_values_expected,0) ## 0 for alternative map choice
    colorbar_ticks_season_AOD1020,colorbar_ticks_month_AOD1020,cmap_season_AOD1020,cmap_month_AOD1020 = get_colorbar_ticks_seasons_months(AOD1020_all_models_seasons_averaged_years,minimum_median_season_AOD1020, minimum_median_month_AOD1020,extreme_variable_values_expected,0)
    suite_id_to_free_or_nudged_mapping = dict(zip(suite_ids, free_or_nudged))
    #####################################################################################
    ## Read observation data - only seasons and key months are retained after averaging
    ## -- stored in pandas dataframes, one for each key AOD wavelength
    #####################################################################################
    if comparison_type!='model_model': ## skip if only performing model_to_model comparisons
        plot_dir= root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/' #obs_'+obs_file_str+'_vs_models_'+model_file_str+'/'
        if not os.path.exists(plot_dir):
            make_path(plot_dir) ## only tries to make path  -- passes if exception raised due to prior, otherwise makes as needed
        obs_data_directory = github_root_path+'/aerosol_evaluation_toolkit/observation_data/aeronet/AOD/'+obs_type+'/' ## processed (model ready) data from AeroNet database  - spans multiple years according to namelist object 'observation_years'
        ######################################################################
        ## Compile data into merged lists that align with month_season values
        obs_month_merged_list_380,obs_station_merged_list_380,obs_value_merged_list_380,obs_year_merged_list_380,obs_ilat_merged_list_380,obs_ilon_merged_list_380,obs_ilev_merged_list_380=obs_station_data_compilation('AOD380nm_','_AERONET.nc',observation_years,obs_data_directory,var_cube_name,month_season_mapping)
        ## convert lists into a pandas dataframe
        observations_all_years_380 = {'name': obs_station_merged_list_380, 'year': obs_year_merged_list_380, 'month_season': obs_month_merged_list_380, 'ilat': obs_ilat_merged_list_380, 'ilon': obs_ilon_merged_list_380, 'ilev': obs_ilev_merged_list_380, 'value': obs_value_merged_list_380}
        df_observations_all_years_380= pd.DataFrame(observations_all_years_380)
        ########################################
        ## Repeat for 1020 nm observation dataframe
        obs_month_merged_list_1020,obs_station_merged_list_1020,obs_value_merged_list_1020,obs_year_merged_list_1020,obs_ilat_merged_list_1020,obs_ilon_merged_list_1020,obs_ilev_merged_list_1020=obs_station_data_compilation('AOD1020nm_','_AERONET.nc',observation_years,obs_data_directory,var_cube_name,month_season_mapping)
        observations_all_years_1020 = {'name': obs_station_merged_list_1020, 'year': obs_year_merged_list_1020, 'month_season': obs_month_merged_list_1020, 'ilat': obs_ilat_merged_list_1020, 'ilon': obs_ilon_merged_list_1020, 'ilev': obs_ilev_merged_list_1020, 'value': obs_value_merged_list_1020}
        df_observations_all_years_1020= pd.DataFrame(observations_all_years_1020)
        df_unique_and_averaged_observations_all_years_380=average_obs_w_proportion(df_observations_all_years_380,nobs_years)
        df_unique_and_averaged_observations_all_years_1020=average_obs_w_proportion(df_observations_all_years_1020,nobs_years)
        #####################################################################
        ## Calculate SNMB and other error metrics for model-obs comparison
        ## SNMB - positive implies model overestimates 
        ## symmetric (b/w obs and model to avoid near-zero aplification)
        ## (normalization equalizes differences in low/high obs value comparisons) - bounded -200 to 200
        ## RMSE - large error effects amplified by squaring
        ## Pearson correflation coefficient - strength of linear relationship b/w obs and model
        #####################################################################
        #print(f'Order processed may not match shared order of month_season_mapping and dictionary levels, which is fine. SNMB values will be stored in correct dictionary level')
        SNMB_380,RMSE_380,pearson_380= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_380,AOD380_all_models_seasons_averaged_years)
        SNMB_1020,RMSE_1020,pearson_1020= calculate_station_error_metrics_all_models(df_unique_and_averaged_observations_all_years_1020,AOD1020_all_models_seasons_averaged_years)
        ###################################################################################
        ## Create 3x2 figures
        ## seasons (4 figures)
        ## specific months (2 figures)
        ## Each figure shows either a) actual values with observations overlaid (for full map)
        ##                                          b) bias with proportion of years used
        ######################################################################################
        ## AOD 380 nm observation subset list - identical for all model, year combinations, so external to plot loop
        obs_subset_380_1=df_unique_and_averaged_observations_all_years_380[df_unique_and_averaged_observations_all_years_380['month_season']=='Dec-Feb']
        obs_subset_380_2=df_unique_and_averaged_observations_all_years_380[df_unique_and_averaged_observations_all_years_380['month_season']=='Mar-May']
        obs_subset_380_3=df_unique_and_averaged_observations_all_years_380[df_unique_and_averaged_observations_all_years_380['month_season']=='Jun-Aug']
        obs_subset_380_4=df_unique_and_averaged_observations_all_years_380[df_unique_and_averaged_observations_all_years_380['month_season']=='Sep-Nov']
        obs_subset_380_5=df_unique_and_averaged_observations_all_years_380[df_unique_and_averaged_observations_all_years_380['month_season']=='Mar']
        obs_subset_380_6=df_unique_and_averaged_observations_all_years_380[df_unique_and_averaged_observations_all_years_380['month_season']=='Jul']
        obs_subsets_380=[obs_subset_380_1,obs_subset_380_2,obs_subset_380_3,obs_subset_380_4,obs_subset_380_5,obs_subset_380_6]
        obs_ilat_list_380_1= obs_subset_380_1['ilat'].astype(int).tolist()
        obs_ilon_list_380_1= obs_subset_380_1['ilon'].astype(int).tolist()
        obs_ilat_list_380_2= obs_subset_380_2['ilat'].astype(int).tolist()
        obs_ilon_list_380_2= obs_subset_380_2['ilon'].astype(int).tolist()
        obs_ilat_list_380_3= obs_subset_380_3['ilat'].astype(int).tolist()
        obs_ilon_list_380_3= obs_subset_380_3['ilon'].astype(int).tolist()
        obs_ilat_list_380_4= obs_subset_380_4['ilat'].astype(int).tolist()
        obs_ilon_list_380_4= obs_subset_380_4['ilon'].astype(int).tolist()
        obs_ilat_list_380_5= obs_subset_380_5['ilat'].astype(int).tolist()
        obs_ilon_list_380_5= obs_subset_380_5['ilon'].astype(int).tolist()
        obs_ilat_list_380_6= obs_subset_380_6['ilat'].astype(int).tolist()
        obs_ilon_list_380_6= obs_subset_380_6['ilon'].astype(int).tolist()
        obs_ilat_list_380=[obs_ilat_list_380_1,obs_ilat_list_380_2,obs_ilat_list_380_3,obs_ilat_list_380_4,obs_ilat_list_380_5,obs_ilat_list_380_6]
        obs_ilon_list_380=[obs_ilon_list_380_1,obs_ilon_list_380_2,obs_ilon_list_380_3,obs_ilon_list_380_4,obs_ilon_list_380_5,obs_ilon_list_380_6]
        #######################################################################################
        ## AOD 1020 nm observation subset list - identical for all model, year combinations, so external to plot loop
        obs_subset_1020_1=df_unique_and_averaged_observations_all_years_1020[df_unique_and_averaged_observations_all_years_1020['month_season']=='Dec-Feb']
        obs_subset_1020_2=df_unique_and_averaged_observations_all_years_1020[df_unique_and_averaged_observations_all_years_1020['month_season']=='Mar-May']
        obs_subset_1020_3=df_unique_and_averaged_observations_all_years_1020[df_unique_and_averaged_observations_all_years_1020['month_season']=='Jun-Aug']
        obs_subset_1020_4=df_unique_and_averaged_observations_all_years_1020[df_unique_and_averaged_observations_all_years_1020['month_season']=='Sep-Nov']
        obs_subset_1020_5=df_unique_and_averaged_observations_all_years_1020[df_unique_and_averaged_observations_all_years_1020['month_season']=='Mar']
        obs_subset_1020_6=df_unique_and_averaged_observations_all_years_1020[df_unique_and_averaged_observations_all_years_1020['month_season']=='Jul']
        obs_subsets_1020=[obs_subset_1020_1,obs_subset_1020_2,obs_subset_1020_3,obs_subset_1020_4,obs_subset_1020_5,obs_subset_1020_6]
        obs_ilat_list_1020_1= obs_subset_1020_1['ilat'].astype(int).tolist()
        obs_ilon_list_1020_1= obs_subset_1020_1['ilon'].astype(int).tolist()
        obs_ilat_list_1020_2= obs_subset_1020_2['ilat'].astype(int).tolist()
        obs_ilon_list_1020_2= obs_subset_1020_2['ilon'].astype(int).tolist()
        obs_ilat_list_1020_3= obs_subset_1020_3['ilat'].astype(int).tolist()
        obs_ilon_list_1020_3= obs_subset_1020_3['ilon'].astype(int).tolist()
        obs_ilat_list_1020_4= obs_subset_1020_4['ilat'].astype(int).tolist()
        obs_ilon_list_1020_4= obs_subset_1020_4['ilon'].astype(int).tolist()
        obs_ilat_list_1020_5= obs_subset_1020_5['ilat'].astype(int).tolist()
        obs_ilon_list_1020_5= obs_subset_1020_5['ilon'].astype(int).tolist()
        obs_ilat_list_1020_6= obs_subset_1020_6['ilat'].astype(int).tolist()
        obs_ilon_list_1020_6= obs_subset_1020_6['ilon'].astype(int).tolist()
        obs_ilat_list_1020=[obs_ilat_list_1020_1,obs_ilat_list_1020_2,obs_ilat_list_1020_3,obs_ilat_list_1020_4,obs_ilat_list_1020_5,obs_ilat_list_1020_6]
        obs_ilon_list_1020=[obs_ilon_list_1020_1,obs_ilon_list_1020_2,obs_ilon_list_1020_3,obs_ilon_list_1020_4,obs_ilon_list_1020_5,obs_ilon_list_1020_6]
        ## some plot adjustments
        l_reverse_lat_lon_shift=True
        ## specific settings for legend where proprtions of eyars are used
        legend_text_list=['All years','80% years','60% years','40% years','20% years']
        legend_marker_list=['o','_','|','+','x']
        value_to_marker_mapping = {100: 'o', 80: '_', 60: '|', 40: '+', 20: 'x'}
        ## start pdf of multiple figures
        filename_out= plot_dir+'AOD_AERONET_obs_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        ################################################################################
        ## Loop over model nested dictionary levels, get model data, and map with observations overlaid
        ################################################################################
        for model,year_dictionaries in AOD380_all_models_seasons_averaged_years.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(AOD380_all_models_seasons_averaged_years,SNMB_380,RMSE_380,pearson_380,'AOD 380 nm ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_380,obs_ilon_list_380,obs_subsets_380,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model]) ## lists of data cubes and sub-figure titles for plotting routine
                ##############################################
                ## Plot map of model values with observations overlaid
                ##############################################
                levels1= levels2 = levels3 = levels4 = colorbar_ticks_season_AOD380 ## chaining assignments
                levels5 = levels6 = colorbar_ticks_month_AOD380
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap_season_AOD380
                cmap5 = cmap6 = cmap_month_AOD380
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp) ## Function automates increment of dp's until no repetition, or reaches 3 dp (max size available)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_380,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)  ## only obs_subsets specifically 380 nm as defined outside loop, other lists defined within; 1 for l_float
                else:
                    plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets_380,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)  ## only obs_subsets specifically 380 nm as defined outside loop, other lists defined within; 1 for l_float
                #####################################################################################
                ## plot map of biases in AOD 380 nm -- proportion of model years spanned by observations overlaid
                ## needs ilat, ilon and diff lists, as well as obs_marker_overlay_list 
                ## -- obs_diff_list and obs_marker_list compiled above in make_model_lists_w_obs_diffs 
                ##
                ## Requires definition of colorbar ticks for model-obs differences, but related to obs_diff_list so within loop!
                #####################################################################################
                min_obs_diff_AOD380=1e9
                max_obs_diff_AOD380=-1e9
                for imonth in np.arange(len(obs_diff_list)):  ## shared colorbars across all months here
                    ## some months contain no obs, so empty obs_diff_list
                    if len(obs_diff_list[imonth])==0 :
                        min_local_AOD380 = 1e9
                        max_local_AOD380 = -1e9
                    else:
                        min_local_AOD380=np.min(obs_diff_list[imonth])
                        max_local_AOD380=np.max(obs_diff_list[imonth])
                    if min_local_AOD380<min_obs_diff_AOD380:
                        min_obs_diff_AOD380=min_local_AOD380
                    if max_local_AOD380>max_obs_diff_AOD380:
                        max_obs_diff_AOD380=max_local_AOD380
                if min_obs_diff_AOD380>0 or max_obs_diff_AOD380<0:
                    colorbar_ticks_obs_difference_AOD380,cmap_obs_difference_AOD380= get_cbar_limits(min_obs_diff_AOD380,max_obs_diff_AOD380,assign_power_unidirectional(1),0,8,extreme_value_for_diffs) ## power==1 as appropriate for bias figures, 8 levels, returned as 8 
                else:
                    colorbar_ticks_obs_difference_AOD380,cmap_obs_difference_AOD380= get_cbar_limits(min_obs_diff_AOD380,max_obs_diff_AOD380,assign_power_divergent(1,np.abs(min_obs_diff_AOD380),np.abs(max_obs_diff_AOD380)),0,7,extreme_value_for_diffs) ## 7 ticks returned as 13 w/ 0 centre, 0 extreme
                levels1 = levels2 = levels3 = levels4=levels5=levels6= colorbar_ticks_obs_difference_AOD380
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_obs_difference_AOD380
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                title_list[6]='AOD 380 nm bias  ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')' ## replacing overarching figure supertitle
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_380,obs_ilon_list_380,obs_diff_list,obs_marker_list,title_list,levels_list,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val,1)
                else:
                    plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list_380,obs_ilon_list_380,obs_diff_list,obs_marker_list,title_list,levels_list,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val,1)
        ################################################
        ## repeat all figures w/ AOD 1020 nm (same file)
        ################################################
        for model,year_dictionaries in AOD1020_all_models_seasons_averaged_years.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(AOD1020_all_models_seasons_averaged_years,SNMB_1020,RMSE_1020,pearson_1020,'AOD 1020 nm  ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')',model,year,obs_ilat_list_1020,obs_ilon_list_1020,obs_subsets_1020,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model]) ## lists of data cubes and sub-figure titles for plotting routine
                ######################################
                ## AOD1020 map with observation overlay
                ######################################
                levels1= levels2 = levels3 = levels4 = colorbar_ticks_season_AOD1020 ## chaining assignments to values calculated outside model loop
                levels5 = levels6 = colorbar_ticks_month_AOD1020
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap_season_AOD1020
                cmap5 = cmap6 = cmap_month_AOD1020
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_1020,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)
                else:
                    plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets_1020,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)
                ##################################
                ## AOD model-observation differences
                ## cbar limits calculated within loop
                ##################################
                min_obs_diff_AOD1020=1e9
                max_obs_diff_AOD1020=-1e9
                for imonth in np.arange(len(obs_diff_list)):
                    ## some months contain no obs, so empty obs_diff_list
                    if len(obs_diff_list[imonth])==0 :
                        min_local_AOD1020 = 1e9
                        max_local_AOD1020 = -1e9
                    else:
                        min_local_AOD1020=np.min(obs_diff_list[imonth])
                        max_local_AOD1020=np.max(obs_diff_list[imonth])
                    if min_local_AOD1020<min_obs_diff_AOD1020:
                        min_obs_diff_AOD1020=min_local_AOD1020
                    if max_local_AOD1020>max_obs_diff_AOD1020:
                        max_obs_diff_AOD1020=max_local_AOD1020
                if min_obs_diff_AOD1020>0 or max_obs_diff_AOD1020<0:
                    colorbar_ticks_obs_difference_AOD1020,cmap_obs_difference_AOD1020= get_cbar_limits(min_obs_diff_AOD1020,max_obs_diff_AOD1020,assign_power_unidirectional(1),0,8,extreme_value_for_diffs) ## power==1, no alternative cbar, 8 levels returned as 8 or 7
                else:
                    colorbar_ticks_obs_difference_AOD1020,cmap_obs_difference_AOD1020= get_cbar_limits(min_obs_diff_AOD1020,max_obs_diff_AOD1020,assign_power_divergent(1,np.abs(min_obs_diff_AOD1020),np.abs(max_obs_diff_AOD1020)),0,9,extreme_value_for_diffs) 
                levels1 = levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_obs_difference_AOD1020
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_diff
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                title_list[6]='AOD 1020 nm  ('+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+')'
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_1020,obs_ilon_list_1020,obs_diff_list,obs_marker_list,title_list,levels_list,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val,1)
                else:
                    plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list_1020,obs_ilon_list_1020,obs_diff_list,obs_marker_list,title_list,levels_list,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val,1)
        pdf.close()
    ###################################################
    ## model - vs - model maps where requested
    ## Enforce averaging across model years!
    ## need to calculate and show average absolute difference 
    ## between model pairs
    ## used itertools.combinations to efficiently handle model pairs
    ###################################################
    extreme_variable_differences_expected=0 ## This may change b/w variables, but for AOD expectation is 0
    if comparison_type!='model_obs' and nmodels>1: ## skip if no interest in model-to-model comparisons
        plot_dir= root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/'#+model_file_str+'/'
        if not os.path.exists(plot_dir):
            make_path(plot_dir)
        ## Enforce model average across years
        l_average_model_years_enforced=[True for _ in l_average_model_years]
        AOD380_all_models_seasons_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,season_list,AOD380_all_models_seasons,'odtotal_380nm')
        AOD1020_all_models_seasons_forced_averaged_years= average_model_years(suite_ids,l_average_model_years_enforced,model_years,season_list,AOD1020_all_models_seasons,'odtotal_1020nm')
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
        #####################################################################
        ## Create a nested dictionaries for pairs of models
        ## so highest level is the name pair combination
        ## model pair nested dictionary structure otherwise identical to single-model versions
        #####################################################################
        ## bind pairs of models (any model dictionary will do, as only using first level)
        model_pairs = itertools.combinations(AOD380_all_models_seasons_forced_averaged_years.keys(), 2)  ## NOTE, iteration tools are exhausted after single use, so need to be remade each time
        model_pair_absolute_differences_AOD380= {}
        for model1, model2 in model_pairs:
            model_pair_absolute_differences_AOD380[(model1,model2)]= {}
            model1_data= AOD380_all_models_seasons_forced_averaged_years[model1]
            model2_data= AOD380_all_models_seasons_forced_averaged_years[model2]
            for year1, seasons_model1 in model1_data.items(): ## year strings for models may already be multi-year
                for year2, seasons_model2 in model2_data.items():
                    year_pair=f"{year1}_vs_{year2}"
                    if year_pair not in model_pair_absolute_differences_AOD380[(model1,model2)]:
                        model_pair_absolute_differences_AOD380[(model1,model2)][year_pair]= {}
                    for season in season_list:
                        cube_model1= seasons_model1[season]
                        cube_model2= seasons_model2[season]
                        absolute_difference_cube= np.abs(cube_model1.data - cube_model2.data)
                        weighted_difference= np.sum(absolute_difference_cube*weights_rescaled)/(nlat*nlon)
                        if season not in model_pair_absolute_differences_AOD380[(model1,model2)][year_pair]:
                            model_pair_absolute_differences_AOD380[(model1,model2)][year_pair][season] = []
                        model_pair_absolute_differences_AOD380[(model1,model2)][year_pair][season].append(weighted_difference)
        ##########################################################
        ## Repeat for model absolute difference calculations for AOD 1020 nm
        ##########################################################
        model_pairs = itertools.combinations(AOD1020_all_models_seasons_forced_averaged_years.keys(), 2)
        model_pair_absolute_differences_AOD1020= {}
        for model1, model2 in model_pairs:
            model_pair_absolute_differences_AOD1020[(model1,model2)]= {}
            model1_data= AOD1020_all_models_seasons_forced_averaged_years[model1]
            model2_data= AOD1020_all_models_seasons_forced_averaged_years[model2]
            for year1, seasons_model1 in model1_data.items():
                for year2, seasons_model2 in model2_data.items():
                    year_pair=f"{year1}_vs_{year2}"
                    if year_pair not in model_pair_absolute_differences_AOD1020[(model1,model2)]:
                        model_pair_absolute_differences_AOD1020[(model1,model2)][year_pair]= {}
                    for season in season_list:
                        cube_model1= seasons_model1[season]
                        cube_model2= seasons_model2[season]
                        absolute_difference_cube= np.abs(cube_model1.data - cube_model2.data)
                        weighted_difference= np.sum(absolute_difference_cube*weights_rescaled)/(nlat*nlon)
                        if season not in model_pair_absolute_differences_AOD1020[(model1,model2)][year_pair]:
                            model_pair_absolute_differences_AOD1020[(model1,model2)][year_pair][season] = []
                        model_pair_absolute_differences_AOD1020[(model1,model2)][year_pair][season].append(weighted_difference)
        ## Another dictionary for including key terms in titles of model pairs figures
        free_nudged_pairs={}
        models=list(AOD380_all_models_seasons_forced_averaged_years.keys()) ## any nested dictionary will do. Only used for model indexing (idx1, idx2) to access corresponding nested dictionary levels
        model_pairs = itertools.combinations(AOD380_all_models_seasons_forced_averaged_years.keys(), 2)
        for model1, model2 in model_pairs:
            idx1, idx2 = models.index(model1), models.index(model2)
            combined_string= f"{free_or_nudged[idx1]}_vs_{free_or_nudged[idx2]}"
            free_nudged_pairs[(model1,model2)]=combined_string
        model_pairs = itertools.combinations(AOD380_all_models_seasons_forced_averaged_years.keys(), 2) 
        ## empty dictionaries to contain nested elements
        model_pair_actual_differences_AOD380= {}
        model_pair_proportional_differences_AOD380= {}
        ###################################################################
        ## Calculate model pair actual differences and proportional differences
        ## and store in nested dictionaries - also calculate minimum medians for colorbars
        ###################################################################
        ## AOD380
        minimum_median_for_actual_difference_AOD380=1e9
        minimum_median_for_proportional_difference_AOD380= 1e9
        for model1, model2 in model_pairs:
            model_pair_actual_differences_AOD380[(model1, model2)] = {}
            model_pair_proportional_differences_AOD380[(model1, model2)] = {}
            model1_data = AOD380_all_models_seasons_forced_averaged_years[model1]
            model2_data = AOD380_all_models_seasons_forced_averaged_years[model2]
            for year1, seasons_model1 in model1_data.items():
                for year2, seasons_model2 in model2_data.items():
                    year_pair=f"{year1}_vs_{year2}"
                    if year_pair not in model_pair_actual_differences_AOD380[(model1,model2)]:
                        model_pair_actual_differences_AOD380[(model1, model2)][year_pair] = {}
                    if year_pair not in model_pair_proportional_differences_AOD380[(model1,model2)]:
                        model_pair_proportional_differences_AOD380[(model1, model2)][year_pair] = {}
                    for season in season_list:
                        # Extract cubes for the season
                        cube_model1 = seasons_model1[season]
                        cube_model2 = seasons_model2[season]
                        # Compute the difference
                        actual_difference_cube = cube_model1 - cube_model2
                        proportional_difference_cube = actual_difference_cube / cube_model1 *100  # percentage
                        if np.median(np.abs(actual_difference_cube.data))<=minimum_median_for_actual_difference_AOD380:
                            minimum_median_for_actual_difference_AOD380= np.median(np.abs(actual_difference_cube.data))
                            print(f"new minimum for actual difference median: {minimum_median_for_actual_difference_AOD380}")
                        if np.median(np.abs(proportional_difference_cube.data))<=minimum_median_for_proportional_difference_AOD380:
                            minimum_median_for_proportional_difference_AOD380= np.median(np.abs(proportional_difference_cube.data))
                            print(f"new minimum for proportional difference median: {minimum_median_for_proportional_difference_AOD380}")
                        # Store the cubes in the nested dictionary at deepest level
                        model_pair_actual_differences_AOD380[(model1, model2)][year_pair][season] = actual_difference_cube
                        model_pair_proportional_differences_AOD380[(model1, model2)][year_pair][season] = proportional_difference_cube
        #################
        ##  AOD 1020 nm 
        model_pairs = itertools.combinations(AOD1020_all_models_seasons_forced_averaged_years.keys(), 2)
        model_pair_actual_differences_AOD1020= {}
        model_pair_proportional_differences_AOD1020= {}
        minimum_median_for_actual_difference_AOD1020=1e9
        minimum_median_for_proportional_difference_AOD1020=1e9
        for model1, model2 in model_pairs:
            model_pair_actual_differences_AOD1020[(model1, model2)] = {}
            model_pair_proportional_differences_AOD1020[(model1, model2)] = {}
            model1_data = AOD1020_all_models_seasons_forced_averaged_years[model1]
            model2_data = AOD1020_all_models_seasons_forced_averaged_years[model2]
            for year1, seasons_model1 in model1_data.items():
                for year2, seasons_model2 in model2_data.items():
                    year_pair=f"{year1}_vs_{year2}"
                    if year_pair not in model_pair_actual_differences_AOD1020[(model1,model2)]:
                        model_pair_actual_differences_AOD1020[(model1, model2)][year_pair] = {}
                    if year_pair not in model_pair_proportional_differences_AOD1020[(model1,model2)]:
                        model_pair_proportional_differences_AOD1020[(model1, model2)][year_pair] = {}
                    for season in season_list:
                        # Extract cubes for the season
                        cube_model1 = seasons_model1[season]
                        cube_model2 = seasons_model2[season]
                        # Compute the difference
                        actual_difference_cube = cube_model1 - cube_model2
                        proportional_difference_cube = actual_difference_cube / cube_model1 *100  # percentage
                        if np.median(np.abs(actual_difference_cube.data))<=minimum_median_for_actual_difference_AOD1020:
                            minimum_median_for_actual_difference_AOD1020= np.median(np.abs(actual_difference_cube.data))
                            print(f"new minimum for actual difference median: {minimum_median_for_actual_difference_AOD1020}")
                        if np.median(np.abs(proportional_difference_cube.data))<=minimum_median_for_proportional_difference_AOD1020:
                            minimum_median_for_proportional_difference_AOD1020= np.median(np.abs(proportional_difference_cube.data))
                            print(f"new minimum for proportional difference median: {minimum_median_for_proportional_difference_AOD1020}")
                        # Store the cubes in the nested dictionary at deepest level
                        model_pair_actual_differences_AOD1020[(model1, model2)][year_pair][season] = actual_difference_cube
                        model_pair_proportional_differences_AOD1020[(model1, model2)][year_pair][season] = proportional_difference_cube
        ####################################################################
        ## At this stage, we have nested dictionaries of model pairs
        ## model_pair_absolute_differences_AOD380/1020 (single values)
        ## model_pair_actual_differences_AOD380/1020 (cubes)
        ## model_pair_proportional_differences_AOD380/1020 (cubes)
        ## have the same structure, except at deepest level, so can be readily accessed
        ####################################################################
        ##
        ##################################################################################################
        ## Automate calculation of colorbar levels, using power to rescale as appropriate according to
        ## a) ratio of absolute median to range AND for 2D (divergent) colorbars b) relative size of negative min and positive max
        ##################################################################################################
        min_actual_difference_AOD380,max_actual_difference_AOD380= get_min_max_from_nested_dictionary(model_pair_actual_differences_AOD380,0)
        min_actual_difference_AOD1020,max_actual_difference_AOD1020= get_min_max_from_nested_dictionary(model_pair_actual_differences_AOD1020,0)
        range_actual_difference_AOD380= max_actual_difference_AOD380 - min_actual_difference_AOD380
        range_actual_difference_AOD1020= max_actual_difference_AOD1020 - min_actual_difference_AOD1020
        min_proportional_difference_AOD380,max_proportional_difference_AOD380= get_min_max_from_nested_dictionary(model_pair_proportional_differences_AOD380,0)
        min_proportional_difference_AOD1020,max_proportional_difference_AOD1020= get_min_max_from_nested_dictionary(model_pair_proportional_differences_AOD1020,0)
        range_proportional_difference_AOD380= max_proportional_difference_AOD380 - min_proportional_difference_AOD380
        range_proportional_difference_AOD1020= max_proportional_difference_AOD1020 - min_proportional_difference_AOD1020
        ratio_actual_difference_median_to_range_AOD380= minimum_median_for_actual_difference_AOD380 / range_actual_difference_AOD380 *100
        ratio_actual_difference_median_to_range_AOD1020= minimum_median_for_actual_difference_AOD1020 / range_actual_difference_AOD1020 *100
        ratio_proportional_difference_median_to_range_AOD380= minimum_median_for_proportional_difference_AOD380 / range_proportional_difference_AOD380 *100
        ratio_proportional_difference_median_to_range_AOD1020= minimum_median_for_proportional_difference_AOD1020 / range_proportional_difference_AOD1020 *100
        ## assign power values, and calculate colorbar ticks accordingly. cmap will be unidirectional or divergent depending on values to be plotted
        ## AOD 380 nm actual differences
        if min_actual_difference_AOD380 > 0 or max_actual_difference_AOD380 < 0: 
            colorbar_ticks_actual_difference_AOD380,cmap_actual_diff_AOD380= get_cbar_limits(min_actual_difference_AOD380,max_actual_difference_AOD380,assign_power_unidirectional(ratio_actual_difference_median_to_range_AOD380),0,6,extreme_variable_differences_expected)
        else:
            colorbar_ticks_actual_difference_AOD380,cmap_actual_diff_AOD380= get_cbar_limits(min_actual_difference_AOD380,max_actual_difference_AOD380,assign_power_divergent(ratio_actual_difference_median_to_range_AOD380,np.abs(min_actual_difference_AOD380),np.abs(max_actual_difference_AOD380)),0,6,extreme_variable_differences_expected)
        ## AOD 1020 actual
        if min_actual_difference_AOD1020 > 0 or max_actual_difference_AOD1020 < 0:
            colorbar_ticks_actual_difference_AOD1020,cmap_actual_diff_AOD1020= get_cbar_limits(min_actual_difference_AOD1020,max_actual_difference_AOD1020,assign_power_unidirectional(ratio_actual_difference_median_to_range_AOD1020),0,6,extreme_variable_differences_expected)
        else:
            colorbar_ticks_actual_difference_AOD1020,cmap_actual_diff_AOD1020= get_cbar_limits(min_actual_difference_AOD1020,max_actual_difference_AOD1020,assign_power_divergent(ratio_actual_difference_median_to_range_AOD1020,np.abs(min_actual_difference_AOD1020),np.abs(max_actual_difference_AOD1020)),0,6,extreme_variable_differences_expected)
        ## 380 proportional
        if min_proportional_difference_AOD380 > 0 or max_proportional_difference_AOD380 < 0:
            colorbar_ticks_proportional_difference_AOD380,cmap_proportional_diff_AOD380= get_cbar_limits(min_proportional_difference_AOD380,max_proportional_difference_AOD380,assign_power_unidirectional(ratio_proportional_difference_median_to_range_AOD380),1,6,extreme_variable_differences_expected)
        else:
            colorbar_ticks_proportional_difference_AOD380,cmap_proportional_diff_AOD380= get_cbar_limits(min_proportional_difference_AOD380,max_proportional_difference_AOD380,assign_power_divergent(ratio_proportional_difference_median_to_range_AOD380,np.abs(min_proportional_difference_AOD380),np.abs(max_proportional_difference_AOD380)),1,6,extreme_variable_differences_expected)
        ## 1020 proportional
        if min_proportional_difference_AOD1020 > 0 or max_proportional_difference_AOD1020 < 0:
            colorbar_ticks_proportional_difference_AOD1020,cmap_proportional_diff_AOD1020= get_cbar_limits(min_proportional_difference_AOD1020,max_proportional_difference_AOD1020,assign_power_unidirectional(ratio_proportional_difference_median_to_range_AOD1020),1,6,extreme_variable_differences_expected)
        else:
            colorbar_ticks_proportional_difference_AOD1020,cmap_proportional_diff_AOD1020= get_cbar_limits(min_proportional_difference_AOD1020,max_proportional_difference_AOD1020,assign_power_divergent(ratio_proportional_difference_median_to_range_AOD1020,np.abs(min_proportional_difference_AOD1020),np.abs(max_proportional_difference_AOD1020)),1,6,extreme_variable_differences_expected)
        ###################################
        ## Plotting begins, all figures in shared pdf
        ###################################
        filename_out= plot_dir+'AOD_380_and_1020nm_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed, as will be recreated')
        pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
        ## AOD 380 nm actual differences
        for model,year_dictionaries in model_pair_actual_differences_AOD380.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ##################################
                ## make lists of lists for routine plotting
                ##################################
                cube_list, title_list= make_model_difference_lists(model_pair_actual_differences_AOD380,model_pair_absolute_differences_AOD380,3, f"AOD 380 nm ({model[0]} - {model[1]} {free_nudged_pairs[model]})",model, year,'abs.')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_AOD380
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_diff_AOD380
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val,1)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)  
        ## AOD 380 nm proportional differences
        for model,year_dictionaries in model_pair_actual_differences_AOD380.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_difference_lists(model_pair_proportional_differences_AOD380,model_pair_absolute_differences_AOD380,3, f"AOD 380 nm ({model[0]} - {model[1]} / {model[0]} {free_nudged_pairs[model]})",model, year,'abs.')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_AOD380
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_diff_AOD380
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val,1)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)  
        ## AOD 1020 nm actual differences
        for model,year_dictionaries in model_pair_actual_differences_AOD1020.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_difference_lists(model_pair_actual_differences_AOD1020,model_pair_absolute_differences_AOD1020,3, f"AOD 1020 nm ({model[0]} - {model[1]} {free_nudged_pairs[model]})",model, year,'abs.')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_AOD1020
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_diff_AOD1020
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = var_units
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val,1)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1)  
        ## AOD 1020 nm proportional differences
        for model,year_dictionaries in model_pair_actual_differences_AOD1020.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list= make_model_difference_lists(model_pair_proportional_differences_AOD1020,model_pair_absolute_differences_AOD1020,3, f"AOD 1020 nm ({model[0]} - {model[1]} / {model[0]} {free_nudged_pairs[model]})",model, year,'abs.')
                levels1= levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_AOD1020
                levels_list=[levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1= cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_diff_AOD1020
                cmap_list=[cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list=[cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format_season
                l_sci_format5 = l_sci_format6 = l_sci_format_month
                l_sci_format_list=[l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift=True
                float_dp_list=automate_rounding(levels_list,suggested_AOD_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val,1) 
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,1) 
        pdf.close()







    

#####################################
## AOD-specific functions needed by main
#####################################


## function to read each year of model data and calculate seasonal means. Averaging happens elsewhere if l_average_model_years -- AOD specific

def get_all_AOD_model_data(AOD380_all_models_seasons,AOD1020_all_models_seasons,model_paths,month_list,model_years,suite_ids,model_version,namelist_outputs,target_cube, mode_setups):
    '''
    AOD*_all_models_seasons are nested dictionaries with keys representing suite-id (model), year (indiviedual years) and season (specific to variable, each season and 2 key months)
    Use 'ukl' to locate model files with specific stash identifier (in soft, symbolic link name)
    mode_setups is a list of indices indicating which i_mode_setup used for each suite_id
    '''
    for imodel,model_path in enumerate(model_paths):
        model_years_local=model_years[imodel]
        suite_id=suite_ids[imodel]
        model_version_text=model_version[imodel]
        mode_setup=mode_setups[imodel]
        for imodel_year, model_year in enumerate(model_years_local):  ## Read model data for EACH YEAR (or single year) for EACH MODEL
            ## create a cubelist for all months, take subsets, merge and collapse into mean values for chosen wavelenths
            total_cube_list= CubeList() ## an empty cubelist for all 12 months of data, neeed for seasonal means
            for imonth,month in enumerate(month_list):
                filepath_model_month = model_path +'/'+model_year+'/'+model_year+month+'/'  ## Atomic-MASS extraction, with soft, symbolic links
                # above assumes 'mass' source for model data extraction
                if mode_setup!='8' and mode_setup!='11' and mode_setup!='12': 
                    dust_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i285'))
                    if isinstance(dust_cube, iris.cube.CubeList):
                       dust_cube = dust_cube[0]
                    aitsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i300'))
                    if isinstance(aitsol_cube, iris.cube.CubeList):
                        aitsol_cube = aitsol_cube[0]
                    accsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i301'))
                    if isinstance(accsol_cube, iris.cube.CubeList):
                        accsol_cube = accsol_cube[0]
                    corsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i302'))
                    if isinstance(corsol_cube, iris.cube.CubeList):
                        corsol_cube = corsol_cube[0]
                    aitins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i303'))
                    if isinstance(aitins_cube, iris.cube.CubeList):
                        aitins_cube = aitins_cube[0]
                    ## total all aod cubes, across all wavelengths, lats, lons
                    total_cube=iris.analysis.maths.add(dust_cube,aitsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,accsol_cube)    
                    total_cube=iris.analysis.maths.add(total_cube,corsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,aitins_cube)
                elif mode_setup!='8':
                    aitsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i300'))
                    if isinstance(aitsol_cube, iris.cube.CubeList):
                        aitsol_cube = aitsol_cube[0]
                    accsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i301'))
                    if isinstance(accsol_cube, iris.cube.CubeList):
                        accsol_cube = accsol_cube[0]
                    corsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i302'))
                    if isinstance(corsol_cube, iris.cube.CubeList):
                        corsol_cube = corsol_cube[0]
                    aitins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i303'))
                    if isinstance(aitins_cube, iris.cube.CubeList):
                        aitins_cube = aitins_cube[0]
                    accins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i304'))
                    if isinstance(accins_cube, iris.cube.CubeList):
                        accins_cube = accins_cube[0]
                    corins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i305'))
                    if isinstance(corins_cube, iris.cube.CubeList):
                        corins_cube = corins_cube[0]
                    ## total all aod cubes, across all wavelengths, lats, lons
                    total_cube=iris.analysis.maths.add(aitsol_cube, accsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,corsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,aitins_cube)
                    total_cube=iris.analysis.maths.add(total_cube,accins_cube)
                elif mode_setup!='11':
                    aitsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i300'))
                    if isinstance(aitsol_cube, iris.cube.CubeList):
                        aitsol_cube = aitsol_cube[0]
                    accsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i301'))
                    if isinstance(accsol_cube, iris.cube.CubeList):
                        accsol_cube = accsol_cube[0]
                    corsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i302'))
                    if isinstance(corsol_cube, iris.cube.CubeList):
                        corsol_cube = corsol_cube[0]
                    accins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i304'))
                    if isinstance(accins_cube, iris.cube.CubeList):
                        accins_cube = accins_cube[0]
                    corins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i305'))
                    if isinstance(corins_cube, iris.cube.CubeList):
                        corins_cube = corins_cube[0]
                    ## total all aod cubes, across all wavelengths, lats, lons
                    total_cube=iris.analysis.maths.add(aitsol_cube, accsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,corsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,accins_cube)
                    total_cube=iris.analysis.maths.add(total_cube,corins_cube)
                    total_cube=iris.analysis.maths.add(total_cube,corins_cube)
                else:  # mode_setup=='12'
                    aitsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i300'))
                    if isinstance(aitsol_cube, iris.cube.CubeList):
                        aitsol_cube = aitsol_cube[0]
                    accsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i301'))
                    if isinstance(accsol_cube, iris.cube.CubeList):
                        accsol_cube = accsol_cube[0]
                    corsol_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i302'))
                    if isinstance(corsol_cube, iris.cube.CubeList):
                        corsol_cube = corsol_cube[0]
                    accins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i304'))
                    if isinstance(accins_cube, iris.cube.CubeList):
                        accins_cube = accins_cube[0]
                    corins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i305'))
                    if isinstance(corins_cube, iris.cube.CubeList):
                        corins_cube = corins_cube[0]
                    supins_cube=iris.load(ukl.Obtain_name(filepath_model_month,'m01s02i306'))
                    if isinstance(supins_cube, iris.cube.CubeList):
                        supins_cube = supins_cube[0]
                    ## total all aod cubes, across all wavelengths, lats, lons
                    total_cube=iris.analysis.maths.add(aitsol_cube, accsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,corsol_cube)
                    total_cube=iris.analysis.maths.add(total_cube,accins_cube)
                    total_cube=iris.analysis.maths.add(total_cube,corins_cube)
                    total_cube=iris.analysis.maths.add(total_cube,supins_cube)
                if total_cube.shape != (144,192): ## regrid to N96
                    if target_cube.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
                        target_cube.coord('latitude').guess_bounds()
                    if target_cube.coord('longitude').bounds is None:
                        target_cube.coord('longitude').guess_bounds()
                    if total_cube.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
                        total_cube.coord('latitude').guess_bounds()
                    if total_cube.coord('longitude').bounds is None:
                        total_cube.coord('longitude').guess_bounds()
                    total_cube= total_cube.regrid(target_cube, iris.analysis.AreaWeighted())
                total_cube_list.append(total_cube)
            ## Seasonal subsets - outside of month loop
            ## DecJanFeb
            total_380nm_cube_seasonal_subset= CubeList([total_cube_list[0][0],total_cube_list[1][0],total_cube_list[11][0]])
            total_1020nm_cube_seasonal_subset= CubeList([total_cube_list[0][5],total_cube_list[1][5],total_cube_list[11][5]])
            ## Merge makes a single cube with additional dimension, later collapsed using mean
            merged_cube_total_380nm_seasonal_subet= total_380nm_cube_seasonal_subset.merge_cube()
            merged_cube_total_1020nm_seasonal_subet= total_1020nm_cube_seasonal_subset.merge_cube()
            AOD380_all_models_seasons[suite_id][model_year]['Dec-Feb']= merged_cube_total_380nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD1020_all_models_seasons[suite_id][model_year]['Dec-Feb']= merged_cube_total_1020nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD380_all_models_seasons[suite_id][model_year]['Dec-Feb'].rename('odtotal_380nm')
            AOD1020_all_models_seasons[suite_id][model_year]['Dec-Feb'].rename('odtotal_1020nm')
            ## MarAprMay
            total_380nm_cube_seasonal_subset= CubeList([total_cube_list[2][0],total_cube_list[3][0],total_cube_list[4][0]])
            total_1020nm_cube_seasonal_subset= CubeList([total_cube_list[2][5],total_cube_list[3][5],total_cube_list[4][5]])
            ## Merge makes a single cube with additional dimension, later collapsed using mean
            merged_cube_total_380nm_seasonal_subet= total_380nm_cube_seasonal_subset.merge_cube()
            merged_cube_total_1020nm_seasonal_subet= total_1020nm_cube_seasonal_subset.merge_cube()
            AOD380_all_models_seasons[suite_id][model_year]['Mar-May']= merged_cube_total_380nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD1020_all_models_seasons[suite_id][model_year]['Mar-May']= merged_cube_total_1020nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD380_all_models_seasons[suite_id][model_year]['Mar-May'].rename('odtotal_380nm')
            AOD1020_all_models_seasons[suite_id][model_year]['Mar-May'].rename('odtotal_1020nm')
            ## JunJulAug
            total_380nm_cube_seasonal_subset= CubeList([total_cube_list[5][0],total_cube_list[6][0],total_cube_list[7][0]])
            total_1020nm_cube_seasonal_subset= CubeList([total_cube_list[5][5],total_cube_list[6][5],total_cube_list[7][5]])
            ## Merge makes a single cube with additional dimension, later collapsed using mean
            merged_cube_total_380nm_seasonal_subet= total_380nm_cube_seasonal_subset.merge_cube()
            merged_cube_total_1020nm_seasonal_subet= total_1020nm_cube_seasonal_subset.merge_cube()
            AOD380_all_models_seasons[suite_id][model_year]['Jun-Aug']= merged_cube_total_380nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD1020_all_models_seasons[suite_id][model_year]['Jun-Aug']= merged_cube_total_1020nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD380_all_models_seasons[suite_id][model_year]['Jun-Aug'].rename('odtotal_380nm')
            AOD1020_all_models_seasons[suite_id][model_year]['Jun-Aug'].rename('odtotal_1020nm')
            ## SepOctNov
            total_380nm_cube_seasonal_subset= CubeList([total_cube_list[8][0],total_cube_list[9][0],total_cube_list[10][0]])
            total_1020nm_cube_seasonal_subset= CubeList([total_cube_list[8][5],total_cube_list[9][5],total_cube_list[10][5]])
            ## Merge makes a single cube with additional dimension, later collapsed using mean
            merged_cube_total_380nm_seasonal_subet= total_380nm_cube_seasonal_subset.merge_cube()
            merged_cube_total_1020nm_seasonal_subet= total_1020nm_cube_seasonal_subset.merge_cube()
            AOD380_all_models_seasons[suite_id][model_year]['Sep-Nov']= merged_cube_total_380nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD1020_all_models_seasons[suite_id][model_year]['Sep-Nov']= merged_cube_total_1020nm_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            AOD380_all_models_seasons[suite_id][model_year]['Sep-Nov'].rename('odtotal_380nm')
            AOD1020_all_models_seasons[suite_id][model_year]['Sep-Nov'].rename('odtotal_1020nm')
            ## MAR only
            AOD380_all_models_seasons[suite_id][model_year]['Mar']= total_cube_list[2][0]
            AOD1020_all_models_seasons[suite_id][model_year]['Mar']= total_cube_list[2][5]
            AOD380_all_models_seasons[suite_id][model_year]['Mar'].rename('odtotal_380nm')
            AOD1020_all_models_seasons[suite_id][model_year]['Mar'].rename('odtotal_1020nm')
            ## JUL only
            AOD380_all_models_seasons[suite_id][model_year]['Jul']= total_cube_list[6][0]
            AOD1020_all_models_seasons[suite_id][model_year]['Jul']= total_cube_list[6][5]
            AOD380_all_models_seasons[suite_id][model_year]['Jul'].rename('odtotal_380nm')
            AOD1020_all_models_seasons[suite_id][model_year]['Jul'].rename('odtotal_1020nm')
    return(AOD380_all_models_seasons,AOD1020_all_models_seasons)




def make_model_lists_w_obs_diffs(model_nested_dictionary,SNMB_dictionary,RMSE_dictionary,pearson_dictionary,supertitle,model,year,obs_ilat_list,obs_ilon_list,obs_subset,value_to_marker_mapping,free_or_nudged_text):
    '''
    Collate lists of data for plotting 3x2 sub-figures
    versions for a) model_obs difference, b) model_obs bias and c) model_model differences

    model_nested_dictionary has levels 1) model name, 2) year, 3) month_season, 4) N96 data
    other dictionaries have identical structure apart from the deepest level, which is a single value
    model and year are passed so correct cubes and error metrics can be accessed
    supertitle is the intended overarching figure title (probably variable name)
    lists of cube data and titles are returned
    obs data included here with ilat ilon and values for model-obs difference calculations and composite lists for plotting
    value_to_marker_mapping is related to proportion of obs years available compared to span of observation years
    '''
    cube0 = model_nested_dictionary[model][year]['Dec-Feb']
    cube1 = model_nested_dictionary[model][year]['Mar-May']
    cube2 = model_nested_dictionary[model][year]['Jun-Aug']
    cube3 = model_nested_dictionary[model][year]['Sep-Nov']
    cube4 = model_nested_dictionary[model][year]['Mar']
    cube5 = model_nested_dictionary[model][year]['Jul']
    cube_list = [cube0,cube1,cube2,cube3,cube4,cube5]
    ## error metrics with same structure as model data, for consistency of access        ## Sometimes no values, so do not print if missing
    if 'Dec-Feb' in SNMB_dictionary[model][year]:
        if RMSE_dictionary[model][year]['Dec-Feb']!=None:
            title0 ='[Dec-Feb]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Dec-Feb'],1))+', RMSE: '+str(np.round(RMSE_dictionary[model][year]['Dec-Feb'],1))+', Pearson: '+str(np.round(pearson_dictionary[model][year]['Dec-Feb'],2))
        else:
            title0 ='[Dec-Feb]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Dec-Feb'],1))+', RMSE: N/A, Pearson: N/A'
    else:
        title0 = (f"[Dec-Feb]  \n")
    if 'Mar-May' in SNMB_dictionary[model][year]:
        if RMSE_dictionary[model][year]['Mar-May']!=None:
            title1 ='[Mar-May] \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Mar-May'],1))+', RMSE: '+str(np.round(RMSE_dictionary[model][year]['Mar-May'],1))+', Pearson: '+str(np.round(pearson_dictionary[model][year]['Mar-May'],2))
        else:
            title1 ='[Mar-May]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Mar-May'],1))+', RMSE: N/A, Pearson: N/A'
    else:
        title1 = (f"[Mar-May]  \n")
    if 'Jun-Aug' in SNMB_dictionary[model][year]:
        if RMSE_dictionary[model][year]['Jun-Aug']!=None:
            title2='[Jun-Aug]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Jun-Aug'],1))+', RMSE: '+str(np.round(RMSE_dictionary[model][year]['Jun-Aug'],1))+', Pearson: '+str(np.round(pearson_dictionary[model][year]['Jun-Aug'],2))
        else:
            title2 ='[Jun-Aug]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Jun-Aug'],1))+', RMSE: N/A, Pearson: N/A'
    else:
        title2 = (f"[Jun-Aug]  \n")
    if 'Sep-Nov' in SNMB_dictionary[model][year]:
        if RMSE_dictionary[model][year]['Sep-Nov']!=None:
            title3='[Sep-Nov] \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Sep-Nov'],1))+', RMSE: '+str(np.round(RMSE_dictionary[model][year]['Sep-Nov'],1))+', Pearson: '+str(np.round(pearson_dictionary[model][year]['Sep-Nov'],2))
        else:
            title3 ='[Sep-Nov]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Sep-Nov'],1))+', RMSE: N/A, Pearson: N/A'
    else:
        title3 = (f"[Sep-Nov]  \n")
    if 'Mar' in SNMB_dictionary[model][year]:
        if RMSE_dictionary[model][year]['Mar']!=None:
            title4='[Mar] \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Mar'],1))+', RMSE: '+str(np.round(RMSE_dictionary[model][year]['Mar'],1))+', Pearson: '+str(np.round(pearson_dictionary[model][year]['Mar'],2))
        else:
            title4 ='[Mar]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Mar'],1))+', RMSE: N/A, Pearson: N/A'
    else:
        title4 = (f"[Mar]  \n")
    if 'Jul' in SNMB_dictionary[model][year]:
        if RMSE_dictionary[model][year]['Jul']!=None:
            title5='[Jul] \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Jul'],1))+', RMSE: '+str(np.round(RMSE_dictionary[model][year]['Jul'],1))+', Pearson: '+str(np.round(pearson_dictionary[model][year]['Jul'],2))
        else:
            title5 ='[Jul]  \n SNMB: '+str(np.round(SNMB_dictionary[model][year]['Jul'],1))+', RMSE: N/A, Pearson: N/A'
    else:
        title4 = (f"[Jul]  \n")
    title_list=[title0,title1,title2,title3,title4,title5,supertitle]
    obs_diff_list_0= cube0.data[obs_ilat_list[0],obs_ilon_list[0]] - obs_subset[0]['value'].tolist()
    obs_diff_list_1= cube1.data[obs_ilat_list[1],obs_ilon_list[1]] - obs_subset[1]['value'].tolist()
    obs_diff_list_2= cube2.data[obs_ilat_list[2],obs_ilon_list[2]] - obs_subset[2]['value'].tolist()
    obs_diff_list_3= cube3.data[obs_ilat_list[3],obs_ilon_list[3]] - obs_subset[3]['value'].tolist()
    obs_diff_list_4= cube4.data[obs_ilat_list[4],obs_ilon_list[4]] - obs_subset[4]['value'].tolist()
    obs_diff_list_5= cube5.data[obs_ilat_list[5],obs_ilon_list[5]] - obs_subset[5]['value'].tolist()
    obs_diff_list=[obs_diff_list_0,obs_diff_list_1,obs_diff_list_2,obs_diff_list_3,obs_diff_list_4,obs_diff_list_5]
    obs_marker_list_0= [value_to_marker_mapping[value] for value in obs_subset[0]['proportion_of_years'].tolist()]
    obs_marker_list_1= [value_to_marker_mapping[value] for value in obs_subset[1]['proportion_of_years'].tolist()]
    obs_marker_list_2= [value_to_marker_mapping[value] for value in obs_subset[2]['proportion_of_years'].tolist()]
    obs_marker_list_3= [value_to_marker_mapping[value] for value in obs_subset[3]['proportion_of_years'].tolist()]
    obs_marker_list_4= [value_to_marker_mapping[value] for value in obs_subset[4]['proportion_of_years'].tolist()]
    obs_marker_list_5= [value_to_marker_mapping[value] for value in obs_subset[5]['proportion_of_years'].tolist()]
    obs_marker_list=[obs_marker_list_0,obs_marker_list_1,obs_marker_list_2,obs_marker_list_3,obs_marker_list_4,obs_marker_list_5]
    return(cube_list,title_list,obs_diff_list,obs_marker_list)


def make_model_difference_lists(model_nested_dictionary,model_nested_dictionary_metric,accuracy,supertitle,model,year,diff_type_text):
    '''
    Returns lists of lists of cubes and titles for plotting uses only
    '''
    cube0 = model_nested_dictionary[model][year]['Dec-Feb']
    cube1 = model_nested_dictionary[model][year]['Mar-May']
    cube2 = model_nested_dictionary[model][year]['Jun-Aug']
    cube3 = model_nested_dictionary[model][year]['Sep-Nov']
    cube4 = model_nested_dictionary[model][year]['Mar']
    cube5 = model_nested_dictionary[model][year]['Jul']
    cube_list= [cube0,cube1,cube2,cube3,cube4,cube5]
    if hasattr(model_nested_dictionary_metric[model][year]['Dec-Feb'], "data"):
        title0=f' [Dec-Feb]  \n Mean {diff_type_text}. difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Dec-Feb'].data,accuracy))
    else:
        title0=f' [Dec-Feb]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Dec-Feb'][0],accuracy))
    if hasattr(model_nested_dictionary_metric[model][year]['Mar-May'], "data"):
        title1=f'[Mar-May]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Mar-May'].data,accuracy))
    else:
        title1=f' [Mar-May]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Mar-May'][0],accuracy))
    if hasattr(model_nested_dictionary_metric[model][year]['Jun-Aug'], "data"):
        title2=f' [Jun-Aug]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Jun-Aug'].data,accuracy))
    else:
        title2=f' [Jun-Aug]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Jun-Aug'][0],accuracy))
    if hasattr(model_nested_dictionary_metric[model][year]['Sep-Nov'], "data"):
        title3=f' [Sep-Nov]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Sep-Nov'].data,accuracy))
    else:
        title3=f' [Sep-Nov]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Sep-Nov'][0],accuracy))
    if hasattr(model_nested_dictionary_metric[model][year]['Mar'], "data"):
        title4=f' [Mar]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Mar'].data,accuracy))
    else:
        title4=f' [Mar]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Mar'][0],accuracy))
    if hasattr(model_nested_dictionary_metric[model][year]['Jul'], "data"):
        title5=f' [Jul]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Jul'].data,accuracy))
    else:
        title5=f' [Jul]  \n Mean {diff_type_text} difference: '+str(np.round(model_nested_dictionary_metric[model][year]['Jul'][0],accuracy))
    title_list=[title0,title1,title2,title3,title4,title5,supertitle]
    return(cube_list,title_list)


if __name__ == "__main__": #If called from the command line as a script then run the "main" function
        main()























































