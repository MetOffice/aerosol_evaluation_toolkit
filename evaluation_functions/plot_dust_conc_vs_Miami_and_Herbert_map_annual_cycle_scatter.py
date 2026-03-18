#!/use/bin/python

## Creates evaluation figures for dust concentrations compared to a) obs vs model output, and/or b) model vs model
##
## Note, observation data from University of Miami processed and published in Jones et al. (2022) table S5 
## https://acp.copernicus.org/articles/22/11381/2022/acp-22-11381-2022-supplement.pdf
## Data aligned to AJ copy of original source data in u_miami.data
## Data completmented with processed data from Herbert et al., (In Prep.) 
##
## a) optional averaging of model years and enforced observational mean for observational data when namelist:comparison_type is model_obs
## b) enforced model multi-year average, when namelist:comparison_type is model_model

## Season maps only b/c U.Miami data collection ended around year 2000
## Annual cycle using Herbert processed data, which is monthly mean
## Scatter uses combination of both observation sources

################################################################################################################################
## FIGURES
##
## a) Seasonal mean mass concentration maps. 3x2 maps of seasons and half-years
## 
## b) bias maps (& if nudged or only a few years -> w/ proportion of observation years that overlap model year - marker overlay )
##
## c) If comparison_type includes 'model_model', plot model differences as additional maps in seperate pdf
## 
## d) annual cycle figures at 20 sites, following Herbert et al., In Prep. for 2025
##    Individual model vs obs, possibly multiple years overplotted (l_average_model_years==False)
##    and all models/years overplotted
################################################################################################################################



# ----------------------------------------------------------------------------------------------------------------------------------------------------------
#  one of the key scripts that can be run from the command line or slurm batch script, via the DRIVER script (github_root_dir/DRIVER_aerosol_evaluation_toolkit_XXX.sh)
# ----------------------------------------------------------------------------------------------------------------------------------------------------------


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
from matplotlib.colors import ListedColormap ## for log-log
from matplotlib.lines import Line2D ## for log-log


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
#sys.path.append('/data/users/leighton.regayre/aerosol_evaluation')
## END TEMPORARY

from aerosol_evaluation_toolkit.utilities.read_write_save import make_path
from aerosol_evaluation_toolkit.utilities.get_lat_lon import * ## latitude and longitude indices from actual lat/lon values read from observation files
from aerosol_evaluation_toolkit.plotting_functions.maps import *  ## maps of various configurations, scatterplots, etc.
from aerosol_evaluation_toolkit.utilities.read_namelist_mod import read_namelist ## Read namelist dictionary using path
from aerosol_evaluation_toolkit.utilities.os_functions import search_for_file_with_string ## search directory for filename containing specified string and return True/False
from aerosol_evaluation_toolkit.utilities.calculate_air_density import * # 'calc_air_density_cube', etc. - convert number mixing ratio to number concentration
from aerosol_evaluation_toolkit.utilities.calculate_mode_diameters import * ## species densities, 'calc_diameters_i_mode_setup_X', etc.
from aerosol_evaluation_toolkit.utilities.calculate_mode_number_concentration import * ## 'calc_N_conc_i_mode_setup_X' function to calculate number concentrations (cm-3) per mode
from aerosol_evaluation_toolkit.utilities.lognormal_functions import * ## for size distributions and N3, N50, etc.
from aerosol_evaluation_toolkit.utilities.calculate_N_conc_greater_than_X import * ## NSD, N3, N30, N50
from aerosol_evaluation_toolkit.utilities.calculate_dust_6bin_number_concentration import * ## number concentration (cm-3) of dust 
from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA library function to locate filenames with long-version stash identifiers (in soft, symbolic links)
from aerosol_evaluation_toolkit.utilities.process_model_and_obs_data import * ## get_model_year_str, dictionary_initialization, obs_station_subsets, obs_station_data_compilation, average_obs_w_proportion, calculate_model_multiyear_mean, average_model_years, calculate_station_error_metrics_all_models, calculate_station_error_metrics_all_models_ignore_month_season, regrid_cube
from aerosol_evaluation_toolkit.plotting_functions.colorbar_automate import * ## get_cbar_limits, get, power_space, round_for_colorbar_limits, power_trigger functions, assign_power_divergent, assign_power_unidirectional, get_min_max_from_nested_dictionary, get_two_sets_min_mix_from_nested_dictionary, minimum_median_season_month_values_from_nested_dictionary, get_colorbar_ticks_months_only, get_colorbar_ticks (for seasons/months), round_to_2_sig_figs_or_2_non_zero
from aerosol_evaluation_toolkit.plotting_functions.annual_cycle import * ## annual_cycle_single_model, annual_cycle_multiple_models
from aerosol_evaluation_toolkit.plotting_functions.scatter import * ## scatter_obs_model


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
    obs_type = 'station_data' ## hard-coded to remove namelist item
    l_average_model_years = namelist_outputs['l_average_model_years'] ## True/False to indicate if specific model output is preferentially averaged across years prior to plotting 
    comparison_type = namelist_outputs['comparison_type'][0] ## single element read from a list - opions are 'model_obs', 'model_model' or 'model_model_obs' - see header of this file
    free_or_nudged = namelist_outputs['free_or_nudged'] ## list of descriptors for figure legends
    root_plot_path = namelist_outputs['root_plot_path'][0] ## any path user has write access to - where sub-directories will be made and figures stored
    extreme_variable_values_expected = 1 # used to adjust colorbar limits of model with obs overlaid 
    extreme_value_for_diffs = 2 ## 0==normal distribution of model-obs or model-model differences expected. 1==extremes likely, 2==extremes are problematic - Used to set colorbar limits
    seasonal_only = namelist_outputs['seasonal_only'][0] ## T/True/TRUE of other
    mode_setups = namelist_outputs['i_mode_setup'] ## indices matching i_mode_setup - used to determine plot methods
    print('\n Currently running plot_dust_conc_Miami_and_Herbert_map_annual_cycle_scatter.py \n')
    ## Target cube is passed into function to collate model data, so is read here even though may not be used
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=UserWarning, message="Unable to create instance of HybridHeightFactory. The source data contains no field(s) for 'orography'.")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## Read target cube for regridding
    separator = '.'  # Custom separator for relative location identification (github requirement)
    target_path = os.path.join(work_dir, "target_cubes").replace(separator, '/') ## need '.' between folders to access relative to github_root_path
    target_cube = iris.load(ukl.Obtain_name(target_path,'sulfuric_acid_in_soluble_coarse')) ## any species cube will do
    if isinstance(target_cube, iris.cube.CubeList): ## just want the target cube
        target_cube = target_cube[0]
    ## define strings with years associated with a) model output and b) observational data, and user-defined free-text, used to define directory and pdf file names
    for model_name_local,model_version_local in zip(suite_ids,model_version):
        try:
            model_file_names_combined
        except:
            model_file_names_combined = model_name_local+'_'+model_version_local
        else:
            model_file_names_combined += '_AND_'+model_name_local+'_'+model_version_local
    ## Obs years ignored in this file b/c limited data availability - obs manually entered
    nobs_years = len(observation_years) ## may be ignored depending on comparison_type
    if nobs_years > 1:
        obs_file_str = '1974_20XX' #observation_years[0]+'_'+observation_years[-1] ## Text spans the year range - all files in same folder created using obs_year_str
    else:
        obs_file_str = '1974_20XX' #observation_years[0]
    model_file_str = get_model_year_str(model_years,nmodels)
    greek_letters_lower = [chr(code) for code in range(945,970)]
    mu = greek_letters_lower[11]
    cube_units_label = mu+'g $m^{-3}$' ## matches obs. data units
    var_units = 'ug m-3' ## not sure of notation needed for enforcing cube units
    var_cube_names = ['mass_concentration_of_dust']
    var_title_list=['dust mass ('+cube_units_label+')']
    ## Need months to calculate seasonal means for model output
    month_list = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'] ## LR - currently all months for all years (if multiple, or averaged) but may be distilled
    month_list_titles = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    month_indices = range(0,11)
    ## SEASON LIST DISTINCT FROM OTHER SPECIES b/c DUST DATA PROCESSED OFFLINE
    season_list = ['Dec-Feb','Mar-May','Jun-Aug','Sep-Nov','Sep-Feb','Mar-Aug'] ## seasons and half-year averages DIFFERENT 1/2 YEARS FROM OTHER FIGURES DUE TO DATA ORIENTATION
    month_season_mapping = {'DJF': season_list[0],'MAM':season_list[1],'JJA':season_list[2],'SON':season_list[3],'SONDJF':season_list[4],'MAMJJA':season_list[5]} ## seasons and half-year values
    nseasons = len(season_list)
    nmonths = len(month_list)
    month_name_mapping = {month_list_titles[0]: month_list[0], month_list_titles[1]: month_list[1], month_list_titles[2]: month_list[2], month_list_titles[3]: month_list[3], month_list_titles[4]: month_list[4], month_list_titles[5]: month_list[5], month_list_titles[6]: month_list[6], month_list_titles[7]: month_list[7], month_list_titles[8]: month_list[8], month_list_titles[9]: month_list[9], month_list_titles[10]: month_list[10], month_list_titles[11]: month_list[11]}
    #########################
    ## Define plot features
    #########################
    l_reverse_lat_lon_shift = True
    l_sci_format_season = False  ## numeric type for colorbar xticks of seasons / half-years plots
    l_sci_format_month = False  ## for months plots
    suggested_var_dp = 2 ## starting point for automation of colorbar labels - further refinement of xtixks follows
    # specific settings for legend where proprtions of observation years overlaid as marker
    legend_text_list = ['All years','80% years','60% years','40% years','20% years']
    legend_marker_list = ['o','_','|','+','x']
    value_to_marker_mapping = {100: 'o', 80: '_', 60: '|', 40: '+', 20: 'x'}
    ## colormaps for model-obs figures
    cmap_var = plt.get_cmap('viridis')
    cmap_diff = plt.get_cmap('PRGn_r') # The viridis colormap is recommended as being colorblind friendly, but for differences, need a divergent map
    ## Get standard N96 lat/lon from example file - for reading obs data
    N96_file = github_root_path+'/aerosol_evaluation_toolkit/utilities/N96_orography.nc'
    lat_list,lon_list = example_N96_lat_lon(N96_file)
    nlat = len(lat_list)
    nlon = len(lon_list)
    ## dust specific from here
    #########################################################################################################################################################
    ## Initialize nested dictionaries with the desired structure to accomodate all model output across all years and seasons, 
    ## then read all data and calculate multi-year averages as needed (default is to return original cubes)
    #########################################################################################################################################################
    species_all_models_months, species_all_models_seasons = get_all_aerosol_species_concentration_model_data(model_paths,month_list,season_list,model_years,suite_ids,target_cube,mode_setups,var_cube_names,var_units)
    ## Replace any model nan values w/ zero to avoid averaging errors
    for isuite,suite_id in enumerate(suite_ids):
        model_years_local = model_years[isuite]
        for imodel_year, model_year in enumerate(model_years_local):  ## Read model data for EACH YEAR (or single year) for EACH MODEL
            for imonth,month in enumerate(month_list):
                species_all_models_months[suite_id][model_year][month].data = np.nan_to_num(species_all_models_months[suite_id][model_year][month].data, nan=0.0)
            for iseason,season in enumerate(season_list):
                species_all_models_seasons[suite_id][model_year][season].data = np.nan_to_num(species_all_models_seasons[suite_id][model_year][season].data, nan=0.0)
    ## average across model years (if more than 1) - where l_average_model_years==True, else return unchanged - very quick (allows for consistent use of 'averaged_years' dictionaries hence)
    species_all_models_months_averaged_years = average_model_years(suite_ids,l_average_model_years, model_years, month_list, species_all_models_months, var_cube_names[0])
    species_all_models_seasons_averaged_years = average_model_years(suite_ids,l_average_model_years, model_years, season_list, species_all_models_seasons, var_cube_names[0])
    # Calculate metrics used for calculation colorbar limits - dictionary structure will be consistent across set of figures (models, years, seasons)
    # distinct metrics for seasons and months for each diameter
    minimum_median_month_species = minimum_median_month_values_from_nested_dictionary(species_all_models_months_averaged_years, month_list)
    minimum_median_season_species,month6_3 = minimum_median_season_month_values_from_nested_dictionary(species_all_models_seasons_averaged_years, season_list)
    ## Specify unique min/max metrics for seasons and months - uses 99th percentile for variable if extreme_variable_values_expected==1
    colorbar_ticks_month_species,cmap_month_species = get_colorbar_ticks_months_only(species_all_models_months_averaged_years,minimum_median_month_species, extreme_variable_values_expected,0) # 0 for alternative map choice
    colorbar_ticks_season_species,colorbar_ticks_month6_species,cmap_season_species,cmap_month6_species = get_colorbar_ticks_seasons_months(species_all_models_seasons_averaged_years,minimum_median_season_species, minimum_median_month_species,extreme_variable_values_expected,0) ## 0 for alternative map choice
    ## colorbar tick labels have too many digits, so refine
    colorbar_ticks_month_species = round_to_2_sig_figs(colorbar_ticks_month_species)
    colorbar_ticks_season_species = round_to_2_sig_figs(colorbar_ticks_season_species)
    colorbar_ticks_month6_species = round_to_2_sig_figs(colorbar_ticks_month6_species)
    ## make integers - not needed for mass concentrations
    suite_id_to_free_or_nudged_mapping = dict(zip(suite_ids, free_or_nudged))
    #####################################################################################################################
    ## Read observation data - only seasons and key months are retained after averaging
    ## except for Herbert data - monthly mean values in raw form for annual cycle
    ## -- stored in pandas dataframes
    ## Read in here, before comparison_type!=model_model check b/c used in 2 cases
    ## model_obs and model_model_obs - unlike other species b/c annual cycle figure w/ multiple models overlaid on obs
    #####################################################################################################################
    ######################################################################################
    ## Additional dust data processed by Ross Herbert 2025
    ## monthly mean data (with standard deviaiton)
    ## - may overlap with Miami data - so calculate Herbet seasonal means first
    ## then identify Miami overlap and retain only useful
    ## then collate and create dataframe for plotting
    ######################################################################################
    obs_data_directory = github_root_path+'/aerosol_evaluation_toolkit/observation_data/dust/processed_dust_Ross_Herbert_2025/'
    station_names = np.load(obs_data_directory+'dust_eval_stations_names.npy')
    station_names_short = np.load(obs_data_directory+'dust_eval_stations_names_short.npy') ## for seasonal cycle
    station_lon = np.load(obs_data_directory+'dust_eval_stations_lons.npy')
    station_lat = np.load(obs_data_directory+'dust_eval_stations_lats.npy')
    station_n = np.load(obs_data_directory+'dust_eval_stations_n.npy')
    station_std = np.load(obs_data_directory+'dust_eval_stations_std.npy')
    station_data = np.load(obs_data_directory+'dust_eval_stations_data.npy') 
    nstat = len(station_names)
    ## split station names into short name (from Herbert provision) and lat/lon text - for use in annual cycle figures
    latlon = []
    name_check = []
    for station_string in station_names:
        parts = station_string.split(' ',1)
        name_check.append(parts[0])
        latlon.append(parts[1] if len(parts) > 1 else '')
    ## referring to Mace Head as E. Atlantic and Florida as W. Atlantic.; Simenof as Arctic, though just below arctic circle 
    region_list_herbert = ['Antarctica','Pacific Ocean','Pacific Ocean','Pacific Ocean','Pacific Ocean','W. Atlantic Ocean','E. Atlantic Ocean','E. Atlantic Ocean','W. Atlantic Ocean','W. Atlantic Ocean','Pacific Ocean','Pacific Ocean','Arctic','Arctic','Arctic','Arctic','Arctic','Arctic','Arctic','Arctic'] ## for scatter
    ## Compile data into merged lists that align with month or season values
    herbert_data_seasons = np.zeros((nstat,6))
    for istation, station_name in enumerate(station_names_short):
        herbert_data_seasons[istation,0] = np.mean(np.append(station_data[istation,0:2],station_data[istation,11])) # Dec-Feb
        herbert_data_seasons[istation,1] = np.mean(station_data[istation,2:5]) # Mar-May
        herbert_data_seasons[istation,2] = np.mean(station_data[istation,5:8]) # Jun-Aug
        herbert_data_seasons[istation,3] = np.mean(station_data[istation,8:11]) # Sep-Nov
        herbert_data_seasons[istation,4] = np.mean(np.append(station_data[istation,8:],station_data[istation,0:2])) # Sep-Feb
        herbert_data_seasons[istation,5] = np.mean(station_data[istation,2:8]) # Mar-Aug
    ## Calculate ilat, ilon on target grid
    herbert_ilon_sublist = []
    herbert_ilat_sublist = []
    for istation in np.arange(nstat):
        if station_lon[istation] < 0:
            station_lon_val = station_lon[istation] + 360
        else:
            station_lon_val = station_lon[istation]
        herbert_lat_local,herbert_lon_local,herbert_ilat,herbert_ilon = get_lat_lon_and_indices(target_cube, station_lat[istation], station_lon_val)
        herbert_ilat_sublist.append(herbert_ilat)
        herbert_ilon_sublist.append(herbert_ilon)
    herbert_season_list = np.tile(season_list,nstat).tolist()
    herbert_ilat_list = np.repeat(herbert_ilat_sublist,6).tolist()
    herbert_ilon_list = np.repeat(herbert_ilon_sublist,6).tolist()
    herbert_ilev_list = np.repeat(0,len(herbert_ilat_list)).tolist()
    herbert_year_list = np.repeat(obs_file_str,len(herbert_ilat_list)).tolist()
    ###################################################################################################################################
    ## Miami dust data - processed observation data pre-loaded from Miami summary in Table S5 of Jones et al., (2022)
    ## to be merged with herbert overlap/extension above
    ###################################################################################################################################
    ## define pandas dataframe in line with obs_array_data_subselection utilities function used for other species mass concentrations
    ## SPECIFIC TO DUST..
    ###################################################################################################################################
    nobs = 18 ## Based on table S5 of Jones et al, 2022 - consider removing Izana b/c elevation ~2km
    obs_season_list = np.tile(season_list,nobs).tolist()
    obs_name =['Cape_Grim_Tasmania','Marsh_King_George_Island','Mawson_Antarctica','Palmer_Station_Antarctica','Funafuti_Tuvalu','Menen_Point_Nauru','Norfolk_Island','American_Samoa','Midway_Island','Oahu_Hawaii','Cheju_Korea','Fanning_Island','Enewetak_Atoll','Ragged_Point_Barbados','Bermuda_West_and_East','Mace_Head_Ireland','University_of_Miami_Florida','Izana_Tenerife']
    obs_name_list = np.repeat(obs_name,6) ## 6 'seasons'
    obs_lon = [144.68,301.7,62.5,295.95,180.8,166.95,167.98,189.42,182.65,202.3,126.48,200.67,162.33,300.57,295.13,350.15,279.75,343.5]
    obs_lat = [-40.68,-62.18,-67.6,-64.77,-8.5,-0.53,-29.08,-14.25,28.22,21.33,32.52,3.92,11.33,13.17,32.27,53.32,25.75,28.3]
    obs_lat_list = np.repeat(obs_lat,6).tolist()
    obs_lon_list = np.repeat(obs_lon,6).tolist()
    obs_value_array = np.zeros((nobs,6))
    obs_value_array[0,:] = [2.4780,1.7105,0.6190,1.2105,0,0]
    obs_value_array[1,:] = [0.9245,0.7345,0.2745,0.3245,0,0]
    obs_value_array[2,:] = [0.221,0.0325,0.034,0.1295,0,0]
    obs_value_array[3,:] = [0.105,0.4805,0.6995,0.2085,0,0]
    obs_value_array[4,:] = [0.0865,0.0795,0.1845,0.3785,0,0]
    obs_value_array[5,:] = [0.0705,0.2715,0.0585,0.0725,0,0]
    obs_value_array[6,:] = [0.7620,0.5960,0.1075,2.348,0,0]
    obs_value_array[7,:] = [0.188,0.161,0.129,0.077,0,0]
    obs_value_array[8,:] = [0.2475,1.772,0.3055,0.372,0,0]
    obs_value_array[9,:] = [0.523,1.3455,0.365,0.2495,0,0]
    obs_value_array[10,:] = [8.451,25.4015,6.0175,11.547,0,0]
    obs_value_array[11,:] = [0.038,0.2675,0.0405,0.0385,0,0]
    obs_value_array[12,:] = [0.1375,0.439,0.18,0.0885,0,0]
    obs_value_array[13,:] = [4.948,15.1195,30.545,18.214,0,0]
    obs_value_array[14,:] = [0.3425,1.2325,7.199,3.056,0,0]
    obs_value_array[15,:] = [0.994,0.1282,1.0205,0.7625,0,0]
    obs_value_array[16,:] = [1.2365,1.726,14.273,2.659,0,0]
    obs_value_array[17,:] = [8.3015,39.8525,33.997,31.1735,0,0]
    obs_value_array[:,4] = np.mean(obs_value_array[:,[0,3]], axis=1)
    obs_value_array[:,5] = np.mean(obs_value_array[:,[1,2]], axis=1)
    obs_value_list = obs_value_array.flatten().tolist()
    obs_ilon_sublist = []
    obs_ilat_sublist = []
    for ilat in np.arange(nobs):
        obs_lat_local,obs_lon_local,obs_ilat,obs_ilon = get_lat_lon_and_indices(target_cube, obs_lat[ilat], obs_lon[ilat])
        obs_ilat_sublist.append(obs_ilat)
        obs_ilon_sublist.append(obs_ilon)
    obs_ilat_list = np.repeat(obs_ilat_sublist,6).tolist()
    obs_ilon_list = np.repeat(obs_ilon_sublist,6).tolist()
    obs_ilev_list = np.repeat(0,len(obs_ilat_list)).tolist()
    obs_year_list = np.repeat(obs_file_str, len(obs_ilev_list))
    ##########################################################################################################
    ## Define set of indices to retain from Jones et al. processed U.Miami seasonal data 
    ## additional to Ross Herbert's processed (updated) data 
    ## based on station_names_short (herbert data) - to avoid repetition of obs data in plots and statistics
    ##########################################################################################################
    retain_indices=[]
    retain_indices.append(np.arange(6)+6*1) ## King George Island - Antarctica
    retain_indices.append(np.arange(6)+6*3) ## Palmer station - Antarctica
    retain_indices.append(np.arange(6)+6*4) ## Funafuti Tuvalu - very close to American Samoa, so may be overwritten/averaged out
    retain_indices.append(np.arange(6)+6*5) ## Menen Point Nauru - Pacific Islands
    retain_indices.append(np.arange(6)+6*10) ## Cheju - Korea
    retain_indices_all = np.concatenate(retain_indices).tolist()
    ####################################################
    ## Combine Herbert and Miami (Jones) data (subset)
    ####################################################
    obs_year_list_combined = np.append(herbert_year_list, obs_year_list[retain_indices_all])
    obs_season_array = np.array(obs_season_list)
    obs_season_list_combined = np.append(herbert_season_list, obs_season_array[retain_indices_all])
    obs_ilat_array = np.array(obs_ilat_list)
    obs_ilat_list_combined = np.append(herbert_ilat_list, obs_ilat_array[retain_indices_all])
    obs_ilon_array = np.array(obs_ilon_list)
    obs_ilon_list_combined = np.append(herbert_ilon_list, obs_ilon_array[retain_indices_all])
    obs_value_array = np.array(obs_value_list)
    obs_value_list_combined = np.append(herbert_data_seasons.flatten().tolist(), obs_value_array[retain_indices_all])
    obs_ilev_list_combined = np.repeat(0,len(obs_ilat_list_combined)).tolist()
    # define combined observation dictionary, then convert to pandas dataframe
    observations_all_years_species_season = {'year': obs_year_list_combined, 'month_season': obs_season_list_combined, 'ilat': obs_ilat_list_combined, 'ilon': obs_ilon_list_combined, 'ilev': obs_ilev_list_combined, 'value': obs_value_list_combined}
    df_observations_all_years_species_season = pd.DataFrame(observations_all_years_species_season)
    ## ORIGINAL DATA FROM JONES ET AL. 2022.. Region id retained externally due to internal expectations that pandas dataframe has 6 columns (averaging across years, etc, which aren't needed for U.Miami, but are for other data)
    #region_list = ['Australia','S. Ocean','S. Ocean','S. Ocean','Pac. Ocean','Pac. Ocean','Australia','Pac. Ocean','Pac. Ocean','Pac. Ocean','Asia','Pac. Ocean','Pac. Ocean','W. Atl. Ocean', 'W. Atl. Ocean','Europe','W. Atl. Ocean','E. Atl. Ocean']
    region_list_Miami=['Antarctica','Antarctica','Pacific Ocean','Pacific Ocean','Asia'] ## subset of original
    region_list= []
    region_list.append(region_list_herbert)
    region_list.append(region_list_Miami)
    region_list = np.concatenate(region_list).tolist()
    ## Add herbert to above before proceeding
    region_list_all_months_seasons = np.repeat(region_list,6)
    region_list_seasons_only = np.repeat(region_list,4)
    region_list_unique = []
    for region in region_list:
        if region not in region_list_unique:
            region_list_unique.append(region)
    ## for dust, year is irrelevant as these are multi-year averages, but maintaining same structure as with other species mass concentrations
    df_unique_and_averaged_observations_all_years_species_season = average_obs_by_gridbox_w_proportion(df_observations_all_years_species_season,1) #nobs_years)
    ##################################################################
    ## Logical for model_to_observation comparisons
    ## skips code block if only performing model to model comparisons
    ##################################################################
    if comparison_type!='model_model': ## skip if only performing model_to_model comparisons
        plot_dir = root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/'
        if not os.path.exists(plot_dir):
            make_path(plot_dir) ## only tries to make path  -- passes if exception raised due to prior, otherwise makes as needed
        ###############################################################################################################
        ## log10 error metrics included for model-obs comparison
        ## SNMB - symmetric normalized mean bias - positive implies model overestimates   
        ## symmetric (b/w obs and model; both in denominator) to avoid near-zero amplification - bounded -200 to 200
        ## (normalization equalizes differences in low/high obs value comparisons)
        ## RMSE - large error effects amplified by squaring, so log10 transform gives proportional error comparison
        ## Pearson correlation coefficient - strength of proportional relationship b/w obs and model (across scales)
        ################################################################################################################
        ## species - dust
        log_SNMB_season_species , log_RMSE_season_species , log_pearson_season_species = calculate_station_error_metrics_all_models_with_log10(df_unique_and_averaged_observations_all_years_species_season,species_all_models_seasons_averaged_years) ## note model dictionary for seasons (not months) used here
        ## RMSE values long and large, so round
        # season only
        for model,year_dictionaries in log_RMSE_season_species.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                for month_season,value in month_season_dictionaries.items():
                    if log_RMSE_season_species[model][year][month_season]!=None:
                        log_RMSE_season_species[model][year][month_season] = round_to_2_sig_figs_or_2_non_zero([log_RMSE_season_species[model][year][month_season]])[0]
        ###################################################################################
        ## Create 3x2 figures for
        ## 1/ months_part1 0-6 (Jan-Jun) - skip for dust 
        ## 2/ months_part2 6-12 (Jul-Dec) - skip for dust
        ## 3/ seasons (4 w/ 2 half-years) - half years omitted if seasonal_only set
        ##
        ## Each figure shows either a) actual values with observations overlaid (for full map)
        ##                                          b) bias with proportion of years used
        ######################################################################################
        ######################################
        ## calculate obs subset for plotting
        ######################################
        ## species season_list
        month_season_list = season_list
        obs_subsets_species_season , obs_ilat_list_species_season , obs_ilon_list_species_season = get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years_species_season)
        ##################################################
        ## initialize and add to pdf of multiple figures
        ## model_vs_obs
        ## species - dust
        ##################################################
        var_local = 'species_dust'
        obs_source = 'U_Miami'
        filename_out = plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        hspace_val_overplot = 0.2 ## larger if units non-empty and x-ticklabels of colorbar have many digits - sets height space b/w sub-figures
        hspace_val_diff = 0.2
        pdf = matplotlib.backends.backend_pdf.PdfPages(filename_out)
        #####################################################################################################
        ## Loop over model nested dictionary levels, get model data, and map with observations overlaid
        #####################################################################################################
        for model,year_dictionaries in species_all_models_seasons_averaged_years.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ## (species season and half-years) map w/ observation overlay
                month_season_list = season_list
                cube_list, title_list,obs_diff_list,obs_marker_list = make_model_lists_w_obs_diffs(species_all_models_seasons_averaged_years,log_SNMB_season_species,log_RMSE_season_species,log_pearson_season_species,'$dust$ mass ('+mu+'g $m^{-3}$) ['+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+']',model,year,obs_ilat_list_species_season,obs_ilon_list_species_season,obs_subsets_species_season,value_to_marker_mapping,suite_id_to_free_or_nudged_mapping[model],month_season_list) ## lists of data cubes and sub-figure titles for plotting routine 
                levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list = prepare_overlay_plot_distinct_cbar(colorbar_ticks_season_species,colorbar_ticks_month6_species,cmap_season_species,cmap_month6_species,cube_units_label,cube_units_label,l_sci_format_season,l_sci_format_season,suggested_var_dp,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_overlay(pdf,obs_subsets_species_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                else:
                    plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets_species_season,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_overplot,0)
                ## (species season and half-year) bias maps w/ proportion of model years spanned by observations overlaid
                levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list = prepare_bias_lists_distinct_cbar(obs_diff_list,10,extreme_value_for_diffs,l_sci_format_season,l_sci_format_season,'$dust$ mass ('+mu+'g $m^{-3}$)',model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp,suggested_var_dp,cube_units_label)
                ## levels need to be rounded to 2 sf, but not integers for species mass concentrations
                levels_list_revised = []
                for ilist,level_list in enumerate(levels_list):
                    level_list = round_to_2_sig_figs(level_list)
                    levels_list_revised.append(level_list)
                ## update cbar_units_list b/c final subfigures prepended with text
                cbar_units_list[4]='('+cbar_units_list[4]+')'
                cbar_units_list[5]='('+cbar_units_list[5]+')'
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_obs_diff(pdf,obs_ilat_list_species_season,obs_ilon_list_species_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
                else:
                    plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list_species_season,obs_ilon_list_species_season,obs_diff_list,obs_marker_list,title_list,levels_list_revised,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val_diff,0)
        pdf.close()
        ###########################################################################
        ## Mass conc. scatter - following AJones2022 Fig. 7g-i
        ## log scale b/w 10^-2 and 10^2, with observed dust on x-axis (ug m-3)
        ## and modelled dust on y-axis. Points are colored according to region
        ###########################################################################
        ## Additional log-log figure of obs vs model
        filename_out = plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'_log_log_scatter.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        ## get title list for figures list contains titles (in order) for each model and year (model 1 year 1, model 1, year 2, etc..)
        pdf = matplotlib.backends.backend_pdf.PdfPages(filename_out)
        nregion = len(region_list_unique)
        CB_color_cycle = ['#377eb8', '#ff7f00', '#4daf4a', '#f781bf', '#a65628', '#984ea3', '#999999', '#e41a1c', '#dede00'][0:nregion]
        cmap = ListedColormap(CB_color_cycle) #okabe_ito_colors)
        region_color_mapping = {region: color for region, color in zip(region_list_unique, CB_color_cycle)} #okabe_ito_colors)}
        color_list = [region_color_mapping[region] for region in region_list_seasons_only]
        unique_color_list = [] ## np.unique(color_list) doesn't respect order
        for color in color_list:
            if color not in unique_color_list:
                unique_color_list.append(color)
        font_size=12
        mp.rcParams['xtick.labelsize'] = font_size*1
        mp.rcParams['ytick.labelsize'] = font_size*1
        ## Only want season means, neglecting half-year means from the scatter - avoid repetition
        ## Note ~ inverts the boolean created by isin functionality
        ## Obs pandas dataframe
        df_seasons_only = df_unique_and_averaged_observations_all_years_species_season[~df_unique_and_averaged_observations_all_years_species_season['month_season'].isin(['Mar-Aug','Sep-Feb'])].copy()
        df_seasons_only.reset_index(drop=True, inplace=True)
        ## model nested dictionary
        excluded_values = {'Mar-Aug','Sep-Feb'}
        species_seasons_only = {
            model: {
                year: {
                    month_season: value
                    for month_season, value in seasons.items()
                    if month_season not in excluded_values
                }
                for year, seasons in years.items()
                if any(month_season not in excluded_values for month_season in seasons)
            }
            for model, years in species_all_models_seasons_averaged_years.items()
            if any(any(month_season not in excluded_values for month_season in seasons) for seasons in years.values())
        }
        ## iterate titles according to model dictionary structure
        title_list = make_model_title_lists_scatter(species_seasons_only,df_seasons_only,season_list[0:4])
        title_index=0
        ## producing scatter of obs vs model for each model requires nested dictionary alignment with processed obs
        for model,year_dictionaries in species_seasons_only.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                model_values = []
                obs_values = []
                regions = []
                for index, row in df_seasons_only.iterrows():
                    # get obs value
                    obs_month_season = row['month_season']
                    ilat = int(row['ilat'])
                    ilon = int(row['ilon'])
                    obs_value = row['value']
                    region = region_list_seasons_only[index]
                    # Get associated model data - no need to loop over month_season_dictionaries.items()
                    model_value = species_seasons_only[model][year][obs_month_season][ilat,ilon].data
                    model_values.append(model_value)
                    obs_values.append(obs_value)
                    regions.append(region)
                # Create scatter plot for each model in each year - here on log10 scale
                l_log_scale = True
                ax_min = 10**-2
                ax_max = 10**2
                obs_text = 'dust mass concentration ('+cube_units_label+')'
                model_units = '('+cube_units_label+')'
                title = title_list[title_index]
                scatter_obs_model(pdf, obs_values, model_values, l_log_scale, color_list, unique_color_list, region_list_unique, ax_min, ax_max, obs_text, model_units, title)
                title_index+=1
        pdf.close()
        ########################################################################################################
        ## Annual cycle - over herbert station data, using station_std (obs uncertainty)
        ## If l_average_model_years==true, simply plot model data over obs.
        ## else, plot each year (same symbol) for insight into model variability (rather than multiple figures)
        ########################################################################################################
        filename_out = plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'_annual_cycles.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        pdf = matplotlib.backends.backend_pdf.PdfPages(filename_out)
        y_min = 0.001
        y_max = 300
        y_ticks = [0.001, 0.01, 0.1, 1, 10, 100]
        y_ticklabels = ['0.001', '0.01', '0.1', '1', '10', '100']
        y_axis_text = 'Surface Dust Mass Conc. ($\\mu$g m$^{-3}$)'
        l_average_model_years_dictionary = dict(zip(suite_ids, l_average_model_years))
        model_years_dictionary = dict(zip(suite_ids,model_years))
        for model,year_dictionaries in species_all_models_months_averaged_years.items():
            annual_cycle_single_model(pdf,l_average_model_years_dictionary,model_years_dictionary,model, year_dictionaries, species_all_models_months_averaged_years, nstat, station_data, herbert_ilat_sublist, herbert_ilon_sublist,station_names_short, station_lat, station_lon, station_std, latlon, 1, y_min, y_max, y_ticks, y_ticklabels, y_axis_text)
    pdf.close()
    ## additional annual cycle with all model data overplotted (if comparison_type!=model_obs) 
    if comparison_type=='model_model_obs' and nmodels>1:
        ########################################################################################################
        ## Annual cycle - over herbert station data, using station_std (obs uncertainty)
        ## plot each year (same symbol) for each model (unique symbol) for insight into model variability 
        ## individual model_obs annual cycle figures in above code block - this is for models combined
        ########################################################################################################
        filename_out = plot_dir+var_local+'_'+obs_source+'_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'_annual_cycles_all_models.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed')
        pdf = matplotlib.backends.backend_pdf.PdfPages(filename_out)
        marker_list = ['P','D','o','s','*'] ## assume maximum of 5 model versions (too busy otherwise) - could include a check and warning but unlikely to be needed
        if nmodels>5:
            print('Warning: Maximum of 5 models assumed to reduce figure complexity - markers will cycle')
            marker_list = np.repeat(marker_list,math.ceil(nmodels/5))
        model_marker_dictionary = dict(zip(suite_ids, marker_list[0:nmodels+1]))
        #l_average_model_years_dictionary = dict(zip(suite_ids, l_average_model_years))
        #model_years_dictionary = dict(zip(suite_ids,model_years))
        y_min = 0.001
        y_max = 300
        y_ticks = [0.001, 0.01, 0.1, 1, 10, 100]
        y_ticklabels = ['0.001', '0.01', '0.1', '1', '10', '100']
        y_axis_text =' Surface Dust Mass Conc. ($\\mu$g m$^{-3}$)'
        annual_cycle_multiple_models(pdf, model_file_names_combined, species_all_models_months_averaged_years, nstat, station_data, herbert_ilat_sublist, herbert_ilon_sublist,station_names_short, station_lat, station_lon, station_std, latlon, 1, y_min, y_max, y_ticks, y_ticklabels, y_axis_text, model_marker_dictionary)
        pdf.close()
        ##  end '!=model_model'
    ###################################################
    ## model - vs - model maps where requested
    ## Enforce averaging across model years!
    ## need to calculate and show average absolute difference 
    ## between model pairs
    ## used itertools.combinations to efficiently handle model pairs
    ###################################################
    if comparison_type!='model_obs' and nmodels>1: ## skip if no interest in model-to-model comparison
        extreme_variable_differences_expected = 0 ## This may change b/w variables, but 0 for AOD, 0 for Nd
        plot_dir = root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/'#+model_file_str+'/'
        if not os.path.exists(plot_dir):
            make_path(plot_dir)
        ## Enforce model average across years
        l_average_model_years_enforced = [True for _ in l_average_model_years]
        species_all_models_months_forced_averaged_years = average_model_years(suite_ids,l_average_model_years_enforced,model_years,month_list,species_all_models_months,var_cube_names[0])
        species_all_models_seasons_forced_averaged_years = average_model_years(suite_ids,l_average_model_years_enforced,model_years,season_list,species_all_models_seasons,var_cube_names[0])
        #####################################################################
        ## Create a nested dictionaries for pairs of models
        ## so highest level is the name pair combination
        ## model pair nested dictionary structure otherwise identical to single-model versions
        #####################################################################
        ## bind pairs of models (any model dictionary will do, as only using first level)
        model_pair_absolute_differences_species_seasons = get_model_pair_absolute_differences(species_all_models_seasons_forced_averaged_years,season_list,nlat,nlon,lat_list)
        ## Get actual and proportional difference cubes for model pairs. Also, minium median values for colorbars
        ## species dust
        model_pair_actual_differences_species_seasons,model_pair_proportional_differences_species_seasons,minimum_median_for_actual_difference_species_seasons,minimum_median_for_proportional_difference_species_seasons,free_nudged_pairs_species_seasons = get_pair_actual_and_proportional_differences(species_all_models_seasons_forced_averaged_years,season_list,free_or_nudged)
        ####################################################################
        ## At this stage, we have nested dictionaries of model pairs
        ## model_pair_absolute_differences (seasons only) - (single value per model pair)
        ## model_pair_actual_differences (as above) - (cubes per model pair)
        ## model_pair_proportional_differences (as above) - (cubes per model pair)
        ## dictionaries have identical structure, except deepest level
        ####################################################################
        ##
        ############################################################################################################################
        ## Automate calculation of colorbar levels, using power to rescale as appropriate according to
        ## a) ratio of absolute median to range AND for 2D (divergent) colorbars, b) relative size of negative min and positive max
        ## for species mass concentrations, need to round to 3 s.f. b/c decimal palce differences are relatively small
        ############################################################################################################################
        extreme_variable_differences = 1
        nticks = 10
        #species seasons
        colorbar_ticks_actual_difference_species_seasons , cmap_actual_difference_species_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_actual_differences_species_seasons,minimum_median_for_actual_difference_species_seasons,extreme_variable_differences,nticks,0) # 0=alternative_cmap
        colorbar_ticks_actual_difference_species_seasons = round_to_2_sig_figs(colorbar_ticks_actual_difference_species_seasons)
        colorbar_ticks_proportional_difference_species_seasons , cmap_proportional_difference_species_seasons = get_cbar_using_ratio_range_to_median_of_diff(model_pair_proportional_differences_species_seasons,minimum_median_for_proportional_difference_species_seasons,1,nticks,extreme_variable_differences)
        colorbar_ticks_proportional_difference_species_seasons = round_to_2_sig_figs(colorbar_ticks_proportional_difference_species_seasons)
        #############################################################
        ## Plotting begins for model-model
        #############################################################
        # species dust
        filename_out = plot_dir+var_local+'_'+model_file_names_combined+'_'+model_file_str+'.pdf'
        if os.path.exists(filename_out):
            os.remove(filename_out)
            print(f'Pre-existing {filename_out} removed, as will be recreated')
        pdf = matplotlib.backends.backend_pdf.PdfPages(filename_out)
        ## species  actual differences
        hspace_val_diff = 0.1
        ## species seasons actual differences
        for model,year_dictionaries in model_pair_actual_differences_species_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                ############################################
                ## make lists of lists for routine plotting
                ############################################
                cube_list, title_list= make_model_model_title_lists(model_pair_actual_differences_species_seasons,model_pair_absolute_differences_species_seasons,1, f"{var_title_list[0]} [{model[0]} - {model[1]} {free_nudged_pairs_species_seasons[model]}]",model, year,'abs.',season_list,'actual')
                levels1 = levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_actual_difference_species_seasons
                levels_list = [levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1 = cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_actual_difference_species_seasons
                cmap_list = [cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = cube_units_label
                cbar_units_list = [cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list = [l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift = True
                l_float = 0 ## will force ignore of float_dp_list
                float_dp_list = automate_rounding(levels_list,suggested_var_dp)
                if seasonal_only not in ('T', 'True', 'TRUE'):
                    plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,float_dp_list,hspace_val_diff,l_float)  
                else:
                    plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val_diff,l_float)  
        ## species seasons proportional differences
        for model,year_dictionaries in model_pair_actual_differences_species_seasons.items():
            for year, month_season_dictionaries in year_dictionaries.items():
                cube_list, title_list = make_model_model_title_lists(model_pair_proportional_differences_species_seasons,model_pair_absolute_differences_species_seasons,1, f"{var_title_list[0]} [{model[0]} - {model[1]} / {model[1]} {free_nudged_pairs_species_seasons[model]}]",model, year,'abs.', season_list,'proportional')
                levels1 = levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_proportional_difference_species_seasons
                levels_list = [levels1,levels2,levels3,levels4,levels5,levels6]
                cmap1 = cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_proportional_difference_species_seasons
                cmap_list = [cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
                cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = cbar_units5 = cbar_units6 = '%'
                cbar_units_list = [cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
                l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format_season
                l_sci_format_list = [l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
                l_reverse_lat_lon_shift = True
                l_float = 0
                float_dp_list = automate_rounding(levels_list,suggested_var_dp)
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


def read_and_calculate_species_cube(year,month,model_path,mode_setup,filepath_model_month,target_cube,var_units):
    '''
    Calculate dust species mass concentration from mode mass mixing ratios in stash items 'm01s00i431 to 436 IF i_mode_setup==2, or 10 (classic), else read modal stash 38500 to 503 and 38696
    '''
    warnings.filterwarnings("ignore", category=UserWarning, message="Unable to create instance of HybridHeightFactory. The source data contains no field(s) for 'orography'.")
    ilev = 0 ## unless otherwise defined, consider concentrations at surface
    mass_conc_total_file= ukl.Obtain_name(filepath_model_month,'17257') ## list of filenames with CLASSIC dust total (mu g m-3) - use single file if output, otherwise individual bin MMRs
    l_calculate_total=1
    if len(mass_conc_total_file)!=0: # use pre-calculated stash 17257
        dust_mass_conc_cube = iris.load(mass_conc_total_file)[0]
        if int(np.max(dust_mass_conc_cube.data))!=0: ## no need to calculate total from bin or mode values - just use total
            l_calculate_total=0
    if l_calculate_total==1: ## b/c total mass concentration 17257 not available/useful
        air_density,particle_density_of_air = calc_air_density_cube(filepath_model_month)
        if air_density.data.shape[0]==85 or air_density.data.shape[0]==86: ## pressure levels from surface, regardless of code structure
            air_density = air_density[ilev,:]
        mass_conc_cubes = {}
        if mode_setup=='2' or mode_setup=='10':
            mmr_stashcodes = {'mass_fraction_of_dust_ukmo_division_1_dry_aerosol_in_air': 'm01s00i431', 'mass_fraction_of_dust_ukmo_division_2_dry_aerosol_in_air': 'm01s00i432', 'mass_fraction_of_dust_ukmo_division_3_dry_aerosol_in_air': 'm01s00i433', 'mass_fraction_of_dust_ukmo_division_4_dry_aerosol_in_air': 'm01s00i434', 'mass_fraction_of_dust_ukmo_division_5_dry_aerosol_in_air': 'm01s00i435', 'mass_fraction_of_dust_ukmo_division_6_dry_aerosol_in_air': 'm01s00i436'}
            ###################################################################################################
            ## Convert modal number mixing ratio (i.e. volume mixing ratio) values into concentrations (cm-3)
            ## 3D fields, or read in where available - first 3 lines calculated regardless
            ###################################################################################################
            mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_model_month,stash))[0] for stash in mmr_stashcodes.values()])
            for icube, cube in enumerate(mmr_cubes_list):
                if cube.shape[0] == 86:
                    mmr_cubes_list[icube] = cube[1:, ...]
            for icube, cube in enumerate(mmr_cubes_list):
                if cube.shape[0] == 85:
                    mmr_cubes_list[icube] = cube[ilev,:]
            for cube in mmr_cubes_list:
                mcon = cube * air_density # 3D data
                if cube.long_name:
                    label = cube.long_name.replace('mass_fraction','mass_concentration', 1)
                    if label.endswith('in_air'):
                        label = label[:-7].strip()
                    mcon.long_name = label
                mcon.convert_units('ug.m-3')
                mcon.data ## to load the actual data
                mass_conc_cubes[label] = mcon
            dust_mass_conc_cube = sum(cube for cube in [mass_conc_cubes['mass_concentration_of_dust_ukmo_division_1_dry_aerosol'],mass_conc_cubes['mass_concentration_of_dust_ukmo_division_2_dry_aerosol'],mass_conc_cubes['mass_concentration_of_dust_ukmo_division_3_dry_aerosol'],mass_conc_cubes['mass_concentration_of_dust_ukmo_division_4_dry_aerosol'],mass_conc_cubes['mass_concentration_of_dust_ukmo_division_5_dry_aerosol'],mass_conc_cubes['mass_concentration_of_dust_ukmo_division_6_dry_aerosol']])
        elif mode_setup=='8': ## modal dust - conversion from kg.m-3 to ug.m-3; cubes have no original long_name and units have to be assigned. ait_ins dust not stashed
            ## Conditional behaviour depending on availability of concentration diagnostics (kg.m-3) - otherwise calculate using prognostic output (MMR)
            p = Path(filepath_model_month)
            path_exists = any(p.glob("m01s38i500"))
            if path_exists:
                mass_stashcodes = {'mass_concentration_dust_acc_sol': 'm01s38i500', 'mass_concentration_dust_cor_sol': 'm01s38i501', 'mass_concentration_dust_acc_ins': 'm01s38i502', 'mass_concentration_dust_cor_ins': 'm01s38i503'} ## actually in kg m-3
                mass_conc_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_model_month,stash))[0] for stash in mass_stashcodes.values()])
                mode_names = ['acc_sol','cor_sol','acc_ins','cor_ins']
                ilabel=0
                mass_conc_cubes={}
                for cube in mass_conc_cubes_list:
                    if cube.data.shape[0]==86:
                        cube.data = cube.data[1:, ...]  # removing first layer, which is an identical copy of the 2nd later - specified like this so shape matches pressure
                    if cube.data.shape[0]==85:
                        cube = cube[ilev,:]
                    cube.units ='kg.m-3'
                    label = 'mass_concentration_dust_{}'.format(mode_names[ilabel])
                    cube.convert_units('ug.m-3')
                    cube.data ## to load the actual data
                    cube.long_name = label
                    mass_conc_cubes[label] = cube
                    ilabel+=1
                dust_mass_conc_cube = sum(cube for cube in [mass_conc_cubes['mass_concentration_dust_acc_sol'],mass_conc_cubes['mass_concentration_dust_cor_sol'],mass_conc_cubes['mass_concentration_dust_acc_ins'],mass_conc_cubes['mass_concentration_dust_cor_ins']])
            else:
                ## more checks needed - temporary - b/c soluble dust modes sometimes not written out
                sub_path_exists = any(p.glob("m01s34i112"))
                if sub_path_exists: ## note section 34 prognostics have distinct naming convention to section 38 diagnostics - also inconsisent cube naming 'dry'
                    mmr_stashcodes = {'mass_fraction_of_dust_in_soluble_accumulation_mode_dry_aerosol_in_air': 'm01s34i112', 'mass_fraction_of_dust_in_soluble_coarse_mode_dry_aerosol_in_air': 'm01s34i118', 'mass_fraction_of_dust_in_insoluble_accumulation_mode_dry_aerosol_in_air': 'm01s34i123', 'mass_fraction_of_dust_in_insoluble_coarse_mode_dry_aerosol_in_air': 'm01s34i125'} 
                else:
                    mmr_stashcodes = {'mass_fraction_of_dust_in_insoluble_accumulation_mode_dry_aerosol_in_air': 'm01s34i123', 'mass_fraction_of_dust_in_insoluble_coarse_mode_dry_aerosol_in_air': 'm01s34i125'} 
                ###################################################################################################
                ## Convert modal number mixing ratio (i.e. volume mixing ratio) values into concentrations (cm-3)
                ## 3D fields, or read in where available - first 3 lines calculated regardless
                ###################################################################################################
                mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_model_month,stash))[0] for stash in mmr_stashcodes.values()])
                for icube, cube in enumerate(mmr_cubes_list):
                    if cube.shape[0] == 86:
                        mmr_cubes_list[icube] = cube[1:, ...]
                for icube, cube in enumerate(mmr_cubes_list):
                    if cube.shape[0] == 85:
                        mmr_cubes_list[icube] = cube[ilev,:]
                for cube in mmr_cubes_list:
                    mcon = cube * air_density # 3D data
                    if cube.long_name:
                        label = cube.long_name.replace('mass_fraction','mass_concentration', 1)
                        if label.endswith('in_air'):
                            label = label[:-7].strip()
                        if label.endswith('_dry_aerosol'):
                            label = label.replace('_dry_aerosol', '_aerosol')
                        mcon.long_name = label
                    mcon.convert_units('ug.m-3')
                    mcon.data ## to load the actual data
                    mass_conc_cubes[label] = mcon
                if sub_path_exists:
                    dust_mass_conc_cube = sum(cube for cube in [mass_conc_cubes['mass_concentration_of_dust_in_soluble_accumulation_mode_aerosol'],mass_conc_cubes['mass_concentration_of_dust_in_soluble_coarse_mode_aerosol'],mass_conc_cubes['mass_concentration_of_dust_in_insoluble_accumulation_mode_aerosol'],mass_conc_cubes['mass_concentration_of_dust_in_insoluble_coarse_mode_aerosol']])
                else: ## insoluble only
                    dust_mass_conc_cube = sum(cube for cube in [mass_conc_cubes['mass_concentration_of_dust_in_insoluble_accumulation_mode_aerosol'],mass_conc_cubes['mass_concentration_of_dust_in_insoluble_coarse_mode_aerosol']])
        elif mode_setup=='11': ## modal dust (sol/ins so all dust ins) - conversion from kg.m-3 to ug.m-3; cubes have no original long_name and units have to be assigned
            mass_stashcodes = {'mass_concentration_dust_acc_ins': 'm01s38i502', 'mass_concentration_dust_cor_ins': 'm01s38i503'} ## actually in kg m-3
            mass_conc_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_model_month,stash))[0] for stash in mass_stashcodes.values()])
            mode_names = ['acc_ins','cor_ins']
            ilabel=0
            mass_conc_cubes={}
            for cube in mass_conc_cubes_list:
                if cube.data.shape[0]==86:
                    cube.data = cube.data[1:, ...]  # removing first layer, which is an identical copy of the 2nd later - specified like this so shape matches pressure
                if cube.data.shape[0]==85:
                    cube = cube[ilev,:]
                cube.units ='kg.m-3'
                label = 'mass_concentration_dust_{}'.format(mode_names[ilabel])
                cube.convert_units('ug.m-3')
                cube.data ## to load the actual data
                cube.long_name = label
                mass_conc_cubes[label] = cube
                ilabel+=1
            dust_mass_conc_cube = sum(cube for cube in [mass_conc_cubes['mass_concentration_dust_acc_ins'],mass_conc_cubes['mass_concentration_dust_cor_ins']])
        elif mode_setup=='12': ## modal dust - gold standard, so inc. sup_cor - conversion from kg.m-3 to ug.m-3; cubes have no original long_name and units have to be assigned
            mass_stashcodes = {'mass_concentration_dust_acc_sol': 'm01s38i500', 'mass_concentration_dust_cor_sol': 'm01s38i501', 'mass_concentration_dust_acc_ins': 'm01s38i502', 'mass_concentration_dust_cor_ins': 'm01s38i503', 'mass_concentration_dust_sup_ins': 'm01s38i696'} ## actually in kg m-3
            mass_conc_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_model_month,stash))[0] for stash in mass_stashcodes.values()])
            mode_names = ['acc_sol','cor_sol','acc_ins','cor_ins','sup_ins']
            ilabel=0
            mass_conc_cubes={}
            for cube in mass_conc_cubes_list:
                if cube.data.shape[0]==86:
                    cube.data = cube.data[1:, ...]  # removing first layer, which is an identical copy of the 2nd later - specified like this so shape matches pressure
                if cube.data.shape[0]==85:
                    cube = cube[ilev,:]
                cube.units ='kg.m-3'
                label = 'mass_concentration_dust_{}'.format(mode_names[ilabel])
                cube.convert_units('ug.m-3')
                cube.data ## to load the actual data
                cube.long_name = label
                mass_conc_cubes[label] = cube
                ilabel+=1
            dust_mass_conc_cube = sum(cube for cube in [mass_conc_cubes['mass_concentration_dust_acc_sol'],mass_conc_cubes['mass_concentration_dust_cor_sol'],mass_conc_cubes['mass_concentration_dust_acc_ins'],mass_conc_cubes['mass_concentration_dust_cor_ins'],mass_conc_cubes['mass_concentration_dust_sup_ins']])
        dust_mass_conc_cube.data ## for both bin and modal
        dust_mass_conc_cube.rename('mass_concentration_of_dust')
    if dust_mass_conc_cube.shape != (144,192): ## assumed N96 grid
        dust_mass_conc_cube = regrid_cube(dust_mass_conc_cube,target_cube)
    dust_mass_conc_cube.data
    return(dust_mass_conc_cube)




def get_all_aerosol_species_concentration_model_data(model_paths,month_list,season_list,model_years,suite_ids,target_cube,mode_setups,var_cube_names,var_units):
    '''
    Read each year of model data and calculate seasonal means. Averaging happens elsewhere if l_average_model_years
    Calculates species mass concentration and inserts into dictionary structure
    here, species_all_models_seasons/months are nested dictionaries with keys representing suite-id (model), year (individual years) and month/season (specific to variable)
    '''
    species_all_models_months = dictionary_initialization(suite_ids,model_years,month_list) ## function to return empty nested dictionary with 3 levels
    species_all_models_seasons = dictionary_initialization(suite_ids,model_years,season_list)
    for imodel,model_path in enumerate(model_paths):
        print(imodel)
        model_years_local = model_years[imodel]
        suite_id = suite_ids[imodel]
        mode_setup = mode_setups[imodel]
        model_path = model_paths[imodel]
        for imodel_year, model_year in enumerate(model_years_local):  ## Read model data for EACH YEAR (or single year) for EACH MODEL
            for imonth,month in enumerate(month_list):
                print(month)
                filepath_model_month = model_path +'/'+model_year+'/'+model_year+month+'/'  ## Atomic-MASS extraction, with soft, symbolic links containing long-form stash identifiers
                print(filepath_model_month)
                species_cube = read_and_calculate_species_cube(model_year,month,model_path,mode_setup,filepath_model_month,target_cube,var_units)
                species_all_models_months[suite_id][model_year][month] = species_cube
                ## reneame month cubes
                species_all_models_months[suite_id][model_year][month].rename(var_cube_names[0])
            ## seasonal means so outside month loop
            print('Calculating seasonal means for '+model_path)
            ## DJF (month_list[0,1,11])
            species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[0]],species_all_models_months[suite_id][model_year][month_list[1]],species_all_models_months[suite_id][model_year][month_list[11]]])
            merged_cube_species_seasonal_subet = species_season_subset.merge_cube()
            species_all_models_seasons[suite_id][model_year]['Dec-Feb'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## MAM (month_list[2,3,4])
            species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[2]],species_all_models_months[suite_id][model_year][month_list[3]],species_all_models_months[suite_id][model_year][month_list[4]]])
            merged_cube_species_seasonal_subet = species_season_subset.merge_cube()
            species_all_models_seasons[suite_id][model_year]['Mar-May'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## JJA (month_list[5,6,7])
            species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[5]],species_all_models_months[suite_id][model_year][month_list[6]],species_all_models_months[suite_id][model_year][month_list[7]]])
            merged_cube_species_seasonal_subet = species_season_subset.merge_cube()
            species_all_models_seasons[suite_id][model_year]['Jun-Aug'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## SON (month_list[8,9,10])
            species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[8]],species_all_models_months[suite_id][model_year][month_list[9]],species_all_models_months[suite_id][model_year][month_list[10]]])
            merged_cube_species_seasonal_subet = species_season_subset.merge_cube()
            species_all_models_seasons[suite_id][model_year]['Sep-Nov'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## Oct-Mar (month_list[0,1,2,9,10,11])
            #species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[0]],species_all_models_months[suite_id][model_year][month_list[1]],species_all_models_months[suite_id][model_year][month_list[2]],species_all_models_months[suite_id][model_year][month_list[9]],species_all_models_months[suite_id][model_year][month_list[10]],species_all_models_months[suite_id][model_year][month_list[11]]])
            #species_all_models_seasons[suite_id][model_year]['Oct-Mar'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## Apr-Sep (month_list[3,4,5,6,7,8])
            #species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[3]],species_all_models_months[suite_id][model_year][month_list[4]],species_all_models_months[suite_id][model_year][month_list[5]],species_all_models_months[suite_id][model_year][month_list[6]],species_all_models_months[suite_id][model_year][month_list[7]],species_all_models_months[suite_id][model_year][month_list[8]]])
            #species_all_models_seasons[suite_id][model_year]['Apr-Sep'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## Sep-Feb (month_list[0,1,8,9,10,11])
            species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[0]],species_all_models_months[suite_id][model_year][month_list[1]],species_all_models_months[suite_id][model_year][month_list[8]],species_all_models_months[suite_id][model_year][month_list[9]],species_all_models_months[suite_id][model_year][month_list[10]],species_all_models_months[suite_id][model_year][month_list[11]]])
            merged_cube_species_seasonal_subet = species_season_subset.merge_cube()
            species_all_models_seasons[suite_id][model_year]['Sep-Feb'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## Mar-Aug (month_list[2,3,4,5,6,7,8])
            species_season_subset = CubeList([species_all_models_months[suite_id][model_year][month_list[2]],species_all_models_months[suite_id][model_year][month_list[3]],species_all_models_months[suite_id][model_year][month_list[4]],species_all_models_months[suite_id][model_year][month_list[5]],species_all_models_months[suite_id][model_year][month_list[6]],species_all_models_months[suite_id][model_year][month_list[7]]])
            merged_cube_species_seasonal_subet = species_season_subset.merge_cube()
            species_all_models_seasons[suite_id][model_year]['Mar-Aug'] = merged_cube_species_seasonal_subet.collapsed('time',iris.analysis.MEAN)
            ## rename season cubes
            for iseason, season in enumerate(season_list):
                species_all_models_seasons[suite_id][model_year][season].rename(var_cube_names[0])
    return(species_all_models_months, species_all_models_seasons)


### Following functions are identical between SO4, OC, BC species mass concentrations
### but require functions called here relative to aerosol.evaluation.tookit location

def get_obs_ilat_ilon_lists_for_plotting(month_season_list,df_unique_and_averaged_observations_all_years):
    '''
    Subset observational pandas dataframe according to values in month_season_list
    Returns observational subsets as list, along with lists of lists of ilat and ilon values where observation data exists for that month_season value
    '''
    # dataframe subset determined by month or season value
    obs_subset_0 = df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[0]]
    obs_subset_1 = df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[1]]
    obs_subset_2 = df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[2]]
    obs_subset_3 = df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[3]]
    obs_subset_4 = df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[4]]
    obs_subset_5 = df_unique_and_averaged_observations_all_years[df_unique_and_averaged_observations_all_years['month_season']==month_season_list[5]]
    obs_subsets = [obs_subset_0,obs_subset_1,obs_subset_2,obs_subset_3,obs_subset_4,obs_subset_5] # list of lists
    # ilat/ilon - needed for overplotting obs - ilev extension could be added here in future
    obs_ilat_list_0 = obs_subset_0['ilat'].astype(int).tolist()
    obs_ilon_list_0 = obs_subset_0['ilon'].astype(int).tolist()
    obs_ilat_list_1 = obs_subset_1['ilat'].astype(int).tolist()
    obs_ilon_list_1 = obs_subset_1['ilon'].astype(int).tolist()
    obs_ilat_list_2 = obs_subset_2['ilat'].astype(int).tolist()
    obs_ilon_list_2 = obs_subset_2['ilon'].astype(int).tolist()
    obs_ilat_list_3 = obs_subset_3['ilat'].astype(int).tolist()
    obs_ilon_list_3 = obs_subset_3['ilon'].astype(int).tolist()
    obs_ilat_list_4 = obs_subset_4['ilat'].astype(int).tolist()
    obs_ilon_list_4 = obs_subset_4['ilon'].astype(int).tolist()
    obs_ilat_list_5 = obs_subset_5['ilat'].astype(int).tolist()
    obs_ilon_list_5 = obs_subset_5['ilon'].astype(int).tolist()
    obs_ilat_list = [obs_ilat_list_0,obs_ilat_list_1,obs_ilat_list_2,obs_ilat_list_3,obs_ilat_list_4,obs_ilat_list_5]
    obs_ilon_list = [obs_ilon_list_0,obs_ilon_list_1,obs_ilon_list_2,obs_ilon_list_3,obs_ilon_list_4,obs_ilon_list_5]
    return(obs_subsets,obs_ilat_list,obs_ilon_list)






def make_model_lists_w_obs_diffs(model_nested_dictionary,log_SNMB_dictionary,log_RMSE_dictionary,log_pearson_dictionary,supertitle,model,year,obs_ilat_list,obs_ilon_list,obs_subset,value_to_marker_mapping,free_or_nudged_text,month_season_list):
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
    cube_list = []
    title_list = []
    obs_diff_list = []
    obs_marker_list = []
    for imonth_season, month_season in enumerate(month_season_list):
        cube_local = model_nested_dictionary[model][year][month_season]
        ## Test cube shape
        if cube_local.data.shape[0] == 85 or cube_local.data.shape[0] == 86:
            cube_local = cube_local[0,:]
        cube_list.append(cube_local)
        ## Sometimes no values, so do not print if missing
        if month_season in log_SNMB_dictionary[model][year]:
            # RMSE and Pearson sometimes 'None'
            if log_RMSE_dictionary[model][year][month_season]!=None:
                title = (f"[{month_season}]  \n" f"$SNMB_{{\\log_{{10}}}}$: {np.round(log_SNMB_dictionary[model][year][month_season], 1)}, " f"$RMSE_{{\\log{{10}}}}$: {np.round(log_RMSE_dictionary[model][year][month_season], 1)}, " f"$Pearson_{{\\log{{10}}}}$: {np.round(log_pearson_dictionary[model][year][month_season], 2)}")
            else:
                title = (f"[{month_season}]  \n" f"$SNMB_{{\\log{{10}}}}$: {np.round(log_SNMB_dictionary[model][year][month_season], 1)}, " f"$RMSE_{{\\log{{10}}}}$: N/A, $Pearson_{{\\log{{10}}}}$: N/A")
        else:
            title = (f"[{month_season}]  \n")
        title_list.append(title)
        obs_diff_list.append(cube_local.data[obs_ilat_list[imonth_season],obs_ilon_list[imonth_season]] - obs_subset[imonth_season]['value'].tolist())
        obs_marker_list.append([value_to_marker_mapping[value] for value in obs_subset[imonth_season]['proportion_of_years'].tolist()])
    title_list.append(supertitle)
    return(cube_list,title_list,obs_diff_list,obs_marker_list)


def make_model_title_lists_scatter(model_nested_dictionary,obs_df,unique_month_season_list):
    '''
    Collate lists of data for plotting model vs obs scatter
    uses first 4 month_season items only (assumed seasons)

    model_nested_dictionary has levels 1) model name, 2) year, 3) month_season, 4) N96 data cube
    other dictionaries have identical structure for first 2 levels (month_season removed)) and final level has single value, not cube
    model and year are passed so correct cubes and error metrics can be accessed
    list of scatterplot titles returned

    obs data is pandas dataframe with same naming as month_season (used for error calculations)

    unique_month_season_list used to avoid duplication of month_season averages in error calculations for titles
    '''
    ## use of error metrics with same dictionary structure as model data
    log_SNMB_dictionary_no_month_season, log_RMSE_dictionary_no_month_season, log_pearson_dictionary_no_month_season = calculate_station_error_metrics_all_models_ignore_month_season(obs_df,model_nested_dictionary,unique_month_season_list)
    title_list = []
    ## RMSE values long and large, so round
    for model,year_dictionaries in model_nested_dictionary.items():
        for year, month_season_dictionaries in year_dictionaries.items():
            if log_RMSE_dictionary_no_month_season[model][year]!=None:
                log_RMSE_dictionary_no_month_season[model][year] = round_to_2_sig_figs_or_2_non_zero([log_RMSE_dictionary_no_month_season[model][year]])[0]
                title = (f"{model} vs Combined obs. data \n" f"$SNMB_{{\\log{{10}}}}$: {np.round(log_SNMB_dictionary_no_month_season[model][year], 1)}, " f"$RMSE_{{\\log{{10}}}}$: {log_RMSE_dictionary_no_month_season[model][year]}, " f"$Pearson_{{\\log{{10}}}}$: {np.round(log_pearson_dictionary_no_month_season[model][year], 2)}")
            else:
                title = (f"[{model}] vs Combined obs. data \n" f"$SNMB_{{\\log{{10}}}}$: {np.round(log_SNMB_dictionary_no_month_season[model][year], 1)}, " f"$RMSE_{{\\log{{10}}}}$: N/A, $Pearson_{{\\log{{10}}}}$: N/A")
            title_list.append(title)
    return(title_list)




def make_model_model_title_lists(model_nested_dictionary,model_nested_dictionary_metric,accuracy,supertitle,model,year,diff_type_text,month_season_list,actual_or_proportional):
    '''
    Returns lists of lists of cubes and titles for plotting uses only
    '''
    cube_list = []
    title_list = []
    for imonth_season, month_season in enumerate(month_season_list):
        cube_local = model_nested_dictionary[model][year][month_season]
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
    levels1 = levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks # chaining assignments
    levels_list = [levels1,levels2,levels3,levels4,levels5,levels6]
    cmap1 = cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap
    cmap_list = [cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = ' '
    cbar_units5 = cbar_units6 = var_units
    cbar_units_list = [cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format
    l_sci_format_list = [l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    float_dp_list = automate_rounding(levels_list,suggested_var_dp) ## Function automates increment of dp's until no repetition, or reaches 3 dp (max size available)
    return(levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list)


def prepare_bias_lists_shared_cbar(obs_diff_list,even_levels_needed,extreme_value_for_diffs,l_sci_format,var_title_text,model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp,var_units):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model bias figures
    '''
    min_obs_diff = 1e9
    max_obs_diff = -1e9
    for imonth in np.arange(len(obs_diff_list)):  ## shared colorbars across all months here
        ## some months contain no obs, so empty obs_diff_list
        if len(obs_diff_list[imonth])==0 :
            min_local = 1e9
            max_local= -1e9
        else:
            min_local = np.min(obs_diff_list[imonth])
            max_local = np.max(obs_diff_list[imonth])
        if min_local<min_obs_diff:
            min_obs_diff = min_local
        if max_local>max_obs_diff:
            max_obs_diff = max_local
    if min_obs_diff>0 or max_obs_diff<0: ## unidirectional colorbar
        colorbar_ticks_obs_difference,cmap_obs_difference = get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_unidirectional(1),0,even_levels_needed,extreme_value_for_diffs) ## power==1
    else:
        colorbar_ticks_obs_difference,cmap_obs_difference = get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_divergent(1,np.abs(min_obs_diff),np.abs(max_obs_diff)),0,even_levels_needed,extreme_value_for_diffs)
    levels1 = levels2 = levels3 = levels4 = levels5 = levels6 = colorbar_ticks_obs_difference
    levels_list = [levels1,levels2,levels3,levels4,levels5,levels6]
    cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = ' '
    cbar_units5 = cbar_units6 = 'Model - obs. ('+var_units+')'
    cmap1 = cmap2 = cmap3 = cmap4 = cmap5 = cmap6 = cmap_obs_difference
    cmap_list = [cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 = l_sci_format5 = l_sci_format6 = l_sci_format
    l_sci_format_list = [l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    title_list[6] = var_title_text+' bias  ['+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+']' ## replacing overarching figure supertitle from earlier plot
    float_dp_list = automate_rounding(levels_list,suggested_var_dp)
    return(levels_list,cmap_list,l_sci_format_list,title_list,float_dp_list)




def prepare_overlay_plot_distinct_cbar(colorbar_ticks_a, colorbar_ticks_b, cmap_a, cmap_b, var_units_a, var_units_b, l_sci_format_a, l_sci_format_b, suggested_var_dp_a, suggested_var_dp_b):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model overlaid with observation data figures, where 2 distinct colorbars are needed
    '''
    levels1 = levels2 = levels3 = levels4 = colorbar_ticks_a
    levels5 = levels6 = colorbar_ticks_b
    levels_list = [levels1, levels2, levels3, levels4, levels5, levels6]
    levels_list_subset_a = [levels1, levels2, levels3, levels4]
    levels_list_subset_b = [levels5, levels6]
    float_dp_list_a = automate_rounding(levels_list_subset_a,suggested_var_dp_a)
    float_dp_list_b = automate_rounding(levels_list_subset_b,suggested_var_dp_b)
    float_dp_list = float_dp_list_a + float_dp_list_b
    cmap1 = cmap2 = cmap3 = cmap4 = cmap_a
    cmap5 = cmap6 = cmap_b
    cmap_list = [cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    cbar_units1 = cbar_units2 = cbar_units3 = cbar_units4 = ' ' # var_units_a
    cbar_units5 = cbar_units6 = var_units_b
    cbar_units_list = [cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4 =  l_sci_format_a
    l_sci_format5 = l_sci_format6 = l_sci_format_b
    l_sci_format_list = [l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    return(levels_list, cmap_list, cbar_units_list, l_sci_format_list, float_dp_list)


def prepare_bias_lists_distinct_cbar(obs_diff_list,even_levels_needed,extreme_value_for_diffs,l_sci_format_a,l_sci_format_b,var_title_text,model,suite_id_to_free_or_nudged_mapping,year,title_list,suggested_var_dp_a,suggested_var_dp_b,var_units):
    '''
    Returns lists or lists of lists of colorbar options for 3x2 model bias figures, where 2 distinct colorbars are needed
    '''
    ## first 4 figures
    min_obs_diff = 1e9
    max_obs_diff = -1e9
    for imonth in np.arange(len(obs_diff_list)-2):  ## shared colorbars across all months except final 2
        ## some months contain no obs, so empty obs_diff_list
        if len(obs_diff_list[imonth])==0 :
            min_local = 1e9
            max_local= -1e9
        else:
            min_local = np.min(obs_diff_list[imonth])
            max_local = np.max(obs_diff_list[imonth])
        if min_local<min_obs_diff:
            min_obs_diff = min_local
        if max_local>max_obs_diff:
            max_obs_diff = max_local
    if min_obs_diff>0 or max_obs_diff<0:
        colorbar_ticks_obs_difference_a,cmap_obs_difference_a = get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_unidirectional(1),0,even_levels_needed,extreme_value_for_diffs) ## power==1 as appropriate for bias figures, 8 levels, returned as 8 
    else:
        colorbar_ticks_obs_difference_a,cmap_obs_difference_a = get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_divergent(1,np.abs(min_obs_diff),np.abs(max_obs_diff)),0,even_levels_needed-1,extreme_value_for_diffs) ## 7 ticks returned as 13 w/ 0 centre, 0 extreme
    ## final 2 figures
    min_obs_diff = 1e9
    max_obs_diff = -1e9
    for imonth in (np.arange(2)+4):  ## shared colorbars across all months except final 2
        ## some months contain no obs, so empty obs_diff_list
        if len(obs_diff_list[imonth])==0 :
            min_local = 1e9
            max_local= -1e9
        else:
            min_local = np.min(obs_diff_list[imonth])
            max_local = np.max(obs_diff_list[imonth])
        if min_local<min_obs_diff:
            min_obs_diff = min_local
        if max_local>max_obs_diff:
            max_obs_diff = max_local
    if min_obs_diff>0 or max_obs_diff<0:
        colorbar_ticks_obs_difference_b,cmap_obs_difference_b = get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_unidirectional(1),0,even_levels_needed,extreme_value_for_diffs) ## power==1 as appropriate for bias figures, 8 levels, returned as 8 
    else:
        colorbar_ticks_obs_difference_b,cmap_obs_difference_b = get_cbar_limits(min_obs_diff,max_obs_diff,assign_power_divergent(1,np.abs(min_obs_diff),np.abs(max_obs_diff)),0,even_levels_needed-1,extreme_value_for_diffs) ## 7 ticks returned as 13 w/ 0 centre, 0 extreme
    levels1 = levels2 = levels3 = levels4 = colorbar_ticks_obs_difference_a
    levels5 = levels6 = colorbar_ticks_obs_difference_b
    levels_list = [levels1,levels2,levels3,levels4,levels5,levels6]
    levels_list_subset_a = [levels1, levels2, levels3, levels4]
    levels_list_subset_b = [levels5, levels6]
    float_dp_list_a = automate_rounding(levels_list_subset_a,suggested_var_dp_a)
    float_dp_list_b = automate_rounding(levels_list_subset_b,suggested_var_dp_b)
    float_dp_list = float_dp_list_a + float_dp_list_b
    cmap1 = cmap2 = cmap3 = cmap4 = cmap_obs_difference_a
    cmap5 = cmap6 = cmap_obs_difference_b
    cmap_list = [cmap1,cmap2,cmap3,cmap4,cmap5,cmap6]
    l_sci_format1 = l_sci_format2 = l_sci_format3 = l_sci_format4  = l_sci_format_a
    l_sci_format5 = l_sci_format6 = l_sci_format_b
    l_sci_format_list = [l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6]
    title_list[6] = var_title_text+' bias  ['+model+' '+suite_id_to_free_or_nudged_mapping[model]+' '+year+']' ## replacing overarching figure supertitle from simple map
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
    weights_area = np.zeros((nlat,nlon))
    latr = np.deg2rad(lat_list)
    for ilon in np.arange(nlon):
        weights_area[:,ilon] = np.cos(latr)
    weights_mean = np.mean(weights_area)
    weights_rescaled = weights_area/weights_mean
    model_pairs = itertools.combinations(model_dictionary.keys(), 2)  ## NOTE, iteration tools are exhausted after single use, so need to be remade each time
    model_pair_absolute_differences = {}
    for model1, model2 in model_pairs:
        model_pair_absolute_differences[(model1,model2)] = {}
        model1_data = model_dictionary[model1]
        model2_data = model_dictionary[model2]
        for year1, months_or_seasons_model1 in model1_data.items(): ## year strings for models may already be multi-year
            for year2, months_or_seasons_model2 in model2_data.items():
                year_pair = f"{year1}_vs_{year2}"
                if year_pair not in model_pair_absolute_differences[(model1,model2)]:
                    model_pair_absolute_differences[(model1,model2)][year_pair] = {}
                for month_season in month_or_season_list:
                    cube_model1 = months_or_seasons_model1[month_season]
                    cube_model2 = months_or_seasons_model2[month_season]
                    absolute_difference_cube = np.abs(cube_model1.data - cube_model2.data)
                    weighted_difference = np.sum(absolute_difference_cube*weights_rescaled)/(nlat*nlon)
                    if month_season not in model_pair_absolute_differences[(model1,model2)][year_pair]:
                        model_pair_absolute_differences[(model1,model2)][year_pair][month_season] = []
                    model_pair_absolute_differences[(model1,model2)][year_pair][month_season].append(weighted_difference)
    return(model_pair_absolute_differences)




def get_pair_actual_and_proportional_differences(dictionary_all_models_months_seasons_forced_averaged_years,month_season_list,free_or_nudged):
    '''
    Takes a 3 level dictionary containing cubes (multi-year averaging enforced here)
    Returns cubes of differences in model pairs as dictionary with same structure, where model pairs replaces model items
    '''
    free_nudged_pairs = {}
    models=list(dictionary_all_models_months_seasons_forced_averaged_years.keys()) ## any nested dictionary will do. Used for model indexing (idx1, idx2) to access corresponding nested dictionary levels
    model_pairs = itertools.combinations(dictionary_all_models_months_seasons_forced_averaged_years.keys(), 2)
    for model1, model2 in model_pairs:
        idx1, idx2 = models.index(model1), models.index(model2)
        combined_string = f"{free_or_nudged[idx1]}_vs_{free_or_nudged[idx2]}"
        free_nudged_pairs[(model1,model2)] = combined_string
    model_pairs = itertools.combinations(dictionary_all_models_months_seasons_forced_averaged_years.keys(), 2) 
    ## empty dictionaries to contain nested elements
    model_pair_actual_differences = {}
    model_pair_proportional_differences = {}
    ####################################################################################
    ## Calculate model pair actual differences and proportional differences
    ## and store in nested dictionaries - also calculate minimum medians for colorbars
    ####################################################################################
    minimum_median_for_actual_difference = 1e9
    minimum_median_for_proportional_difference = 1e9
    for model1, model2 in model_pairs:
        model_pair_actual_differences[(model1, model2)] = {}
        model_pair_proportional_differences[(model1, model2)] = {}
        model1_data = dictionary_all_models_months_seasons_forced_averaged_years[model1]
        model2_data = dictionary_all_models_months_seasons_forced_averaged_years[model2]
        for year1, months_seasons_model1 in model1_data.items():
            for year2, months_seasons_model2 in model2_data.items():
                year_pair = f"{year1}_vs_{year2}"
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
                        minimum_median_for_actual_difference = np.median(np.abs(actual_difference_cube.data))
                        #print(f"new minimum for actual difference median: {minimum_median_for_actual_difference}")
                    if np.median(np.abs(proportional_difference_cube.data))<=minimum_median_for_proportional_difference:
                        minimum_median_for_proportional_difference = np.median(np.abs(proportional_difference_cube.data))
                        #print(f"new minimum for proportional difference median: {minimum_median_for_proportional_difference}")
                    # Store the cubes in the nested dictionary at deepest level
                    model_pair_actual_differences[(model1, model2)][year_pair][month_season] = actual_difference_cube
                    model_pair_proportional_differences[(model1, model2)][year_pair][month_season] = proportional_difference_cube
    return(model_pair_actual_differences,model_pair_proportional_differences,minimum_median_for_actual_difference,minimum_median_for_proportional_difference,free_nudged_pairs)


def get_cbar_using_ratio_range_to_median_of_diff(dictionary_model_pair_differences,minimum_median_diff,extreme_variable_values_expected,nticks,alternative_cmap):
    '''
    Automate colorbar features using properties of model pair differences
    '''
    min_difference,max_difference = get_min_max_from_nested_dictionary(dictionary_model_pair_differences,extreme_variable_values_expected)
    range_of_difference = max_difference - min_difference
    ratio_difference_median_to_range = minimum_median_diff / range_of_difference *100
    ## assign power values, and calculate colorbar ticks accordingly. cmap will be unidirectional or divergent depending on values to be plotted
    if min_difference > 0 or max_difference < 0: # unidirectional colorbar required
        colorbar_ticks_diff,cmap_diff = get_cbar_limits(min_difference,max_difference,assign_power_unidirectional(ratio_difference_median_to_range),alternative_cmap,nticks,extreme_variable_values_expected)
    else:
        colorbar_ticks_diff,cmap_diff = get_cbar_limits(min_difference,max_difference,assign_power_divergent(ratio_difference_median_to_range,np.abs(min_difference),np.abs(max_difference)),alternative_cmap,nticks,extreme_variable_values_expected)
    return(colorbar_ticks_diff,cmap_diff)





if __name__ == "__main__": #If called from the command line as a script then run the "main" function
        main()























































