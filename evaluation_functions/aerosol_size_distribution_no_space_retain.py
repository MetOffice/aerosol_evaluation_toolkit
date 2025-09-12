#!/use/bin/python

## Plot aerosol size distribution data at comparable to ground station observations (GASSP)


############################################################################################################################################################
## Plotting logicals split main code into 4 distinct sections, based on
##
## a) namelist item: comparison_type (1st and 2nd sections are !='model_obs', whilst 3rd and 4th are =='model_obs')
##
## For 'model_model' and 'model_model_obs' size distribution figures will both plot *all* models vs observed values - *without* modes, nor bins overlaid
## whereas 'model_obs' figures will plot *single* model vs observed values - *with* modes and bins if contributions are significant
##
## b)  namelist item: l_average_obs_years cases 
## (1st and 3rd cases deal with observations that have been averaged over at least 2 years, 2nd and 4th have no averaging of observations)
##
############################################################################################################################################################


# ----------------------------------------------------------------------------------------------------------------------------------------------------------
#  one of the key scripts that can be run from the command line or slurm batch script, via the DRIVER script (github_root_dir/DRIVER_aerosol_evaluation_toolkit_***.sh)
# ----------------------------------------------------------------------------------------------------------------------------------------------------------


import numpy as np
import iris
import matplotlib.pyplot as plt
import math ## for exponential -- not currently used
import matplotlib as mp ## specify plotting features
import os  ## directory structures / read files / search for GASSP data
from netCDF4 import Dataset as nd
import importlib # necessary to read namelist dictionary
from IPython import embed ## not currently used
import pandas as pd
import gc ## garbage collection to purge unused memory 
import seaborn as sns ## palette colors
import sys
from pathlib import Path
import matplotlib.backends.backend_pdf ## for saving all figures into single pdf
## from mpl_toolkits.basemap import Basemap # basemap package superceded by cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import warnings ## to suppress duplicate 'missing orography' warnings
from iris.warnings import IrisUserWarning
from iris.warnings import IrisVagueMetadataWarning


## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))


## TEMPORARY FOR TESTING CODE
sys.path.append('//data/users/leighton.regayre/aerosol_evaluation/')
## change [from aerosol_evaluation_toolkit] to [from ..aerosol_evaluation_toolkit] in all lines below, or back for further testing
## END TEMPORARY

from aerosol_evaluation_toolkit.utilities.read_write_save import make_path
from aerosol_evaluation_toolkit.utilities.calculate_air_density import * ## 'calc_air_density_cube', 'calc_air_density_cube_regrid' - convert number mixing ratio to number concentration
from aerosol_evaluation_toolkit.utilities.calculate_mode_diameters import * ## define species densities, 'calc_diameters_i_mode_setup_X', 'calc_diameters_i_mode_setup_X_regrid' 
from aerosol_evaluation_toolkit.utilities.calculate_mode_number_concentration import * ## 'calc_N_conc_i_mode_setup_X', 'calc_N_conc_i_mode_setup_X_regrid'
from aerosol_evaluation_toolkit.utilities.lognormal_functions import * ## for size distributions and N3, N50, etc. 
from aerosol_evaluation_toolkit.utilities.calculate_N_conc_greater_than_X import * ## N3, N50, etc. 'calculate_mode_Nx', 'calculate_mode_6bin_Nx'
from aerosol_evaluation_toolkit.utilities.calculate_dust_6bin_number_concentration import * ## number concentration (cm-3) of dust 'calculate_dust_6bin_N_conc', 'calculate_dust_6bin_N_conc_regrid'
from aerosol_evaluation_toolkit.utilities.get_lat_lon import * ## lat and lon cube indices from observation data lat/lon values, also 'example_N96_lat_lon'
## import ..aerosol_evaluation_toolkit.utilities.regional_markers as regional_markers # 'get_marker_index' -- needed for scatterplots
from aerosol_evaluation_toolkit.utilities.read_namelist_mod import read_namelist ## Function to read namelist dictionary using path


## tt tt
##def main():

# Read in the namelist - user based information
work_dir= 'aerosol_evaluation_toolkit'  ## '.' required here so namelist module can be read using importlib, within the 'read_namelist' function
namelist_prefix_dir = 'namelists'
namelist_str = 'namelist_aerosol_evaluation_toolkit_symbolic_link' ## .py' ## matches the soft, symbolic link name - will remain unchanged by the user -- without '.py' because read in as a function
(namelist_outputs) = read_namelist(work_dir,namelist_prefix_dir,namelist_str) ## This read_namelist function is local to aerosol_evaluation_toolkit and not the high-level version w/in useful_common_routines
## namelist_outputs contians user-specified information about aerosol evaluation preferences
github_root_path= namelist_outputs['github_root_path'][0] ## location of github repository, used as base to locate observational data (from repository)
model_version= namelist_outputs['model_version']  ## list of free text elements describing suite(s)
model_paths = namelist_outputs['model_paths'] ## list of paths to model directories where monthly mean output stored (atomic output, then within year folders using link script)
suite_ids = namelist_outputs['suite_ids'] ## list of model suite-ids - the u-'xxnnn' items that describe suites
nmodels= len(model_paths)
model_years=namelist_outputs['model_years'] ## list of list(s) of model years to be processed for each model
observation_years=namelist_outputs['observation_years'] ## single list of observation years to be processed
obs_type=namelist_outputs['obs_type'][0] ## e.g. 'station_data' -- currently the only viable type
l_average_model_years= namelist_outputs['l_average_model_years'] ## True/False to indicate if specific model output requires average prior to plotting 
comparison_type=namelist_outputs['comparison_type'][0] ## single element read from a list - options are 'model_obs', 'model_model' or 'model_model_obs'
free_or_nudged= namelist_outputs['free_or_nudged'] ## list of descriptors for figure legends
root_plot_path=namelist_outputs['root_plot_path'][0]
grid_resolutions=namelist_outputs['grid_resolution']
mode_setups = namelist_outputs['i_mode_setup'] 
## if any of the grid_resolutions list are not N96, an example target N96 cube will be used (later, where model data read) for regridding
## but as this target cube is passed into function to collate model data, it is read regardless, so outside test statement
if any(x != 'N96' for x in grid_resolutions):
    print('Need to regrid detected')


warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
warnings.filterwarnings("ignore", category=UserWarning, message="Unable to create instance of HybridHeightFactory. The source data contains no field(s) for 'orography'.")
warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
separator = '.'  # Custom separator for relative location identification (github requirement)
target_path = os.path.join(work_dir, "target_cubes").replace(separator, '/') ## need '.' between folders to access relative to github root
# Suppress specific Iris warnings
## define colors to be used for plotting
color_tracker_year_list=[]
for imodel in np.arange(nmodels):
    if l_average_model_years[imodel]:
        color_tracker_year_list.append('1')
    else:
        color_tracker_year_list.append(model_years[imodel])


total_years = sum(len(sublist) for sublist in color_tracker_year_list)
if total_years>10:
    model_colors = sns.color_palette('tab20', n_colors=total_years) ## maximum number of contrasing colors needed for this set of model year combinations, accounting for l_average_model_years
else:
    model_colors = sns.color_palette('tab10', n_colors=total_years)


## Define features of this series of figures - needed for plot directory and filename
for model_name_local,model_version_local in zip(suite_ids,model_version):
    try:
        model_file_names_combined
    except:
        model_file_names_combined=model_name_local+'_'+model_version_local
    else:
        model_file_names_combined+='_AND_'+model_name_local+'_'+model_version_local


if len(observation_years) > 1:
    obs_file_str=observation_years[0]+'_'+observation_years[-1] ## text to span the range of model years, so all output files in same folder - created using obs_year_str
else:
    obs_file_str=observation_years[0]





## def 



model_file_str= get_model_year_str(model_years,nmodels)
plot_dir= root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/' #obs_'+obs_file_str+'_vs_models_'+model_file_str+'/'
if not os.path.exists(plot_dir):
    make_path(plot_dir) ## only tries to make path and passes if exception raised due to prior


filename_out= plot_dir+'NSD_obs_'+obs_file_str+'_vs_'+model_file_names_combined+'_'+model_file_str+'.pdf'
pdf= matplotlib.backends.backend_pdf.PdfPages(filename_out)
month_list=['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec'] ## currently all months for all years (if multiple, or averaged) but may be distilled
month_list_titles=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
month_indices=range(0,11)
nmonths = len(month_list)
# 6 dust bins - only used where mode_setup=='2' (classic)
nbin=6
bin_sigma_list=[1.59,1.59,1.59,2.0,2.0,2.0] ## Assumed bin widths (for merging with modal structure)
bin_median_radii = [0.112/2,0.356/2,1.12/2,3.56/2,11.2/2,35.6/2] ## 6 bin radii (um) - again, may change. Values here from table 3 of AJones doc 'Dust_CLASSIC_into_modes.doc'
#############################################################################################
## Specify mode widths and according to ukca_mode_setup.F90
## These default values are for imode_setup==2, with options for 8 and 11 included
## Mode_sigmas is a dictionary with keys (desriptors) for each mode with associated values
#############################################################################################

## NEW NEW - mode mode_setup 10, 12 added - also added comments spanning mode_choice and mode_solubility from ukca_mode_setup.F90
## mode choice [1,1,1,1,1,0,0,0] -- soluble modes [1,1,1,1,0,0,0,0] -- widths [1.59,1.59,1.40,2.0,1.59,1.59,2.0,1.8]
mode_configurations = {2: {'mode_sigmas': {'soluble_nucleation': 1.59,'soluble_aitken': 1.59,'soluble_accumulation': 1.4,'soluble_coarse': 2.0,'insoluble_aitken': 1.59}, 'mode_names': ['soluble_nucleation', 'soluble_aitken', 'soluble_accumulation', 'soluble_coarse', 'insoluble_aitken'], 'mode_colors': ['palegreen','skyblue','pink','indianred','darkgoldenrod']},
## mode_choice [1,1,1,1,1,1,1,0] -- soluble modes [1,1,1,1,0,0,0,0] -- widths [1.59,1.59,1.40,2.0,1.59,1.59,2.0,1.8]
8: {'mode_sigmas': {'soluble_nucleation': 1.59,'soluble_aitken': 1.59,'soluble_accumulation': 1.4,'soluble_coarse': 2.0, 'insoluble_aitken': 1.59}, 'mode_names': ['soluble_nucleation', 'soluble_aitken', 'soluble_accumulation', 'soluble_coarse', 'insoluble_aitken', 'insoluble_accumulation', 'insoluble_coarse'], 'mode_colors': ['palegreen','skyblue','pink','indianred','darkgoldenrod','red','orange']},
## mode_choice [1,1,1,1,1,0,0,0] -- soluble modes [1,1,1,1,0,0,0,0] -- widths [1.59,1.59,1.40,2.0,1.59,1.59,2.0,1.8]
10: {'mode_sigmas': {'soluble_nucleation': 1.59,'soluble_aitken': 1.59,'soluble_accumulation': 1.4,'soluble_coarse': 2.0, 'insoluble_aitken': 1.59}, 'mode_names': ['soluble_nucleation', 'soluble_aitken', 'soluble_accumulation', 'soluble_coarse', 'insoluble_aitken'], 'mode_colors': ['palegreen','skyblue','pink','indianred','darkgoldenrod']},
## mode_choice [1,1,1,1,0,1,1,0] -- soluble modes [1,1,1,1,0,0,0,0] -- widths [1.59,1.59,1.40,2.0,1.59,1.59,2.0,1.8]
11: {'mode_sigmas': {'soluble_nucleation': 1.59,'soluble_aitken': 1.59,'soluble_accumulation': 1.4,'soluble_coarse': 2.0,'insoluble_accumulation': 1.59, 'insoluble_coarse': 2.0}, 'mode_names': ['soluble_nucleation', 'soluble_aitken', 'soluble_accumulation', 'soluble_coarse', 'insoluble_accumulation', 'insoluble_coarse'], 'mode_colors': ['palegreen','skyblue','pink','indianred','red','orange']},
## mode_choice [1,1,1,1,1,1,1,1] -- soluble modes [1,1,1,1,0,0,0,0] -- widths [1.59,1.59,1.40,2.0,1.59,1.59,1.59,1.8]
12: {'mode_sigmas': {'soluble_nucleation': 1.59,'soluble_aitken': 1.59,'soluble_accumulation': 1.4,'soluble_coarse': 2.0, 'insoluble_aitken': 1.59, 'insoluble_accumulation': 1.59, 'insoluble_coarse': 1.59, 'insoluble_supercoarse': 1.8 }, 'mode_names': ['soluble_nucleation', 'soluble_aitken', 'soluble_accumulation', 'soluble_coarse', 'insoluble_aitken', 'insoluble_accumulation', 'insoluble_coarse', 'insoluble_supercoarse'], 'mode_colors': ['palegreen','skyblue','pink','indianred','darkgoldenrod','red','orange', 'darkred']}}


bin_names=['bin_1','bin_2','bin_3','bin_4','bin_5','bin_6']
bin_colors=['lightcoral','wheat','darkseagreen','cornflowerblue','violet','darkgrey']
bin_names_to_colors= dict(zip(bin_names, bin_colors))
########################################################################################################################################################
## Identify pre-processed (model-ready) GASSP data according to availability across observation_years namelist item
########################################################################################################################################################
obs_filenames=[]
for iyear,obs_year in enumerate(observation_years):
    obs_data_directory = github_root_path+'/aerosol_evaluation_toolkit/observation_data/GASSP_data/aerosol_size_distribution/'+'/'+obs_type+'/'+str(obs_year)+'/' ## processed (model ready) data from GASSP database  - spans multiple years to be used as specified in namelist object 'observation_years'
    if os.path.exists(obs_data_directory): ## only exist if non-empty
        obs_filenames_local = [f for f in os.listdir(obs_data_directory) if os.path.isfile(os.path.join(obs_data_directory, f)) and f[-3:]=='.nc'] # select all .nc files for specific year
    else:
        obs_filenames_local=[]
    if len(obs_filenames_local)>0:
        print('Identified '+str(len(obs_filenames_local))+' in year: '+str(obs_year))
        for iobs, obs_file in enumerate(obs_filenames_local):
            obs_filenames.append(obs_file)
    else:
        print('No observations found in year :'+str(obs_year))


###########################################################################################################
## Extract each location/month observation data and store entire observation set in a single dictionary
###########################################################################################################
obs_names_list=[]
obs_month_list=[]
obs_imonth_list=[]
obs_year_list=[]
obs_lat_list=[]
obs_lon_list=[]
obs_ilev_list=[] ## here processing station data, so always 0, but this designed to provide flexibility for future comparisons with in-situ flight obs
nobs=0
obs_filenames_list=[]
average_obs_index_list=[] ## for lists of indices where averaging across years is needed for specific observation_location/month comparison -- used by all code blocks a) plot averages, b) plot non-averaged
average_obs_imonth_list=[]
#################################################################################################################################################
## Calculate model output at locations/times where number size distribution data will be compared - for multiple models if specified in namelist
## These observation values are used to calculate model output for specific month that correspond to observations
#################################################################################################################################################
for obs_year_local in observation_years:
    obs_data_directory = github_root_path+'/aerosol_evaluation_toolkit/observation_data/GASSP_data/aerosol_size_distribution/'+'/'+obs_type+'/'+str(obs_year_local)+'/' ## processed (model ready) data
    if os.path.exists(obs_data_directory):
        obs_filenames_local = [f for f in os.listdir(obs_data_directory) if os.path.isfile(os.path.join(obs_data_directory, f)) and f[-3:]=='.nc'] # relocate observation files
    else:
        obs_filenames_local=[]
    if len(obs_filenames_local)==0:
        print('No observations present for year='+obs_year_local+ ' -- Stopping')
    else:
        print('Observations in year: '+obs_year_local+' so identifying year/month/lat/lon combinations for model data extraction')
        # Loop over the obs_filenames (single, or multiple observation years), add to observation lists (becomes dictionary) and calculate *model* number concentrations where observations exist
        for ifile in np.arange(len(obs_filenames_local)):
            filename=obs_data_directory+obs_filenames_local[ifile]
            obs_dataframe = nd(filename,'r',format='NETCDF4')
            obs_nsd= obs_dataframe.variables['nsd'][:]
            if obs_type=='station_data':
                obs_lat_local=float(obs_dataframe.Station_Lat) ## actual latitude
                obs_lon_local=float(obs_dataframe.Station_Lon) ## actual longitude
            obs_name_local= filename.split('_NSD_'+str(obs_year_local))[0]
            for imonth in np.arange(12):
                if np.max(obs_nsd[imonth,:])>0:  ## binned data present in month 
                    obs_filenames_list.append(filename) ## non-unique filenames b/c read for multiple distinct months. Averaging across obs name/month combinations possible (below, where obs are processed) if l_average_obs_years
                    nobs+=1
                    obs_year_list.append(obs_year_local)
                    obs_month_list.append(month_list[imonth])
                    obs_imonth_list.append(imonth)
                    obs_lat_list.append(obs_lat_local)
                    obs_lon_list.append(obs_lon_local)
                    obs_names_list.append(obs_name_local.split('/')[-1]) ## split the observation name from entire path
                    if obs_type=='station_data':
                        obs_ilev_list.append(0)


#############################################
## Assign observations to a pandas dataframe
## to check for uniqueness
## and minimise model data read/processing
#############################################
observations = {'name': obs_names_list, 'year': obs_year_list, 'month': obs_month_list, 'imonth': obs_imonth_list, 'lat': obs_lat_list, 'lon': obs_lon_list, 'ilev': obs_ilev_list, 'filename': obs_filenames_list}
df_observations= pd.DataFrame(observations)
l_average_obs_years= namelist_outputs['l_average_obs_years'] ## True/False - used as one of two namelist items to split main code into 4 sections with distinct plot content (see header)
if any(item for item in l_average_obs_years): ## indicates averaging is needed for at least 1 model, so 2nd version of plot required
    df_unique_subset= df_observations.groupby(['name','month']).filter(lambda x: len(x)==1) ## observations where combinations of name/month are unique
    df_non_unique_subset= df_observations.groupby(['name','month']).filter(lambda x: len(x)>1) ## observations where combinations of name/month are multiple -- requires additional index information for averaging
    non_unique_indices_dictionary = df_non_unique_subset.groupby(['name', 'month']).apply(lambda x: x.index.tolist(), include_groups=False).to_dict() # include_groups=False ensures that grouping keys 'name' and 'month' are not passed to apply lambda function (depreciated)
    if not all(not value for value in non_unique_indices_dictionary.values()): ## empty dictionary - all unique items
        for name,test_obs_index_list in non_unique_indices_dictionary.items():
            identical_flag=1 ## for checking observation method, where site and month are aligned, but years differ
            sum_index=0
            for iobs in test_obs_index_list:
                obs_filename=df_observations['filename'][iobs]
                if obs_type!='station_data':
                    print('Code not yet writen for non-station observation data '+obs_filename)
                    break
                if sum_index<1: ## 1st time through this 3rd block of code
                    obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
                    obs_dp_mid_sum_original= obs_dataframe.variables['dp_mid'][:].data
                else:
                    obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
                    obs_dp_mid_sum= obs_dataframe.variables['dp_mid'][:].data
                    if len(obs_dp_mid_sum)!=len(obs_dp_mid_sum_original): ## different number of mid points collected at this station, so plot all
                        identical_flag=0
                    elif any (obs_dp_mid_sum!=obs_dp_mid_sum_original): ## some difference in mid points, even though the same length (can't test for this directly above)
                        identical_flag=0
                sum_index+=1
            if identical_flag==1: ## keep in non-unique lists for later averaging. Otherwise ignore, as these lists are the key to averaging
                average_obs_index_list.append(non_unique_indices_dictionary[name])
                month_index_local= test_obs_index_list[0]
                average_obs_imonth_list.append(df_non_unique_subset['imonth'][month_index_local]) ## months where averaging is required  - indices of df_observations & obs_filenames 



##############################################################################################################################
## Calculate model output for month/year combinations where observations exists and store as nested dictionaries
## 'dictionary_initialization' only requires data features, whereas 'get_all_model_data' also takes the obs pandas dataframe
## to identify month/year combinations where model data is needed
##############################################################################################################################
N_total_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,diameters_all_models_obsmonths,number_conc_cubes_all_models_obsmonths=dictionary_initialization(suite_ids,model_years,nobs)
dust_bins_all_models_obsmonths=dictionary_initialization_dust(suite_ids,model_years,nobs) ## distinct structure to accomodate bins - not used for suite-ids where mode_setup uses MODAL dust (i.e. i_mode_setup==8, 11, or 12)

#############################################################################################################
## Read model data that matches obervation month/year combinations (ignore other months)
## Write to file if 1st time calculating values, else read from file - no lazy loading, but faster overall
#############################################################################################################
N_total_all_models_obsmonths,number_conc_cubes_all_models_obsmonths,diameters_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,dust_bins_all_models_obsmonths  =get_all_model_data(N_total_all_models_obsmonths,number_conc_cubes_all_models_obsmonths,diameters_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,dust_bins_all_models_obsmonths,model_paths,df_observations,month_list_titles,month_list,model_years,suite_ids,model_version,namelist_outputs,mode_configurations, mode_setups, grid_resolutions,target_path)



################################################################################################
## Redefine dictionaries, to account for l_average_model_years as needed.
## All dictionaries will share this structure and naming, even where no averaging needed
################################################################################################
if any(l_average_model_years): ## calculate averages only as needed
    N_total_all_models_obsmonths_w_averaging, N_total_w_dust_all_models_obsmonths_w_averaging, diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging,model_years_w_averaging = average_model_years(suite_ids,l_average_model_years,model_years,nobs,N_total_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,diameters_all_models_obsmonths,number_conc_cubes_all_models_obsmonths,dust_bins_all_models_obsmonths,mode_setups) ## dust dictionary passed, but only used if needed
else: ## return entire copy (faster)
    N_total_all_models_obsmonths_w_averaging= N_total_all_models_obsmonths
    N_total_w_dust_all_models_obsmonths_w_averaging= N_total_w_dust_all_models_obsmonths
    diameters_all_models_obsmonths_w_averaging= diameters_all_models_obsmonths
    number_conc_cubes_all_models_obsmonths_w_averaging= number_conc_cubes_all_models_obsmonths
    dust_bins_all_models_obsmonths_w_averaging= dust_bins_all_models_obsmonths
    model_years_w_averaging=model_years


##################################################################################################
##################################################################################################
## 4 cases for comparison model-model or model-obs (inc. model-model-obs)
## Case 1; model-model-obs (including model-model), sites where average over observations needed
## Case 2; model-model-obs (including model-model), sites where no averaging over obs needed
## Case 3; model-obs, with modes plotted, sites where average over observations needed
## Case 4; model-obs, with modes plotted, sites where no averaging over obs needed
##################################################################################################
##################################################################################################


if comparison_type!='model_obs':  ## overlay multiple models in same figure to compare w/ observed number size distribution
    l_plot_modes=False
else:
    l_plot_modes=True


#################################################################################################
## define objects used for plotting in 1st and 2nd code blocks where
## comparison_type != 'model_obs' (so multiple model size distributions plotted simultaneously
#################################################################################################

## tt tt testing testing
##if comparison_type!='model_obs' and nmodels>1:

model_year_str= get_model_year_str(model_years,nmodels)
suite_id_list_for_plot=[]
model_year_list_for_plot=[]
for model_dictionary_name, dictionary_level_1 in N_total_all_models_obsmonths_w_averaging.items(): ## any dictionary with potential averaging would be fine here
    for year_dictionary, dictionary_level_2 in dictionary_level_1.items():
        suite_id_list_for_plot.append(model_dictionary_name)
        model_year_list_for_plot.append(year_dictionary)


# Create temporary dictionaries to map model titles to their versions and free_nudged type, then convert using list comprehension for direct access of associated model feaures using model name
title_to_version = dict(zip(suite_ids, model_version))
title_to_type= dict(zip(suite_ids, free_or_nudged))
title_to_average_model_years= dict(zip(suite_ids, l_average_model_years)) ## used in 2nd case code block (without averaging of observation data, where distinct model years are plotted
title_to_mode_setups = dict(zip(suite_ids, mode_setups))
model_version_list_for_plot = [title_to_version[title] for title in suite_id_list_for_plot]
free_or_nudged_list_for_plot = [title_to_type[title] for title in suite_id_list_for_plot]
mode_setups_list_for_plot = [title_to_mode_setups for title in suite_id_list_for_plot]
#######################################################################################
## 1st case; model-model-obs and l_average_obs_years cases exist
## If applicable, calculate average of observation/month combinations across years
## then plot (only these cases) along with model number size distribution overlaid
#######################################################################################
if any(l_average_obs_years)==True and len(average_obs_index_list)>0: ## some form of observational averaging is required before plotting
    for iaverage in np.arange(len(average_obs_index_list)):
        imonth=average_obs_imonth_list[iaverage]
        month=month_list[imonth]
        month_title = [upper_case for upper_case, lower_case in zip(month_list_titles, month_list) if month == lower_case][0]
        obs_index_list= average_obs_index_list[iaverage]
        nobs_average= len(obs_index_list)
        obs_year_str=observation_years[0]+'_'+observation_years[-1] ## check above to ensure more than 1 year. This simply spans the range so all files in same folder created using obs_year_str
        sum_index=0
        for iobs in obs_index_list: ## for averaging
            obs_filename=df_observations['filename'][iobs]
            if obs_type!='station_data':
                print('Code not yet writen for non-station observation data '+obs_filename)
                break
            if sum_index<1: ## 1st pass through this 1st case code block
                obs_year_str_actual=df_observations['year'][iobs]
                obs_name=obs_names_list[iobs]
                station_name=df_observations['name'][iobs]
                obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
                obs_lat=float(obs_dataframe.Station_Lat) ## actual latitude
                obs_lon=float(obs_dataframe.Station_Lon) ## actual longitude
                obs_ilev=0 ## surface LEVEL for all stations
                obs_dp_mid_sum= obs_dataframe.variables['dp_mid'][:].data
                obs_dp_mid_units=obs_dataframe.variables['dp_mid'].units
                obs_nsd_sum=obs_dataframe.variables['nsd'][imonth,:]
                obs_nsd_16pc_sum= obs_dataframe.variables['nsd_16pc'][imonth,:]
                obs_nsd_84pc_sum= obs_dataframe.variables['nsd_84pc'][imonth,:]
                if obs_lon>0:
                    lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon) ## any cube from model
                    #dust_bins_all_models_obsmonths[suite_ids[0]][model_years[0][0]][iobs][0],obs_lat,obs_lon) ## any cube from model, but observations define the ilat, ilon pair - but has to have bin dust
                else:
                    lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon+360)
                    #dust_bins_all_models_obsmonths[suite_ids[0]][model_years[0][0]][iobs][0],obs_lat,obs_lon+360)
                sum_index+=1
            else: ## 2nd or further observations w/ same name/month combination
                obs_year_str_actual=obs_year_str_actual+'_'+df_observations['year'][iobs]
                obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
                obs_dp_mid_sum+= obs_dataframe.variables['dp_mid'][:].data
                obs_nsd_sum+=obs_dataframe.variables['nsd'][imonth,:]
                obs_nsd_16pc_sum+= obs_dataframe.variables['nsd_16pc'][imonth,:]
                obs_nsd_84pc_sum+= obs_dataframe.variables['nsd_84pc'][imonth,:]
                sum_index+=1
        obs_dp_mid=obs_dp_mid_sum/sum_index
        obs_nsd=obs_nsd_sum/sum_index
        obs_nsd_16pc=obs_nsd_16pc_sum/sum_index
        obs_nsd_84pc=obs_nsd_84pc_sum/sum_index
        ## end iaverage loop
        plot_number_size_distribution(diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging, obs_ilev, obs_ilat, obs_ilon, pdf, mode_configurations, mode_setups_list_for_plot, bin_median_radii, bin_sigma_list, obs_name, month_title, obs_year_str_actual, obs_dp_mid, obs_nsd, obs_nsd_16pc, obs_nsd_84pc, df_observations, l_plot_modes, model_colors, model_year_str, model_version_list_for_plot, model_year_list_for_plot, suite_id_list_for_plot, free_or_nudged_list_for_plot, iobs,bin_names_to_colors,bin_names) ## plots all models over the same observation block


## end of any(l_average_obs_years)==True block
#############################################################################################################
## 2nd case; comparison_type != model-obs but treating l_average_obs_years cases that did not need averaging 
## Obs and model years do not necessarily match b/c observation data not extensive
#############################################################################################################
all_average_iobs_set= {element for sublist in average_obs_index_list for element in sublist} ## set of indices, included within existing list of lists (average_obs_index_list)- set comprehension automatically avoids duplicates
all_average_iobs_list= list(all_average_iobs_set)
if not any(l_average_obs_years)==True and len(average_obs_index_list)==0: ## all false, so initialize empty list to ensure all observations used to plot those not already plotted above after averaging
    all_average_iobs_list=[]


for iobs in np.arange(nobs):
    if iobs not in all_average_iobs_list:  ## plot without average observations
        obs_filename=df_observations['filename'][iobs]
        obs_name=obs_names_list[iobs]
        year= df_observations['year'][iobs] ## for extracting individual model data for each observation prior to any averaging
        obs_year_str=year # used distinctly within plot calls to mathc iobs data
        month=df_observations['month'][iobs]
        month_title = [upper_case for upper_case, lower_case in zip(month_list_titles, month_list) if month == lower_case][0]
        imonth=df_observations['imonth'][iobs]
        if obs_type!='station_data':
            print('Code not yet writen for non-station observation data')
            break
        station_name=df_observations['name'][iobs]
        obs_lat=df_observations['lat'][iobs] ## actual latitude
        obs_lon=df_observations['lon'][iobs] ## actual longitude
        obs_ilev=df_observations['ilev'][iobs] ## surface LEVEL for all stations
        if obs_lon>0:
            lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon) ## any cube from model, but observations define the ilat, ilon pair
        else:
            lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon+360)
        ## Read dataframe nsd data and features
        obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
        obs_dp_mid= obs_dataframe.variables['dp_mid'][:].data
        obs_dp_mid_units=obs_dataframe.variables['dp_mid'].units
        obs_nsd=obs_dataframe.variables['nsd'][imonth,:]
        obs_nsd_16pc= obs_dataframe.variables['nsd_16pc'][imonth,:]
        obs_nsd_84pc= obs_dataframe.variables['nsd_84pc'][imonth,:]
        ## all combined model lists assembled above (prior to 1st block, w/in this comparison_type!='model_obs' block, where obs averaging was performed
        plot_number_size_distribution(diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging, obs_ilev, obs_ilat, obs_ilon, pdf, mode_configurations, mode_setups_list_for_plot, bin_median_radii, bin_sigma_list, obs_name, month_title, obs_year_str, obs_dp_mid, obs_nsd, obs_nsd_16pc, obs_nsd_84pc, df_observations, l_plot_modes, model_colors, model_year_str, model_version_list_for_plot, model_year_list_for_plot, suite_id_list_for_plot, free_or_nudged_list_for_plot, iobs,bin_names_to_colors,bin_names) ## plots all models over the same observation since full list of model titles passed in
    ## end iobs not in all_average_iobs_list block



## end iobs loop
## end comparison_type!='model_obs'

## tt tt testing testing
##else: # comparison_type=='model_obs' 
###################################################################
## 3rd case; model-obs and l_average_obs_years
## so plot each model data indepently, against obs
## cases exist where averagin not possible b/c different mid-points
###################################################################
if any(l_average_obs_years)==True and len(average_obs_index_list)>0: ## some form of observational averaging is required before plotting
    for iaverage in np.arange(len(average_obs_index_list)):
        imonth=average_obs_imonth_list[iaverage]
        month=month_list[imonth]
        month_title = [upper_case for upper_case, lower_case in zip(month_list_titles, month_list) if month == lower_case][0]
        obs_index_list= average_obs_index_list[iaverage]
        nobs_average= len(obs_index_list)
        sum_index=0
        for iobs in obs_index_list: ## for averaging step
            obs_filename=df_observations['filename'][iobs]
            if obs_type!='station_data':
                print('Code not yet writen for non-station observation data '+obs_filename)
                break
            if sum_index<1: ## 1st time through this 3rd block of code
                obs_year_str=df_observations['year'][iobs]
                obs_name=obs_names_list[iobs]
                station_name=df_observations['name'][iobs]
                obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
                obs_lat=float(obs_dataframe.Station_Lat) ## actual latitude
                obs_lon=float(obs_dataframe.Station_Lon) ## actual longitude
                obs_ilev=0 ## surface LEVEL for all stations
                obs_dp_mid_sum= obs_dataframe.variables['dp_mid'][:].data
                obs_dp_mid_units=obs_dataframe.variables['dp_mid'].units
                obs_nsd_sum=obs_dataframe.variables['nsd'][imonth,:]
                obs_nsd_16pc_sum= obs_dataframe.variables['nsd_16pc'][imonth,:]
                obs_nsd_84pc_sum= obs_dataframe.variables['nsd_84pc'][imonth,:]
                ## identify ilat/ilon/ilev(if needed)
                if obs_lon>0:
                    lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon) ## any cube from model, but observations define the ilat, ilon pair
                else:
                    lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon+360)
                sum_index+=1
            else: ## 2nd or further observations w/ same name/month combination
                obs_year_str=obs_year_str+'_'+df_observations['year'][iobs]
                obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
                obs_dp_mid_sum+= obs_dataframe.variables['dp_mid'][:].data
                obs_nsd_sum+=obs_dataframe.variables['nsd'][imonth,:]
                obs_nsd_16pc_sum+= obs_dataframe.variables['nsd_16pc'][imonth,:]
                obs_nsd_84pc_sum+= obs_dataframe.variables['nsd_84pc'][imonth,:]
                sum_index+=1
        ## average observation data
        obs_dp_mid=obs_dp_mid_sum/sum_index
        obs_nsd=obs_nsd_sum/sum_index
        obs_nsd_16pc=obs_nsd_16pc_sum/sum_index
        obs_nsd_84pc=obs_nsd_84pc_sum/sum_index
        ## PLOT AVERAGE obs data vs INDIVIDUAL model data
        ## separate model title names for filename
        for imodel,model_name in enumerate(suite_ids): 
            model_year_str= model_years_w_averaging[imodel][0] ## b/c possilbe multi-year averaging occured above - no need for directly comparable obs/model years (to expand set of observations used)
            suite_id_list_for_plot=[model_name] # overly complicated for this case, but fits complexity needed for general case
            model_year_list_for_plot=[model_year_str]
            model_version_list_for_plot = [model_version[imodel]]
            free_or_nudged_list_for_plot = [free_or_nudged[imodel]]
            #mode_setups_list_for_plot = [dict(zip(suite_id_list_for_plot,mode_setups[imodel]))]
            mode_setups_list_for_plot = [{suite_id: mode_setups[imodel]} for suite_id in suite_id_list_for_plot]
            plot_number_size_distribution(diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging, obs_ilev, obs_ilat, obs_ilon, pdf, mode_configurations, mode_setups_list_for_plot, bin_median_radii, bin_sigma_list, obs_name, month_title, obs_year_str, obs_dp_mid, obs_nsd, obs_nsd_16pc, obs_nsd_84pc, df_observations, l_plot_modes, model_colors, model_year_str, model_version_list_for_plot, model_year_list_for_plot, suite_id_list_for_plot, free_or_nudged_list_for_plot, iobs,bin_names_to_colors,bin_names)


###############################################################################################################
## 4th case; comparison_type=='model-obs' but treating l_average_obs_years cases that did not need averaging 
## Again, obs and model years do not necessarily match b/c obs are not extensive
##################################################################################################
all_average_iobs_set= {element for sublist in average_obs_index_list for element in sublist} ## set of indices, included within existing list of lists (average_obs_index_list)- set comprehension automatically avoids duplicates
all_average_iobs_list= list(all_average_iobs_set)
if not any(l_average_obs_years)==True and len(average_obs_index_list)==0: ## all false, so initialize empty list to ensure all observations used to plot those not already plotted above after averaging
    all_average_iobs_list=[] ## list of iobs (non-averaged across years) that have been plotted


for iobs in np.arange(nobs):
    if iobs not in all_average_iobs_list:  ## plot without average observations
        obs_filename=df_observations['filename'][iobs]
        obs_name=obs_names_list[iobs]
        year= df_observations['year'][iobs] ## for extracting individual model data for each observation from dictionary
        obs_year_str=year
        month=df_observations['month'][iobs]
        month_title = [upper_case for upper_case, lower_case in zip(month_list_titles, month_list) if month == lower_case][0]
        imonth=df_observations['imonth'][iobs]
        if obs_type!='station_data':
            print('Code not yet writen for non-station observation data')
            break
        station_name=df_observations['name'][iobs]
        obs_lat=df_observations['lat'][iobs] ## actual latitude
        obs_lon=df_observations['lon'][iobs] ## actual longitude
        obs_ilev=df_observations['ilev'][iobs] ## surface LEVEL for all stations
        ## Read dataframe nsd data and features for single observation location/year/month combination (no averaging)
        obs_dataframe= nd(obs_filename,'r',format='NETCDF4')
        obs_dp_mid= obs_dataframe.variables['dp_mid'][:].data
        obs_dp_mid_units=obs_dataframe.variables['dp_mid'].units
        obs_nsd=obs_dataframe.variables['nsd'][imonth,:]
        obs_nsd_16pc= obs_dataframe.variables['nsd_16pc'][imonth,:]
        obs_nsd_84pc= obs_dataframe.variables['nsd_84pc'][imonth,:]
        if obs_lon>0:
            lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon) ## any cube from model, but observations define the ilat, ilon pair
        else:
            lats,lons,obs_ilat,obs_ilon=get_lat_lon_and_indices(number_conc_cubes_all_models_obsmonths[suite_ids[0]][model_years[0][0]][0]['soluble_nucleation'][iobs],obs_lat,obs_lon+360)
        for imodel,model_name in enumerate(suite_ids): 
            model_year_str= model_years_w_averaging[imodel][0] ## b/c possilbe multi-year averaging occured above - no need for directly comparable obs/model years (to expand set of observations used)
            suite_id_list_for_plot=[model_name] # overly complicated for this case, but fits complexity needed in general
            model_year_list_for_plot=[model_year_str]
            model_version_list_for_plot = [model_version[imodel]]
            free_or_nudged_list_for_plot = [free_or_nudged[imodel]]
            #mode_setups_list_for_plot = [dict(zip(suite_id_list_for_plot,mode_setups[imodel]))]
            mode_setups_list_for_plot = [{suite_id: mode_setups[imodel]} for suite_id in suite_id_list_for_plot]
            plot_number_size_distribution(diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging, obs_ilev, obs_ilat, obs_ilon, pdf, mode_configurations, mode_setups_list_for_plot, bin_median_radii, bin_sigma_list, obs_name, month_title, obs_year_str, obs_dp_mid, obs_nsd, obs_nsd_16pc, obs_nsd_84pc, df_observations, l_plot_modes, model_colors, model_file_str, model_version_list_for_plot, model_year_list_for_plot, suite_id_list_for_plot, free_or_nudged_list_for_plot, iobs,bin_names_to_colors,bin_names)


### tt tt error in plot

ilev = obs_ilev
ilat = obs_ilat
ilon = obs_ilon
font_size=20
mp.rcParams['axes.labelsize'] = font_size*1.
mp.rcParams['axes.linewidth'] = font_size*0.05
mp.rcParams['axes.titlesize'] = font_size*0.9
mp.rcParams['legend.fontsize'] = font_size*0.7
mp.rcParams['xtick.labelsize'] = font_size*1.
mp.rcParams['ytick.labelsize'] = font_size*1.
mp.rcParams['lines.linewidth'] = font_size*0.15
## set bounds for number distribution 
first_bound = 1     # this is the lower limit [nm]
last_bound = 10000  # upper limit
n_bins = 100        # number of bins for plot discretization
diams = np.logspace(np.log(first_bound),np.log(last_bound),num=n_bins,base=np.exp(1)) ## x-axis values (particle diameters, nm)
fig=plt.figure(figsize=(15, 10)) ## figsize avoids y-axis label cutoff
ax_a=fig.add_subplot(111)
ax_a.set_xlabel("Particle diameter (nm)")
ax_a.set_ylabel("dN/dlogD  (cm$^{-3}$)")
ax_a.set_title(obs_name+' ('+obs_year_str+' '+month_title+')\n Model(s) '+str(model_version_list_for_plot)+' '+model_year_str)


for imodel,model_name in enumerate(suite_id_list_for_plot):
    suite_id= suite_id_list_for_plot[imodel] ## same as model_name
    model_year= model_year_list_for_plot[imodel]
    model_version_text= model_version_list_for_plot[imodel]
    free_or_nudged_text=free_or_nudged_list_for_plot[imodel]
    ## mode properties may be distinct for each model
    mode_setup = int(mode_setups_list_for_plot[imodel][suite_id])
    mode_sigmas = mode_configurations[mode_setup]['mode_sigmas']
    modes = mode_sigmas.keys()
    mode_names = mode_configurations[mode_setup]['mode_names']
    mode_colors = mode_configurations[mode_setup]['mode_colors']
    mode_names_to_colors = dict(zip(mode_names, mode_colors))
    #print('processing diameters and number concentrations for '+str(iobs)+' and '+model_name)
    diameter_cubes= diameters_all_models_obsmonths_w_averaging[suite_id][model_year][iobs]
    total_dist = np.zeros((n_bins))  # the collective distribution of all modes
    total_dist_w_dust= np.zeros((n_bins)) ## copy of above with additon dust bin data included
    number_conc_cubes= number_conc_cubes_all_models_obsmonths_w_averaging[suite_id][model_year][iobs]
    if mode_setup==2 or mode_setup==10:
        N_bin_1=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][0]
        N_bin_2=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][1]
        N_bin_3=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][2]
        N_bin_4=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][3]
        N_bin_5=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][4]
        N_bin_6=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][5]
    for imode,mode in enumerate(diameter_cubes): ## cube for each mode, references as labed in the diameter dictionary
        diameter_local = diameter_cubes[mode][ilev,ilat,ilon]
        number_local = number_conc_cubes[mode][ilev,ilat,ilon]
        # Evaluate the mode in each diameter bin (slow step)
        pdf_local = lognormal_pdf(np.log(diameter_local.data*1e09), np.log(mode_sigmas[mode]),diams)  # factor of 1e09 is to convert from m to nm
        # then multiply by the number of particles in the mode
        dist = pdf_local*number_local.data
        total_dist += dist  # add this mode to the total
        total_dist_w_dust += dist  # add this mode to the total 
    if l_plot_modes: ## GLOMAP modes to be plotted
        for imode, mode in enumerate(diameter_cubes):
            ## Only plot modes that are relatively large compared to total (across all bins)
            diameter_local = diameter_cubes[mode][ilev,ilat,ilon]
            number_local = number_conc_cubes[mode][ilev,ilat,ilon]
            # Evaluate the mode in each diameter bin (slow step)
            pdf_local = lognormal_pdf(np.log(diameter_local.data*1e09), np.log(mode_sigmas[mode]),diams)  # factor of 1e09 is to convert from m to nm
            # then multiply by the number of particles in the mode
            dist = pdf_local*number_local.data
            mode_proportion= dist / total_dist *100
            mode_proportion[np.where(dist < (np.max(total_dist) / 50))]=0 ## anything smaller than 2% contribution (in ANY bin) is masked
            if np.max(mode_proportion)>10.: ## ignore anything less than 5% of the total (in ANY of the nbin size bins)
                plt.fill_between(diams,0,dist,label=mode,alpha=0.5,color=mode_names_to_colors[mode])
    # end for plot_modes
    if mode_setup==2 or mode_setup==10:
        total_dist_w_dust += add_number_bin(0,N_bin_1,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
        total_dist_w_dust += add_number_bin(1,N_bin_2,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
        total_dist_w_dust += add_number_bin(2,N_bin_3,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
        total_dist_w_dust += add_number_bin(3,N_bin_4,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
        total_dist_w_dust += add_number_bin(4,N_bin_5,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
        total_dist_w_dust += add_number_bin(5,N_bin_6,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
    if l_plot_modes and (mode_setup==2 or mode_setup==10): ## dust bins 
        plot_number_bin(0,N_bin_1,ilev,ilat,ilon,'bin_1',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
        plot_number_bin(1,N_bin_2,ilev,ilat,ilon,'bin_2',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
        plot_number_bin(2,N_bin_3,ilev,ilat,ilon,'bin_3',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
        plot_number_bin(3,N_bin_4,ilev,ilat,ilon,'bin_4',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
        plot_number_bin(4,N_bin_5,ilev,ilat,ilon,'bin_5',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
        plot_number_bin(5,N_bin_6,ilev,ilat,ilon,'bin_6',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
    # Plot the *total* including dust only
    #plt.plot(diams,total_dist,label='Total '+model_version_text+'\n('+suite_id+' '+model_year+' '+free_or_nudged_text+')' ,color=model_colors[imodel])
    ## Only plot dust total if makes significant contribution to total
    dust_max= np.max(total_dist_w_dust)
    dust_difference= total_dist_w_dust - total_dist
    dust_proportion= dust_difference / total_dist *100
    dust_proportion[np.where(dust_difference < (dust_max/20))]=0 ## anything smaller than 5% contribution to total is masked
    #if np.max(dust_proportion)>0:
    if model_year[0:4]==model_year[5:9] and len(model_year)==9: ## avoid duplication in single-year single-model case
        model_year_title=model_year[0:4]
    else:
        model_year_title=model_year
    plt.plot(diams,total_dist_w_dust,label=suite_id+' '+model_version_text+'\n('+model_year_title+' '+free_or_nudged_text+')',color=model_colors[imodel])


# end for imodel loop
plt.plot(obs_dp_mid,obs_nsd,color='k',label='Observed') ## black for observations b/c model colors automatically determined for maximum contrast
plt.plot(obs_dp_mid,obs_nsd_16pc,color='k',linestyle='dashed',label='Obs. 16th percentile')
plt.plot(obs_dp_mid,obs_nsd_84pc,color='k',linestyle='dashed', label='Obs. 84th percentile')
plt.xscale('log')
plt.grid()
handles, labels = plt.gca().get_legend_handles_labels()
nlegend_items=  len(labels)
if nlegend_items <= 8:
    leg=plt.legend(loc='upper right',bbox_to_anchor=(1,1))
    mp.rcParams['legend.fontsize'] = font_size*1
elif nlegend_items <= 12:
    mp.rcParams['legend.fontsize'] = font_size*0.8
    ymin, ymax = ax_a.get_ylim()
    # Set the new y-axis limits to higher values
    new_ymax = ymax * 1.3
    ax_a.set_ylim(ymin, new_ymax)
    leg=plt.legend(ncol=2, bbox_to_anchor=(1,1), loc= 'upper right')
elif nlegend_items < 16:
    mp.rcParams['legend.fontsize'] = font_size*0.7
    ymin, ymax = ax_a.get_ylim()
    # Set the new y-axis limits to higher values
    new_ymax = ymax * 1.4
    ax_a.set_ylim(ymin, new_ymax)
    leg=plt.legend(ncol=2, bbox_to_anchor=(1,1), loc= 'upper right')
else:
    mp.rcParams['legend.fontsize'] = font_size*0.6
    ymin, ymax = ax_a.get_ylim()
    # Set the new y-axis limits to higher values
    new_ymax = ymax * 1.5
    ax_a.set_ylim(ymin, new_ymax)
    leg=plt.legend(ncol=3, bbox_to_anchor=(1,1), loc= 'upper right')


## add map insert
obs_lat=df_observations['lat'][iobs]
obs_lon=df_observations['lon'][iobs]
bbox = ax_a.get_position() ## gets a bounding box for the original axis in figure coordinates, to place inset figure
inset_left= bbox.x0 + 0.01 ## slight adjustment from axis position
inset_bottom = bbox.y1 - 0.22 ## near top of figure
inset_width= 0.3 * bbox.width ## scale width relative to ax_a width
inset_height= 0.3 * bbox.height 
inset_ax = fig.add_axes([inset_left, inset_bottom, inset_width, inset_height], projection=ccrs.PlateCarree())  # Adjust position and size relative to bbox - cartopy needs projection
inset_alpha=0.5
inset_ax.patch.set_alpha(inset_alpha)  # Set alpha for the inset's background (0.0 = fully transparent, 1.0 = opaque)
## Basemap package superceded by cartopy 
#m = Basemap(projection='cyl', llcrnrlat=-90, urcrnrlat=90, llcrnrlon=-180, urcrnrlon=180, ax=inset_ax)
#coastlines=m.drawcoastlines()
#coastlines.set_alpha(inset_alpha)  # Set transparency for coastlines
#m.scatter(obs_lon, obs_lat, latlon=True, color='red', s=80, alpha=1.)#, label='Observation Site')
inset_ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
# Draw coastlines
coastlines = inset_ax.coastlines()
coastlines.set_alpha(inset_alpha)  # Set transparency for coastlines


# Scatter plot for observation sites
inset_ax.scatter(obs_lon, obs_lat, color='red', s=80, alpha=1., transform=ccrs.PlateCarree())  # Add transform argument
pdf.savefig(fig,dpi=300)
plt.close()



## tt tt error in plot end end




pdf.close()


##################################
## end of main block
##################################

#############################
## Other functions used here
#############################

##############################################################################
## Function to calculate multi-year mean where l_average_model_years==True
##############################################################################
def calculate_model_multiyear_mean(single_model_dictionary,cube_name):
    '''
    Calculate multi-year mean of model output, stored as cubes within nested dictionary
    Returns mean value nested dictionary with same structure
    '''
    mean_dictionary = {}
    all_years_data = {}
    # Initialize lists to accumulate data for each observation
    for year, obs_data in single_model_dictionary.items(): ## years (dictionary level identifiers) and obs_data (further dictionary levels)
        for iobs, cube in obs_data.items():
            if iobs not in all_years_data:
                all_years_data[iobs] = []
            # Extract data from cube and accumulate
            all_years_data[iobs].append(cube.data)
    # Compute mean for each observation across years
    for iobs, data_list in all_years_data.items():
        mean_data = np.mean(data_list, axis=0)
        mean_cube = iris.cube.Cube(mean_data)
        # Rename the cube
        mean_cube.long_name = 'mean_'+cube_name
        mean_cube.units = cube.units  # Assuming all cubes have the same units
        mean_dictionary[iobs]= mean_cube
    return(mean_dictionary)

 

#############################################################################################################
## Comparable function to calculate multi-year average dictionaries - needed to deal with dictionaries that 
## additionally have a mode or bin dimension after the iobs dimension
#############################################################################################################

def calculate_model_multiyear_mean_w_modes_bins_chunked(single_model_dictionary, cube_name_suffix):
    '''
    Calculate multi-year mean of model output, stored as cubes within nested dictionary
    Chunked (progressively summing cubes prior to averaging) to conserve memory
    Returns mean value nested dictionary with same structure
    '''
    mean_dictionary = {}
    years= list(single_model_dictionary.keys())
    nobs= len(single_model_dictionary[years[0]])
    for iobs in range(nobs):
        # Get the modes from the first year and iobs
        mean_dictionary[iobs] = {}
        modes_bins = single_model_dictionary[years[0]][iobs].keys() if single_model_dictionary else []
        for mode_bin in modes_bins:
            # Initialize an array to accumulate the sum of data and a counter for the number of years used in average
            sum_data = None
            count = 0
            # Loop over each year
            for year in single_model_dictionary:
                #print(iobs,mode_bin,year)
                cube = single_model_dictionary[year][iobs][mode_bin]
                if cube is not None:
                    if sum_data is None:
                        sum_data = np.zeros_like(cube.data) ## progressively summing data to conserve memory (rather than creating list of cubes)
                    sum_data += cube.data
                    count += 1
                    cube_units = cube.units
                del cube
            # Compute the mean across the years for the current observation and mode
            if count > 0:  # Check if there is data to process
                mean_data = sum_data / count
                mean_cube = iris.cube.Cube(mean_data)
                # Rename the cube
                mean_cube.standard_name = None
                mean_cube.long_name = f'mean_{cube_name_suffix}_{mode_bin}'
                mean_cube.units = cube_units ## takes last cube value, all cubes have the same units
                mean_dictionary[iobs][mode_bin] = mean_cube
            # Force garbage collection to free memory - expensive but essential
            print('Garbage collection takes time to free memory - in iobs: '+str(iobs)+'  for: '+str(mode_bin))
            del mean_cube
            gc.collect()
    return mean_dictionary



def dictionary_initialization(suite_ids,model_years,nobs):
    '''
    Initialize dictionaries to store model data across all years at months where observational data is non-zero
    '''
    N_total_all_models_obsmonths = {} 
    N_total_w_dust_all_models_obsmonths = {} 
    diameters_all_models_obsmonths = {} 
    number_conc_cubes_all_models_obsmonths= {} 
    # Iterate over model_version and model_years to populate the dictionary
    # Each dictionary needs to be initialized distinctly to avoid coupling, but follows same code structure
    # Iterate over model_version and model_years to populate each dictionary
    for model, years in zip(suite_ids, model_years):
        # Initialize a new model dictionary for each model
        N_total_all_models_obsmonths[model] = {}
        N_total_w_dust_all_models_obsmonths[model] = {}
        diameters_all_models_obsmonths[model] = {}
        number_conc_cubes_all_models_obsmonths[model] = {}
        # Iterate over years to populate each model dictionary
        for year in years:
            # Initialize a new year dictionary for each year
            N_total_all_models_obsmonths[model][year] = {}
            N_total_w_dust_all_models_obsmonths[model][year] = {}
            diameters_all_models_obsmonths[model][year] = {}
            number_conc_cubes_all_models_obsmonths[model][year] = {}
            # Initialize each observation with None data within each model/year sub-dictionary
            for iobs in range(nobs):
                N_total_all_models_obsmonths[model][year][iobs] = None
                N_total_w_dust_all_models_obsmonths[model][year][iobs] = None
                diameters_all_models_obsmonths[model][year][iobs] = None
                number_conc_cubes_all_models_obsmonths[model][year][iobs] = None
    return(N_total_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,diameters_all_models_obsmonths,number_conc_cubes_all_models_obsmonths)



def dictionary_initialization_dust(suite_ids,model_years,nobs):
    '''
    Distinct dictionary structure for dust b/c 6 bins included - initialization
    '''
    dust_bins_all_models_obsmonths = {} 
    for model, years in zip(suite_ids, model_years):
        model_data = {}
        for year in years:
            year_data = {}
            for obs in range(nobs):
                # Initialize each observation with a dictionary for each dust bin
                obs_data = {}
                for ibin in range(6):  # There are 6 dust bins
                    obs_data[ibin] = None  # Initialize with None data
                year_data[obs] = obs_data
            model_data[year] = year_data
        # Assign the model data to the dictionary
        dust_bins_all_models_obsmonths[model] = model_data
    return(dust_bins_all_models_obsmonths)




def get_model_year_str(model_years,nmodels):
    '''
    Calculate model_year_str where years may not be identical b/w models and may be multiple years for each (accessed as lists)
    '''
    model_year_min=30000
    model_year_max=0
    for imodel in np.arange(nmodels):
        model_years_local= model_years[imodel]
        if int(model_years_local[0]) < model_year_min:
            #print('replacing old min '+str(model_year_min)+' with '+model_years_local[0])
            model_year_min= int(model_years_local[0])
        if int(model_years_local[-1]) > model_year_max:
            #print('replacing old max '+str(model_year_max)+' with '+model_years_local[-1])
            model_year_max= int(model_years_local[-1])
    if int(model_year_min)==int(model_year_max):
        model_year_str=str(model_year_min)
    else:
        model_year_str=str(model_year_min)+'_'+str(model_year_max)
    return(model_year_str)




def average_model_years(suite_ids,l_average_model_years,model_years,nobs,N_total_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,diameters_all_models_obsmonths,number_conc_cubes_all_models_obsmonths,dust_bins_all_models_obsmonths, mode_setups):
    '''
    Average across model years if l_average_model_years==True
    else return copy of dictionaries unchanged
    mode_setups defines if averaging should include dust bins or not, as well as cube names
    '''
    model_years_w_averaging=[]
    for imodel in np.arange(len(suite_ids)):
        if l_average_model_years[imodel]==False:
            model_years_w_averaging.append(model_years[imodel])
        else:
            model_years_local=model_years[imodel]
            model_years_w_averaging.append([str(model_years_local[0])+'_'+str(model_years_local[-1])])
    # Re-initialize base dictionaries to store model data across all years at months where observational data is non-zero
    N_total_all_models_obsmonths_w_averaging,N_total_w_dust_all_models_obsmonths_w_averaging,diameters_all_models_obsmonths_w_averaging,number_conc_cubes_all_models_obsmonths_w_averaging=dictionary_initialization(suite_ids,model_years_w_averaging,nobs)
    dust_bins_all_models_obsmonths_w_averaging=dictionary_initialization_dust(suite_ids,model_years_w_averaging,nobs) ## distinct structure to accomodate bins
    ##########################################################################################
    ## Calculate model multi-year averages if needed - otherwise use existing dictionary
    ##########################################################################################
    for imodel, (model,year) in enumerate(zip(suite_ids,model_years_w_averaging)):
        mode_setup=int(mode_setups[imodel])
        if l_average_model_years[imodel]==True: ## calculate averages
            print('Calculating multiyear average for '+model+' '+year[0])
            if mode_setup==2 or mode_setup==10: ## dust is classic
                N_total_all_models_obsmonths_w_averaging[model][year[0]]=calculate_model_multiyear_mean(N_total_all_models_obsmonths[model],'total_aerosol_number_concentration_without_dust')
                N_total_w_dust_all_models_obsmonths_w_averaging[model][year[0]]=calculate_model_multiyear_mean(N_total_w_dust_all_models_obsmonths[model],'total_aerosol_number_concentration') 
                ## use more complex form to calculate means within modes/bins
                diameters_all_models_obsmonths_w_averaging[model][year[0]]= calculate_model_multiyear_mean_w_modes_bins_chunked(diameters_all_models_obsmonths[model],'multiyear_mean')
                number_conc_cubes_all_models_obsmonths_w_averaging[model][year[0]]= calculate_model_multiyear_mean_w_modes_bins_chunked(number_conc_cubes_all_models_obsmonths[model],'multiyear_mean')
                dust_bins_all_models_obsmonths_w_averaging[model][year[0]]= calculate_model_multiyear_mean_w_modes_bins_chunked(dust_bins_all_models_obsmonths[model],'multiyear_mean')
            else: ## dust is modal - 2 identical calculations for distinct dictionaries b/c no dust in bins for this model, but may be for others
                N_total_all_models_obsmonths_w_averaging[model][year[0]]=calculate_model_multiyear_mean(N_total_all_models_obsmonths[model],'total_aerosol_number_concentration')
                N_total_w_dust_all_models_obsmonths_w_averaging[model][year[0]]=calculate_model_multiyear_mean(N_total_all_models_obsmonths[model],'total_aerosol_number_concentration') 
                ## use more complex form of multiyear mean calculation to calculate means within modes/bins
                diameters_all_models_obsmonths_w_averaging[model][year[0]]= calculate_model_multiyear_mean_w_modes_bins_chunked(diameters_all_models_obsmonths[model],'multiyear_mean')
                number_conc_cubes_all_models_obsmonths_w_averaging[model][year[0]]= calculate_model_multiyear_mean_w_modes_bins_chunked(number_conc_cubes_all_models_obsmonths[model],'multiyear_mean')
                #dust_bins_all_models_obsmonths_w_averaging[model][year[0]]= calculate_model_multiyear_mean_w_modes_bins_chunked(dust_bins_all_models_obsmonths[model],'multiyear_mean') RETURN NONE FOR THIS MODEL IN DICITONARY
        else:
            print('using single year data for '+model+' '+year[0])
            N_total_all_models_obsmonths_w_averaging[model]=N_total_all_models_obsmonths[model]
            N_total_w_dust_all_models_obsmonths_w_averaging[model]=N_total_w_dust_all_models_obsmonths[model]
            diameters_all_models_obsmonths_w_averaging[model]=diameters_all_models_obsmonths[model]
            number_conc_cubes_all_models_obsmonths_w_averaging[model]= number_conc_cubes_all_models_obsmonths[model]
            dust_bins_all_models_obsmonths_w_averaging[model]=dust_bins_all_models_obsmonths[model]
    return(N_total_all_models_obsmonths_w_averaging, N_total_w_dust_all_models_obsmonths_w_averaging, diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging,model_years_w_averaging)






def get_all_model_data(N_total_all_models_obsmonths,number_conc_cubes_all_models_obsmonths,diameters_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,dust_bins_all_models_obsmonths,model_paths,df_observations,month_list_titles,month_list,model_years,suite_ids,model_version,namelist_outputs,mode_configurations, mode_setups,grid_resolutions,target_path):
    '''
    Read ALL model data wherever there are obs
    If exists - load, else - calculate & save (!lazy)
    mode_configurations is a dictionary (top level: 2,8,10,11, or 12 - containing mode_sigmas, mode_names, mode_colors - which are mapped for use here)
    mode_setups determines which of the above dictionary elements to use
    '''
    for imodel,model_path in enumerate(model_paths):
        grid_resolution= grid_resolutions[imodel]
        model_years_local=model_years[imodel]
        suite_id=suite_ids[imodel]
        model_version_text=model_version[imodel]
        ## mode properties may be distinct for each model
        mode_setup = int(mode_setups[imodel])
        mode_sigmas = mode_configurations[mode_setup]['mode_sigmas']
        modes = mode_sigmas.keys()
        mode_names = mode_configurations[mode_setup]['mode_names']
        mode_colors = mode_configurations[mode_setup]['mode_colors']
        mode_names_to_colors = dict(zip(mode_names, mode_colors))
        for imodel_year, model_year in enumerate(model_years_local):  ## Read model data for EACH YEAR (or single year) for EACH MODEL
            print('Processing model data for '+model_path+' '+str(model_year))
            for iobs in np.arange(len(df_observations['name'])): ## for EACH OBS
                year= df_observations['year'][iobs] ## Observations to be averaged immediately prior to plotting (1st and 3rd code chunk sections in main)
                month=df_observations['month'][iobs]
                month_title = [upper_case for upper_case, lower_case in zip(month_list_titles, month_list) if month == lower_case]
                filepath_model_month = model_path+'/'+model_year+'/'+model_year+month+'/'  ## These paths rely on soft, symbolic links 
                outdir=model_path+'/python_processed/'+model_year+'/'
                if not os.path.exists(outdir):
                    make_path(outdir)
                ##################################################################################
                ## Convert modal number mixing ratio values into concentrations (cm-3) 3D fields
                ## diameter cubes calculated/read at same time
                ##################################################################################
                if grid_resolution=='N96':
                    air_density,particle_density_of_air=calc_air_density_cube(filepath_model_month)
                else:
                    air_density, particle_density_of_air= calc_air_density_cube_regrid(filepath_model_month, target_path)
                ## Check if files have been created and if so just read in. Otherwise calculate and save for use elsewhere
                if mode_setup!=2 and mode_setup!=10: ## CLASSIC dust in 2,10
                    filename_model_N_total=outdir+'/N_total_'+model_year+month+'_mode_dust.nc'
                else:
                    filename_model_N_total=outdir+'/N_total_'+model_year+month+'_no_dust.nc' ## dust to be added later
                if os.path.exists(filename_model_N_total):
                    N_total_all_models_obsmonths[suite_id][model_year][iobs]= iris.load(filename_model_N_total)[0] ## accessed this way ([0]) because these are lists of lists and always will be b/c created here - used for rerunning of scripts as requested by testing team
                else: ## calculate number concentrations - using utilities/calculate_mode_number_concentration.py
                    if grid_resolution=='N96':
                        if mode_setup==2: 
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_2(filepath_model_month,particle_density_of_air,modes) ## concentration cubes for each mode, stored in a list
                        elif mode_setup==8:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_8(filepath_model_month,particle_density_of_air,modes)
                        elif mode_setup==10:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_10(filepath_model_month,particle_density_of_air,modes)
                        elif mode_setup==11:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_11(filepath_model_month,particle_density_of_air,modes)
                        elif mode_setup==12:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_12(filepath_model_month,particle_density_of_air,modes)
                        else:
                            print('Attempt to use i_mode_setup not aligned to evaluation toolkit for model: '+model_path)
                    else:
                        if mode_setup==2:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_2_regrid(filepath_model_month,particle_density_of_air,modes) ## as above, but regrid to N96
                        elif mode_setup==8:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_8_regrid(filepath_model_month,particle_density_of_air,modes)
                        elif mode_setup==10:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_10_regrid(filepath_model_month,particle_density_of_air,modes)
                        elif mode_setup==11:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_11_regrid(filepath_model_month,particle_density_of_air,modes)
                        elif mode_setup==12:
                            number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_12_regrid(filepath_model_month,particle_density_of_air,modes)
                        else:
                            print('Attempt to use i_mode_setup not aligned to evaluation toolkit for model: '+model_path)
                    N_total_all_models_obsmonths[suite_id][model_year][iobs] = np.sum([cube for cube in number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs].values()])
                    if mode_setup!=2 and mode_setup!=10: ## CLASSIC dust used for i_mode_setup 2/10
                        N_total_all_models_obsmonths[suite_id][model_year][iobs].long_name = 'total_aerosol_number_concentration'
                    else:
                        N_total_all_models_obsmonths[suite_id][model_year][iobs].long_name = 'total_aerosol_number_concentration_without_dust'
                    N_total_all_models_obsmonths[suite_id][model_year][iobs].data ## needed to prevent lazy save
                    # Enable the new split-attributes handling mode of iris
                    iris.FUTURE.save_split_attrs = True
                    iris.save(N_total_all_models_obsmonths[suite_id][model_year][iobs],filename_model_N_total)
                ## end of 'if os.path.exists(filename_model_N_total)' block
                ## Calculate or read mode number concentrations and diameters - depends on mode_setup!
                #concentrations
                filename_model_mode_conc_sol_nuc=outdir+'/mode_conc_sol_nuc_'+model_year+month+'.nc'
                filename_model_mode_conc_sol_ait=outdir+'/mode_conc_sol_ait_'+model_year+month+'.nc'
                filename_model_mode_conc_sol_acc=outdir+'/mode_conc_sol_acc_'+model_year+month+'.nc'
                filename_model_mode_conc_sol_coa=outdir+'/mode_conc_sol_coa_'+model_year+month+'.nc'
                if mode_setup!=11: ## only sol/insol neglects aitken insoluble
                    filename_model_mode_conc_ins_ait=outdir+'/mode_conc_ins_ait_'+model_year+month+'.nc'
                if mode_setup==8 or mode_setup==11 or mode_setup==12: ## sol/insol and nitrate mode setups w/ modal dust use accumulation and coarse insoluble
                    filename_model_mode_conc_ins_acc=outdir+'/mode_conc_ins_acc_'+model_year+month+'.nc'
                    filename_model_mode_conc_ins_coa=outdir+'/mode_conc_ins_coa_'+model_year+month+'.nc'
                if mode_setup==12: ## super-coarse mode for modal dust with nitrates
                    filename_model_mode_conc_ins_sup=outdir+'/mode_conc_ins_sup_'+model_year+month+'.nc'
                # diameters require more nuanced approach, b/c species depend on i_mode_setup
                if mode_setup==2: ## read or calculate for i_mode_setup==2 - distinct input selection for each mode setup
                    filename_model_mode_diam_sol_nuc=outdir+'/mode_diam_sol_nuc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_ait=outdir+'/mode_diam_sol_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_acc=outdir+'/mode_diam_sol_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_coa=outdir+'/mode_diam_sol_coa_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_ait=outdir+'/mode_diam_ins_ait_'+model_year+month+'.nc'
                    if os.path.exists(filename_model_mode_diam_ins_ait): ## if the last of these files to be created exists, they all will. Need all mode data to recreate diameter and number dictionaries
                        #concentrations
                        sol_nuc_conc_cube = iris.load(filename_model_mode_conc_sol_nuc)[0]
                        sol_ait_conc_cube = iris.load(filename_model_mode_conc_sol_ait)[0]
                        sol_acc_conc_cube = iris.load(filename_model_mode_conc_sol_acc)[0]
                        sol_coa_conc_cube = iris.load(filename_model_mode_conc_sol_coa)[0]
                        ins_ait_conc_cube = iris.load(filename_model_mode_conc_ins_ait)[0]
                        #diameters
                        sol_nuc_diam_cube = iris.load(filename_model_mode_diam_sol_nuc)[0]
                        sol_ait_diam_cube = iris.load(filename_model_mode_diam_sol_ait)[0]
                        sol_acc_diam_cube = iris.load(filename_model_mode_diam_sol_acc)[0]
                        sol_coa_diam_cube = iris.load(filename_model_mode_diam_sol_coa)[0]
                        ins_ait_diam_cube = iris.load(filename_model_mode_diam_ins_ait)[0]
                        # Reconstruct the dictionaries
                        diameters_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_diam_cube, 'soluble_aitken': sol_ait_diam_cube, 'soluble_accumulation': sol_acc_diam_cube, 'soluble_coarse': sol_coa_diam_cube, 'insoluble_aitken': ins_ait_diam_cube}
                        number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_conc_cube, 'soluble_aitken': sol_ait_conc_cube, 'soluble_accumulation': sol_acc_conc_cube, 'soluble_coarse': sol_coa_conc_cube, 'insoluble_aitken': ins_ait_conc_cube}
                    else: 
                        if number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs] is None: ## this cube hasn't been calculated when reading N_total_all_models_obsmonths[suite_id][model_year][iobs]
                            if grid_resolution=='N96':
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_2(filepath_model_month,particle_density_of_air,modes) ## concentration cubes for each mode, stored in a list
                            else:
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_2_regrid(filepath_model_month,particle_density_of_air,modes,target_path)
                        if diameters_all_models_obsmonths[suite_id][model_year][iobs] is None:
                            if grid_resolution=='N96':
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_2(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]) ## mean diameter for each mode, based on number concentraitons per mode
                            else:
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_2_regrid(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs],target_path) 
                        ## save concentrations for later use
                        # Enable the new split-attributes handling mode of iris
                        iris.FUTURE.save_split_attrs = True
                        sol_nuc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_conc_cube,filename_model_mode_conc_sol_nuc)
                        sol_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_conc_cube,filename_model_mode_conc_sol_ait)
                        sol_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_conc_cube,filename_model_mode_conc_sol_acc)
                        sol_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_conc_cube,filename_model_mode_conc_sol_coa)
                        ins_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_conc_cube,filename_model_mode_conc_ins_ait)
                        ## save diameters for later use
                        sol_nuc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_diam_cube,filename_model_mode_diam_sol_nuc)
                        sol_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_diam_cube,filename_model_mode_diam_sol_ait)
                        sol_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_diam_cube,filename_model_mode_diam_sol_acc)
                        sol_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_diam_cube,filename_model_mode_diam_sol_coa)
                        ins_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_diam_cube,filename_model_mode_diam_ins_ait)
                    ## end of 'if os.path.exists(filename_model_mode_diam_ins_ait)' block for 5 mode aerosol
                ## end of i_mode_setup==2 block
                if mode_setup==8: ## read or calculate for i_mode_setup==8
                    filename_model_mode_diam_sol_nuc=outdir+'/mode_diam_sol_nuc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_ait=outdir+'/mode_diam_sol_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_acc=outdir+'/mode_diam_sol_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_coa=outdir+'/mode_diam_sol_coa_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_ait=outdir+'/mode_diam_ins_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_acc=outdir+'/mode_diam_ins_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_coa=outdir+'/mode_diam_ins_coa_'+model_year+month+'.nc'
                    if os.path.exists(filename_model_mode_diam_ins_coa): ## if the last of these files to be created exists, they all will. Need all mode data to recreate diameter and number dictionaries
                        #concentrations
                        sol_nuc_conc_cube = iris.load(filename_model_mode_conc_sol_nuc)[0]
                        sol_ait_conc_cube = iris.load(filename_model_mode_conc_sol_ait)[0]
                        sol_acc_conc_cube = iris.load(filename_model_mode_conc_sol_acc)[0]
                        sol_coa_conc_cube = iris.load(filename_model_mode_conc_sol_coa)[0]
                        ins_ait_conc_cube = iris.load(filename_model_mode_conc_ins_ait)[0]
                        ins_acc_conc_cube = iris.load(filename_model_mode_conc_ins_acc)[0]
                        ins_coa_conc_cube = iris.load(filename_model_mode_conc_ins_coa)[0]
                        #diameters
                        sol_nuc_diam_cube = iris.load(filename_model_mode_diam_sol_nuc)[0]
                        sol_ait_diam_cube = iris.load(filename_model_mode_diam_sol_ait)[0]
                        sol_acc_diam_cube = iris.load(filename_model_mode_diam_sol_acc)[0]
                        sol_coa_diam_cube = iris.load(filename_model_mode_diam_sol_coa)[0]
                        ins_ait_diam_cube = iris.load(filename_model_mode_diam_ins_ait)[0]
                        ins_acc_diam_cube = iris.load(filename_model_mode_diam_ins_acc)[0]
                        ins_coa_diam_cube = iris.load(filename_model_mode_diam_ins_coa)[0]
                        # Reconstruct the dictionaries
                        diameters_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_diam_cube, 'soluble_aitken': sol_ait_diam_cube, 'soluble_accumulation': sol_acc_diam_cube, 'soluble_coarse': sol_coa_diam_cube, 'insoluble_aitken': ins_ait_diam_cube, 'insoluble_accumulation': ins_acc_diam_cube, 'insoluble_coarse': ins_coa_diam_cube}
                        number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_conc_cube, 'soluble_aitken': sol_ait_conc_cube, 'soluble_accumulation': sol_acc_conc_cube, 'soluble_coarse': sol_coa_conc_cube, 'insoluble_aitken': ins_ait_conc_cube, 'insoluble_accumulation': ins_acc_conc_cube, 'insoluble_coarse': ins_coa_conc_cube}
                    else: 
                        if number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs] is None: ## this cube hasn't been calculated when reading N_total_all_models_obsmonths[suite_id][model_year][iobs]
                            if grid_resolution=='N96':
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_8(filepath_model_month,particle_density_of_air,modes) ## concentration cubes for each mode, stored in a list
                            else:
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_8_regrid(filepath_model_month,particle_density_of_air,modes,target_path)
                        if diameters_all_models_obsmonths[suite_id][model_year][iobs] is None:
                            if grid_resolution=='N96':
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_8(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]) ## mean diameter for each mode, based on number concentraitons per mode
                            else:
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_8_regrid(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs],target_path) 
                        ## save concentrations for later use
                        # Enable the new split-attributes handling mode of iris
                        iris.FUTURE.save_split_attrs = True
                        sol_nuc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_conc_cube,filename_model_mode_conc_sol_nuc)
                        sol_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_conc_cube,filename_model_mode_conc_sol_ait)
                        sol_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_conc_cube,filename_model_mode_conc_sol_acc)
                        sol_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_conc_cube,filename_model_mode_conc_sol_coa)
                        ins_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_conc_cube,filename_model_mode_conc_ins_ait)
                        ins_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_accumulation']
                        iris.save(ins_acc_conc_cube,filename_model_mode_conc_ins_acc)
                        ins_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_coarse']
                        iris.save(ins_coa_conc_cube,filename_model_mode_conc_ins_coa)
                        ## save diameters for later use
                        sol_nuc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_diam_cube,filename_model_mode_diam_sol_nuc)
                        sol_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_diam_cube,filename_model_mode_diam_sol_ait)
                        sol_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_diam_cube,filename_model_mode_diam_sol_acc)
                        sol_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_diam_cube,filename_model_mode_diam_sol_coa)
                        ins_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_diam_cube,filename_model_mode_diam_ins_ait)
                        ins_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_accumulation']
                        iris.save(ins_acc_diam_cube,filename_model_mode_diam_ins_acc)
                        ins_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_coarse']
                        iris.save(ins_coa_diam_cube,filename_model_mode_diam_ins_coa)
                    ## end of 'if os.path.exists(filename_model_mode_diam_ins_coa)' block 
                ## end of i_mode_setup==8 block
                if mode_setup==10: ## read or calculate for i_mode_setup==10
                    filename_model_mode_diam_sol_nuc=outdir+'/mode_diam_sol_nuc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_ait=outdir+'/mode_diam_sol_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_acc=outdir+'/mode_diam_sol_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_coa=outdir+'/mode_diam_sol_coa_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_ait=outdir+'/mode_diam_ins_ait_'+model_year+month+'.nc'
                    if os.path.exists(filename_model_mode_diam_ins_ait): ## if the last of these files to be created exists, they all will. Need all mode data to recreate diameter and number dictionaries
                        #concentrations
                        sol_nuc_conc_cube = iris.load(filename_model_mode_conc_sol_nuc)[0]
                        sol_ait_conc_cube = iris.load(filename_model_mode_conc_sol_ait)[0]
                        sol_acc_conc_cube = iris.load(filename_model_mode_conc_sol_acc)[0]
                        sol_coa_conc_cube = iris.load(filename_model_mode_conc_sol_coa)[0]
                        ins_ait_conc_cube = iris.load(filename_model_mode_conc_ins_ait)[0]
                        #diameters
                        sol_nuc_diam_cube = iris.load(filename_model_mode_diam_sol_nuc)[0]
                        sol_ait_diam_cube = iris.load(filename_model_mode_diam_sol_ait)[0]
                        sol_acc_diam_cube = iris.load(filename_model_mode_diam_sol_acc)[0]
                        sol_coa_diam_cube = iris.load(filename_model_mode_diam_sol_coa)[0]
                        ins_ait_diam_cube = iris.load(filename_model_mode_diam_ins_ait)[0]
                        # Reconstruct the dictionaries
                        diameters_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_diam_cube, 'soluble_aitken': sol_ait_diam_cube, 'soluble_accumulation': sol_acc_diam_cube, 'soluble_coarse': sol_coa_diam_cube, 'insoluble_aitken': ins_ait_diam_cube}
                        number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_conc_cube, 'soluble_aitken': sol_ait_conc_cube, 'soluble_accumulation': sol_acc_conc_cube, 'soluble_coarse': sol_coa_conc_cube, 'insoluble_aitken': ins_ait_conc_cube}
                    else: 
                        if number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs] is None: ## this cube hasn't been calculated when reading N_total_all_models_obsmonths[suite_id][model_year][iobs]
                            if grid_resolution=='N96':
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_10(filepath_model_month,particle_density_of_air,modes) ## concentration cubes for each mode, stored in a list
                            else:
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_10_regrid(filepath_model_month,particle_density_of_air,modes,target_path)
                        if diameters_all_models_obsmonths[suite_id][model_year][iobs] is None:
                            if grid_resolution=='N96':
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_10(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]) ## mean diameter for each mode, based on number concentraitons per mode
                            else:
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_10_regrid(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs],target_path) 
                        ## save concentrations for later use
                        # Enable the new split-attributes handling mode of iris
                        iris.FUTURE.save_split_attrs = True
                        sol_nuc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_conc_cube,filename_model_mode_conc_sol_nuc)
                        sol_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_conc_cube,filename_model_mode_conc_sol_ait)
                        sol_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_conc_cube,filename_model_mode_conc_sol_acc)
                        sol_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_conc_cube,filename_model_mode_conc_sol_coa)
                        ins_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_conc_cube,filename_model_mode_conc_ins_ait)
                        ## save diameters for later use
                        sol_nuc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_diam_cube,filename_model_mode_diam_sol_nuc)
                        sol_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_diam_cube,filename_model_mode_diam_sol_ait)
                        sol_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_diam_cube,filename_model_mode_diam_sol_acc)
                        sol_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_diam_cube,filename_model_mode_diam_sol_coa)
                        ins_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_diam_cube,filename_model_mode_diam_ins_ait)
                    ## end of 'if os.path.exists(filename_model_mode_diam_ins_ait)' block 
                ## end of i_mode_setup==10 block
                if mode_setup==11: ## repeat above code block using imode==11
                    filename_model_mode_diam_sol_nuc=outdir+'/mode_diam_sol_nuc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_ait=outdir+'/mode_diam_sol_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_acc=outdir+'/mode_diam_sol_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_coa=outdir+'/mode_diam_sol_coa_'+model_year+month+'.nc' ## note, no ins_ait here
                    filename_model_mode_diam_ins_acc=outdir+'/mode_diam_ins_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_coa=outdir+'/mode_diam_ins_coa_'+model_year+month+'.nc'
                    if os.path.exists(filename_model_mode_diam_ins_coa): ## if the last of these files to be created exists, they all will. Need all mode data to recreate diameter and number dictionaries
                        #concentrations
                        sol_nuc_conc_cube = iris.load(filename_model_mode_conc_sol_nuc)[0]
                        sol_ait_conc_cube = iris.load(filename_model_mode_conc_sol_ait)[0]
                        sol_acc_conc_cube = iris.load(filename_model_mode_conc_sol_acc)[0]
                        sol_coa_conc_cube = iris.load(filename_model_mode_conc_sol_coa)[0]
                        ins_acc_conc_cube = iris.load(filename_model_mode_conc_ins_acc)[0]
                        ins_coa_conc_cube = iris.load(filename_model_mode_conc_ins_coa)[0]
                        #diameters
                        sol_nuc_diam_cube = iris.load(filename_model_mode_diam_sol_nuc)[0]
                        sol_ait_diam_cube = iris.load(filename_model_mode_diam_sol_ait)[0]
                        sol_acc_diam_cube = iris.load(filename_model_mode_diam_sol_acc)[0]
                        sol_coa_diam_cube = iris.load(filename_model_mode_diam_sol_coa)[0]
                        ins_acc_diam_cube = iris.load(filename_model_mode_diam_ins_acc)[0]
                        ins_coa_diam_cube = iris.load(filename_model_mode_diam_ins_coa)[0]
                        # Reconstruct the dictionaries
                        diameters_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_diam_cube, 'soluble_aitken': sol_ait_diam_cube, 'soluble_accumulation': sol_acc_diam_cube, 'soluble_coarse': sol_coa_diam_cube, 'insoluble_accumulation': ins_acc_diam_cube, 'insoluble_coarse': ins_coa_diam_cube}
                        number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_conc_cube, 'soluble_aitken': sol_ait_conc_cube, 'soluble_accumulation': sol_acc_conc_cube, 'soluble_coarse': sol_coa_conc_cube, 'insoluble_accumulation': ins_acc_conc_cube, 'insoluble_coarse': ins_coa_conc_cube}
                    else: ## values need to be calculated, nor simply read 
                        if number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs] is None: ## this cube hasn't been calculated when reading N_total_all_models_obsmonths[suite_id][model_year][iobs]
                            if grid_resolution=='N96':
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_11(filepath_model_month,particle_density_of_air,modes) ## concentration cubes for each mode, stored in a list
                            else:
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_11_regrid(filepath_model_month,particle_density_of_air,modes,target_path)
                        if diameters_all_models_obsmonths[suite_id][model_year][iobs] is None:
                            if grid_resolution=='N96':
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_11(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]) ## mean diameter for each mode, based on number concentraitons per mode
                            else:
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_11_regrid(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs],target_path) 
                        ## save concentrations for later use
                        # Enable the new split-attributes handling mode of iris
                        iris.FUTURE.save_split_attrs = True
                        sol_nuc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_conc_cube,filename_model_mode_conc_sol_nuc)
                        sol_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_conc_cube,filename_model_mode_conc_sol_ait)
                        sol_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_conc_cube,filename_model_mode_conc_sol_acc)
                        sol_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_conc_cube,filename_model_mode_conc_sol_coa)
                        ins_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_accumulation']
                        iris.save(ins_acc_conc_cube,filename_model_mode_conc_ins_acc)
                        ins_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_coarse']
                        iris.save(ins_coa_conc_cube,filename_model_mode_conc_ins_coa)
                        ## save diameters for later use
                        sol_nuc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_diam_cube,filename_model_mode_diam_sol_nuc)
                        sol_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_diam_cube,filename_model_mode_diam_sol_ait)
                        sol_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_diam_cube,filename_model_mode_diam_sol_acc)
                        sol_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_diam_cube,filename_model_mode_diam_sol_coa)
                        ins_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_accumulation']
                        iris.save(ins_acc_diam_cube,filename_model_mode_diam_ins_acc)
                        ins_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_coarse']
                        iris.save(ins_coa_diam_cube,filename_model_mode_diam_ins_coa)
                    ## end of 'if os.path.exists(filename_model_mode_diam_ins_coa)' block
                ## end of i_mode_setup==11 block
                if mode_setup==12: ## read or calculate for i_mode_setup==12
                    filename_model_mode_diam_sol_nuc=outdir+'/mode_diam_sol_nuc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_ait=outdir+'/mode_diam_sol_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_acc=outdir+'/mode_diam_sol_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_sol_coa=outdir+'/mode_diam_sol_coa_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_ait=outdir+'/mode_diam_ins_ait_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_acc=outdir+'/mode_diam_ins_acc_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_coa=outdir+'/mode_diam_ins_coa_'+model_year+month+'.nc'
                    filename_model_mode_diam_ins_sup=outdir+'/mode_diam_ins_sup_'+model_year+month+'.nc'
                    if os.path.exists(filename_model_mode_diam_ins_sup): ## if the last of these files to be created exists, they all will. Need all mode data to recreate diameter and number dictionaries
                        #concentrations
                        sol_nuc_conc_cube = iris.load(filename_model_mode_conc_sol_nuc)[0]
                        sol_ait_conc_cube = iris.load(filename_model_mode_conc_sol_ait)[0]
                        sol_acc_conc_cube = iris.load(filename_model_mode_conc_sol_acc)[0]
                        sol_coa_conc_cube = iris.load(filename_model_mode_conc_sol_coa)[0]
                        ins_ait_conc_cube = iris.load(filename_model_mode_conc_ins_ait)[0]
                        ins_acc_conc_cube = iris.load(filename_model_mode_conc_ins_acc)[0]
                        ins_coa_conc_cube = iris.load(filename_model_mode_conc_ins_coa)[0]
                        ins_sup_conc_cube = iris.load(filename_model_mode_conc_ins_sup)[0]
                        #diameters
                        sol_nuc_diam_cube = iris.load(filename_model_mode_diam_sol_nuc)[0]
                        sol_ait_diam_cube = iris.load(filename_model_mode_diam_sol_ait)[0]
                        sol_acc_diam_cube = iris.load(filename_model_mode_diam_sol_acc)[0]
                        sol_coa_diam_cube = iris.load(filename_model_mode_diam_sol_coa)[0]
                        ins_ait_diam_cube = iris.load(filename_model_mode_diam_ins_ait)[0]
                        ins_acc_diam_cube = iris.load(filename_model_mode_diam_ins_acc)[0]
                        ins_coa_diam_cube = iris.load(filename_model_mode_diam_ins_coa)[0]
                        ins_sup_diam_cube = iris.load(filename_model_mode_diam_ins_sup)[0]
                        # Reconstruct the dictionaries
                        diameters_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_diam_cube, 'soluble_aitken': sol_ait_diam_cube, 'soluble_accumulation': sol_acc_diam_cube, 'soluble_coarse': sol_coa_diam_cube, 'insoluble_aitken': ins_ait_diam_cube, 'insoluble_accumulation': ins_acc_diam_cube, 'insoluble_coarse': ins_coa_diam_cube, 'insoluble_supercoarse': ins_sup_diam_cube}
                        number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]= {'soluble_nucleation': sol_nuc_conc_cube, 'soluble_aitken': sol_ait_conc_cube, 'soluble_accumulation': sol_acc_conc_cube, 'soluble_coarse': sol_coa_conc_cube, 'insoluble_aitken': ins_ait_conc_cube, 'insoluble_accumulation': ins_acc_conc_cube, 'insoluble_coarse': ins_coa_conc_cube, 'insoluble_supercoarse': ins_sup_conc_cube}
                    else: 
                        if number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs] is None: ## this cube hasn't been calculated when reading N_total_all_models_obsmonths[suite_id][model_year][iobs]
                            if grid_resolution=='N96':
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_12(filepath_model_month,particle_density_of_air,modes) ## concentration cubes for each mode, stored in a list
                            else:
                                number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]=calc_N_conc_i_mode_setup_12_regrid(filepath_model_month,particle_density_of_air,modes,target_path)
                        if diameters_all_models_obsmonths[suite_id][model_year][iobs] is None:
                            if grid_resolution=='N96':
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_12(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]) ## mean diameter for each mode, based on number concentraitons per mode
                            else:
                                diameters_all_models_obsmonths[suite_id][model_year][iobs]=calc_diameters_i_mode_setup_12_regrid(filepath_model_month,mode_sigmas,air_density,modes,number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs],target_path) 
                        ## save concentrations for later use
                        # Enable the new split-attributes handling mode of iris
                        iris.FUTURE.save_split_attrs = True
                        sol_nuc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_conc_cube,filename_model_mode_conc_sol_nuc)
                        sol_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_conc_cube,filename_model_mode_conc_sol_ait)
                        sol_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_conc_cube,filename_model_mode_conc_sol_acc)
                        sol_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_conc_cube,filename_model_mode_conc_sol_coa)
                        ins_ait_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_conc_cube,filename_model_mode_conc_ins_ait)
                        ins_acc_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_accumulation']
                        iris.save(ins_acc_conc_cube,filename_model_mode_conc_ins_acc)
                        ins_coa_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_coarse']
                        iris.save(ins_coa_conc_cube,filename_model_mode_conc_ins_coa)
                        ins_sup_conc_cube=number_conc_cubes_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_supercoarse']
                        iris.save(ins_sup_conc_cube,filename_model_mode_conc_ins_sup)
                        ## save diameters for later use
                        sol_nuc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_nucleation']
                        iris.save(sol_nuc_diam_cube,filename_model_mode_diam_sol_nuc)
                        sol_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_aitken']
                        iris.save(sol_ait_diam_cube,filename_model_mode_diam_sol_ait)
                        sol_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_accumulation']
                        iris.save(sol_acc_diam_cube,filename_model_mode_diam_sol_acc)
                        sol_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['soluble_coarse']
                        iris.save(sol_coa_diam_cube,filename_model_mode_diam_sol_coa)
                        ins_ait_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_aitken']
                        iris.save(ins_ait_diam_cube,filename_model_mode_diam_ins_ait)
                        ins_acc_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_accumulation']
                        iris.save(ins_acc_diam_cube,filename_model_mode_diam_ins_acc)
                        ins_coa_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_coarse']
                        iris.save(ins_coa_diam_cube,filename_model_mode_diam_ins_coa)
                        ins_sup_diam_cube=diameters_all_models_obsmonths[suite_id][model_year][iobs]['insoluble_supercoarse']
                        iris.save(ins_sup_diam_cube,filename_model_mode_diam_ins_sup)
                    ## end of 'if os.path.exists(filename_model_mode_diam_ins_sup)' block 
                ## end of i_mode_setup==12 block
                ############################################################
                ## DUST number concentration, where 6-bin CLASSIC dust used
                ############################################################
                if mode_setup==2 or mode_setup==10:
                    filename_model_N_total_w_dust=outdir+'/N_conc_'+model_year+month+'_bin_dust.nc'
                    filename_model_dust_bin_N0=outdir+'/dust_bin_N0_conc_'+model_year+month+'.nc'
                    filename_model_dust_bin_N1=outdir+'/dust_bin_N1_conc_'+model_year+month+'.nc'
                    filename_model_dust_bin_N2=outdir+'/dust_bin_N2_conc_'+model_year+month+'.nc'
                    filename_model_dust_bin_N3=outdir+'/dust_bin_N3_conc_'+model_year+month+'.nc'
                    filename_model_dust_bin_N4=outdir+'/dust_bin_N4_conc_'+model_year+month+'.nc'
                    filename_model_dust_bin_N5=outdir+'/dust_bin_N5_conc_'+model_year+month+'.nc'
                    if os.path.exists(filename_model_dust_bin_N5) and os.path.exists(filename_model_N_total_w_dust):
                        local_cube=iris.load(filename_model_N_total_w_dust)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        N_total_w_dust_all_models_obsmonths[suite_id][model_year][iobs]=local_cube
                        local_cube=iris.load(filename_model_dust_bin_N0)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][0]=local_cube
                        local_cube=iris.load(filename_model_dust_bin_N1)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][1]=local_cube
                        local_cube=iris.load(filename_model_dust_bin_N2)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][2]=local_cube
                        local_cube=iris.load(filename_model_dust_bin_N3)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][3]=local_cube
                        local_cube=iris.load(filename_model_dust_bin_N4)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][4]=local_cube
                        local_cube=iris.load(filename_model_dust_bin_N5)
                        if isinstance(local_cube, iris.cube.CubeList):
                            local_cube=local_cube[0]
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][5]=local_cube
                    else: ## calculate
                        if grid_resolution=='N96':
                            dust_bins_all_models_obsmonths[suite_id][model_year][iobs][0],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][1],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][2],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][3],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][4],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][5],dust_N_total=calculate_dust_6bin_N_conc(filepath_model_month,air_density)
                        else:
                            dust_bins_all_models_obsmonths[suite_id][model_year][iobs][0],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][1],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][2],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][3],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][4],dust_bins_all_models_obsmonths[suite_id][model_year][iobs][5],dust_N_total=calculate_dust_6bin_N_conc_regrid(filepath_model_month,air_density,target_path)
                        N_total_w_dust_all_models_obsmonths[suite_id][model_year][iobs] = N_total_all_models_obsmonths[suite_id][model_year][iobs]+dust_N_total.data
                        N_total_w_dust_all_models_obsmonths[suite_id][model_year][iobs].rename('total_aerosol_number_concentration')
                        N_total_w_dust_all_models_obsmonths[suite_id][model_year][iobs].data
                        # Enable the new split-attributes handling mode of iris
                        iris.FUTURE.save_split_attrs = True
                        iris.save(N_total_w_dust_all_models_obsmonths[suite_id][model_year][iobs],filename_model_N_total_w_dust)
                        for ibin in np.arange(6):
                            dust_bins_all_models_obsmonths[suite_id][model_year][iobs][ibin].data
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][0].rename('dust_bin1_number_concentration')
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][1].rename('dust_bin2_number_concentration')
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][2].rename('dust_bin3_number_concentration')
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][3].rename('dust_bin4_number_concentration')
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][4].rename('dust_bin5_number_concentration')
                        dust_bins_all_models_obsmonths[suite_id][model_year][iobs][5].rename('dust_bin6_number_concentration')
                        iris.save(dust_bins_all_models_obsmonths[suite_id][model_year][iobs][0],filename_model_dust_bin_N0)
                        iris.save(dust_bins_all_models_obsmonths[suite_id][model_year][iobs][1],filename_model_dust_bin_N1)
                        iris.save(dust_bins_all_models_obsmonths[suite_id][model_year][iobs][2],filename_model_dust_bin_N2)
                        iris.save(dust_bins_all_models_obsmonths[suite_id][model_year][iobs][3],filename_model_dust_bin_N3)
                        iris.save(dust_bins_all_models_obsmonths[suite_id][model_year][iobs][4],filename_model_dust_bin_N4)
                        iris.save(dust_bins_all_models_obsmonths[suite_id][model_year][iobs][5],filename_model_dust_bin_N5)
                ## end of 'iobs' loop
            ## end 'model_years' loop
        ## end 'model_paths' loop
    return(N_total_all_models_obsmonths,number_conc_cubes_all_models_obsmonths,diameters_all_models_obsmonths,N_total_w_dust_all_models_obsmonths,dust_bins_all_models_obsmonths)






def add_number_bin(ibin,cube,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams):
    '''
    Add dust bins to number size distribution figures - individual bin plotting separate if needed
    '''
    bin_radius=bin_median_radii[ibin]*1e-6
    bin_sigma=bin_sigma_list[ibin]
    diameter_local=bin_radius*2
    number_local=cube.data[ilev,ilat,ilon]
    pdf_local = lognormal_pdf(np.log(diameter_local*1e09), np.log(bin_sigma),diams)  # factor of 1e09 is to convert from m to nm
    dist = pdf_local*number_local
    return(dist)


def plot_number_bin(ibin,cube,ilev,ilat,ilon,bin_label,bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names):
    '''
    Only plot bins if relatively large compared to total concentrations (across bins)
    '''
    bin_radius=bin_median_radii[ibin]*1e-6
    bin_sigma=bin_sigma_list[ibin]
    diameter_local=bin_radius*2
    number_local=cube.data[ilev,ilat,ilon]
    pdf_local = lognormal_pdf(np.log(diameter_local*1e09), np.log(bin_sigma),diams)  # factor of 1e09 is to convert from m to nm
    dist = pdf_local*number_local
    bin_proportion= dist / total_dist *100
    bin_proportion[np.where(dist < (np.max(total_dist) / 50))]=0 ## anything smaller than 2% contribution (in ANY bin) is masked
    if np.max(bin_proportion)>10.: ## ignore anything less than 5% of the total (in ANY of the nbin size bins)
        plt.fill_between(diams,0,dist,label=bin_label,alpha=0.5,color=bin_names_to_colors[bin_names[ibin]])





def plot_number_size_distribution(diameters_all_models_obsmonths_w_averaging, number_conc_cubes_all_models_obsmonths_w_averaging, dust_bins_all_models_obsmonths_w_averaging, ilev, ilat, ilon, pdf, mode_configurations, mode_setups_list_for_plot, bin_median_radii, bin_sigma_list, obs_name, month_title, obs_year_str, obs_dp_mid, obs_nsd, obs_nsd_16pc, obs_nsd_84pc, df_observations, l_plot_modes, model_colors, model_year_str, model_version_list_for_plot, model_year_list_for_plot, suite_id_list_for_plot, free_or_nudged_list_for_plot, iobs, bin_names_to_colors,bin_names):
    '''
    Function to produce number size distribution figures - model(s) overplotted with observed values
    diameters_all_models_obsmonths_w_averaging - dictionary with [suite_id][model_year][iobs] which need to be accessed using elements of: 'suite_id_list_for_plot' and model_year_list_for_plot - each is mode cube (nlev,nlat,nlon)
    number_conc_cubes_all_models_obsmonths_w_averaging - dictionary of number concentrations matching structure of diameters - each is mode cube
    dust_bins_all_models_obsmonths_w_averaging - dust bin number concentration dictionary - same structure as diameters, number, but with additional 'bin' dimension - each is a bin cube
    ilev, ilat, ilon determined by observation location - could be overwritten for model-model comparison
    pdf - open pdf file where all figures will be saved - based on plot_dir
    mode_configurations is a dictionary (top level: 2,8,11 containing mode_sigmas, mode_names, mode_colors - which need to be mapped for use here)
    mode_setups determines which of the above dictionary elements to use - list_for_plot b/c multiple of same for model/year combinations
    mode sigmas - dictionary of mode sigma values  - must match model values - specified in UKCA code
    bin_median_radii - from table 3 of AJones doc 'Dust_CLASSIC_into_modes.doc'
    bin_sigma_list - must match model values, as specified in UM CLASSIC code
    obs_name - based on GASSP observation file
    month_title - based on GASSP observation file
    obs_year_str - based on GASSP observation file and potentially l_average_obs_years, which occurs immediately prior to plotting if relevant
    obs_dp_mid - observation diameter mid-point for bins - array
    obs_nsd - observation concentrations for bins - array
    obs_nsd_16pc - 16th percentile of observation concnetrations for bins (based on sub-monthly data) - array
    obs_nsd_84pc - 84th percentile of observation concnetrations for bins (based on sub-monthly data) - array
    df_observations is the full pandas dataframe - used to get lat/lon for inset figure
    l_plot_modes - True/False logical - overplot all model mode concentrations, or just total
    model_colors - list of colors to be used for plotting model output - maximum of 7 models
    model_year_str - specifc to plot. May be based on l_average_model_years
    model_version_list_for_plot - list (may be single item) of model version strings, read from namelist_outputs
    model_year_list_for_plot - list (may be single item) of model year strings, read from namelist_outputs - used to define model_year and read from data structures
    suite_id_list_for_plot - list (may be single item) of model title strings, read from namelist_outputs
    free_or_nudged_list_for_plot - list (may be single item) of strings specifying 'free' for free-running or 'nudged' for nudged towards meteorological fields, read from namelist_outputs
    iobs - the index of observations being processed - used to read diameters, number_conc, dust_bins
    '''
    font_size=20
    mp.rcParams['axes.labelsize'] = font_size*1.
    mp.rcParams['axes.linewidth'] = font_size*0.05
    mp.rcParams['axes.titlesize'] = font_size*0.9
    mp.rcParams['legend.fontsize'] = font_size*0.7
    mp.rcParams['xtick.labelsize'] = font_size*1.
    mp.rcParams['ytick.labelsize'] = font_size*1.
    mp.rcParams['lines.linewidth'] = font_size*0.15
    ## set bounds for number distribution 
    first_bound = 1     # this is the lower limit [nm]
    last_bound = 10000  # upper limit
    n_bins = 100        # number of bins for plot discretization
    diams = np.logspace(np.log(first_bound),np.log(last_bound),num=n_bins,base=np.exp(1)) ## x-axis values (particle diameters, nm)
    fig=plt.figure(figsize=(15, 10)) ## figsize avoids y-axis label cutoff
    ax_a=fig.add_subplot(111)
    ax_a.set_xlabel("Particle diameter (nm)")
    ax_a.set_ylabel("dN/dlogD  (cm$^{-3}$)")
    ax_a.set_title(obs_name+' ('+obs_year_str+' '+month_title+')\n Model(s) '+str(model_version_list_for_plot)+' '+model_year_str)
    for imodel,model_name in enumerate(suite_id_list_for_plot):
        suite_id= suite_id_list_for_plot[imodel] ## same as model_name
        model_year= model_year_list_for_plot[imodel]
        model_version_text= model_version_list_for_plot[imodel]
        free_or_nudged_text=free_or_nudged_list_for_plot[imodel]
        ## mode properties may be distinct for each model
        mode_setup = int(mode_setups_list_for_plot[imodel][suite_id])
        mode_sigmas = mode_configurations[mode_setup]['mode_sigmas']
        modes = mode_sigmas.keys()
        mode_names = mode_configurations[mode_setup]['mode_names']
        mode_colors = mode_configurations[mode_setup]['mode_colors']
        mode_names_to_colors = dict(zip(mode_names, mode_colors))
        #print('processing diameters and number concentrations for '+str(iobs)+' and '+model_name)
        diameter_cubes= diameters_all_models_obsmonths_w_averaging[suite_id][model_year][iobs]
        total_dist = np.zeros((n_bins))  # the collective distribution of all modes
        total_dist_w_dust= np.zeros((n_bins)) ## copy of above with additon dust bin data included
        number_conc_cubes= number_conc_cubes_all_models_obsmonths_w_averaging[suite_id][model_year][iobs]
        if mode_setup==2 or mode_setup==10:
            N_bin_1=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][0]
            N_bin_2=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][1]
            N_bin_3=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][2]
            N_bin_4=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][3]
            N_bin_5=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][4]
            N_bin_6=dust_bins_all_models_obsmonths_w_averaging[suite_id][model_year][iobs][5]
        for imode,mode in enumerate(diameter_cubes): ## cube for each mode, references as labed in the diameter dictionary
            diameter_local = diameter_cubes[mode][ilev,ilat,ilon]
            number_local = number_conc_cubes[mode][ilev,ilat,ilon]
            # Evaluate the mode in each diameter bin (slow step)
            pdf_local = lognormal_pdf(np.log(diameter_local.data*1e09), np.log(mode_sigmas[mode]),diams)  # factor of 1e09 is to convert from m to nm
            # then multiply by the number of particles in the mode
            dist = pdf_local*number_local.data
            total_dist += dist  # add this mode to the total
            total_dist_w_dust += dist  # add this mode to the total 
        if l_plot_modes: ## GLOMAP modes to be plotted
            for imode, mode in enumerate(diameter_cubes):
                ## Only plot modes that are relatively large compared to total (across all bins)
                diameter_local = diameter_cubes[mode][ilev,ilat,ilon]
                number_local = number_conc_cubes[mode][ilev,ilat,ilon]
                # Evaluate the mode in each diameter bin (slow step)
                pdf_local = lognormal_pdf(np.log(diameter_local.data*1e09), np.log(mode_sigmas[mode]),diams)  # factor of 1e09 is to convert from m to nm
                # then multiply by the number of particles in the mode
                dist = pdf_local*number_local.data
                mode_proportion= dist / total_dist *100
                mode_proportion[np.where(dist < (np.max(total_dist) / 50))]=0 ## anything smaller than 2% contribution (in ANY bin) is masked
                if np.max(mode_proportion)>10.: ## ignore anything less than 5% of the total (in ANY of the nbin size bins)
                    plt.fill_between(diams,0,dist,label=mode,alpha=0.5,color=mode_names_to_colors[mode])
        # end for plot_modes
        if mode_setup==2 or mode_setup==10:
            total_dist_w_dust += add_number_bin(0,N_bin_1,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
            total_dist_w_dust += add_number_bin(1,N_bin_2,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
            total_dist_w_dust += add_number_bin(2,N_bin_3,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
            total_dist_w_dust += add_number_bin(3,N_bin_4,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
            total_dist_w_dust += add_number_bin(4,N_bin_5,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
            total_dist_w_dust += add_number_bin(5,N_bin_6,ilev,ilat,ilon,bin_median_radii,bin_sigma_list,diams)
        if l_plot_modes and (mode_setup==2 or mode_setup==10): ## dust bins 
            plot_number_bin(0,N_bin_1,ilev,ilat,ilon,'bin_1',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
            plot_number_bin(1,N_bin_2,ilev,ilat,ilon,'bin_2',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
            plot_number_bin(2,N_bin_3,ilev,ilat,ilon,'bin_3',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
            plot_number_bin(3,N_bin_4,ilev,ilat,ilon,'bin_4',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
            plot_number_bin(4,N_bin_5,ilev,ilat,ilon,'bin_5',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
            plot_number_bin(5,N_bin_6,ilev,ilat,ilon,'bin_6',bin_median_radii,bin_sigma_list,diams,total_dist,bin_names_to_colors,bin_names)
        # Plot the *total* including dust only
        #plt.plot(diams,total_dist,label='Total '+model_version_text+'\n('+suite_id+' '+model_year+' '+free_or_nudged_text+')' ,color=model_colors[imodel])
        ## Only plot dust total if makes significant contribution to total
        dust_max= np.max(total_dist_w_dust)
        dust_difference= total_dist_w_dust - total_dist
        dust_proportion= dust_difference / total_dist *100
        dust_proportion[np.where(dust_difference < (dust_max/20))]=0 ## anything smaller than 5% contribution to total is masked
        #if np.max(dust_proportion)>0:
        if model_year[0:4]==model_year[5:9] and len(model_year)==9: ## avoid duplication in single-year single-model case
            model_year_title=model_year[0:4]
        else:
            model_year_title=model_year
        plt.plot(diams,total_dist_w_dust,label=suite_id+' '+model_version_text+'\n('+model_year_title+' '+free_or_nudged_text+')',color=model_colors[imodel])
    # end for imodel loop
    plt.plot(obs_dp_mid,obs_nsd,color='k',label='Observed') ## black for observations b/c model colors automatically determined for maximum contrast
    plt.plot(obs_dp_mid,obs_nsd_16pc,color='k',linestyle='dashed',label='Obs. 16th percentile')
    plt.plot(obs_dp_mid,obs_nsd_84pc,color='k',linestyle='dashed', label='Obs. 84th percentile')
    plt.xscale('log')
    plt.grid()
    handles, labels = plt.gca().get_legend_handles_labels()
    nlegend_items=  len(labels)
    if nlegend_items <= 8:
        leg=plt.legend(loc='upper right',bbox_to_anchor=(1,1))
        mp.rcParams['legend.fontsize'] = font_size*1
    elif nlegend_items <= 12:
        mp.rcParams['legend.fontsize'] = font_size*0.8
        ymin, ymax = ax_a.get_ylim()
        # Set the new y-axis limits to higher values
        new_ymax = ymax * 1.3
        ax_a.set_ylim(ymin, new_ymax)
        leg=plt.legend(ncol=2, bbox_to_anchor=(1,1), loc= 'upper right')
    elif nlegend_items < 16:
        mp.rcParams['legend.fontsize'] = font_size*0.7
        ymin, ymax = ax_a.get_ylim()
        # Set the new y-axis limits to higher values
        new_ymax = ymax * 1.4
        ax_a.set_ylim(ymin, new_ymax)
        leg=plt.legend(ncol=2, bbox_to_anchor=(1,1), loc= 'upper right')
    else:
        mp.rcParams['legend.fontsize'] = font_size*0.6
        ymin, ymax = ax_a.get_ylim()
        # Set the new y-axis limits to higher values
        new_ymax = ymax * 1.5
        ax_a.set_ylim(ymin, new_ymax)
        leg=plt.legend(ncol=3, bbox_to_anchor=(1,1), loc= 'upper right')
    ## add map insert
    obs_lat=df_observations['lat'][iobs]
    obs_lon=df_observations['lon'][iobs]
    bbox = ax_a.get_position() ## gets a bounding box for the original axis in figure coordinates, to place inset figure
    inset_left= bbox.x0 + 0.01 ## slight adjustment from axis position
    inset_bottom = bbox.y1 - 0.22 ## near top of figure
    inset_width= 0.3 * bbox.width ## scale width relative to ax_a width
    inset_height= 0.3 * bbox.height 
    inset_ax = fig.add_axes([inset_left, inset_bottom, inset_width, inset_height], projection=ccrs.PlateCarree())  # Adjust position and size relative to bbox - cartopy needs projection
    inset_alpha=0.5
    inset_ax.patch.set_alpha(inset_alpha)  # Set alpha for the inset's background (0.0 = fully transparent, 1.0 = opaque)
    ## Basemap package superceded by cartopy 
    #m = Basemap(projection='cyl', llcrnrlat=-90, urcrnrlat=90, llcrnrlon=-180, urcrnrlon=180, ax=inset_ax)
    #coastlines=m.drawcoastlines()
    #coastlines.set_alpha(inset_alpha)  # Set transparency for coastlines
    #m.scatter(obs_lon, obs_lat, latlon=True, color='red', s=80, alpha=1.)#, label='Observation Site')
    inset_ax.set_extent([-180, 180, -90, 90], crs=ccrs.PlateCarree())
    # Draw coastlines
    coastlines = inset_ax.coastlines()
    coastlines.set_alpha(inset_alpha)  # Set transparency for coastlines
    # Scatter plot for observation sites
    inset_ax.scatter(obs_lon, obs_lat, color='red', s=80, alpha=1., transform=ccrs.PlateCarree())  # Add transform argument
    pdf.savefig(fig,dpi=300)
    plt.close()






if __name__ == "__main__": #If called from the command line as a script then run the "main" function
        main()























































