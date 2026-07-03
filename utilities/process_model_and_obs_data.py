## Utility functions to relabel, regrid, compile, subset, initialize structures, 
## for model and observation data

import numpy as np
from netCDF4 import Dataset as nd
import pandas as pd
import iris
from iris.cube import CubeList
import matplotlib.pyplot as plt
import os  ## to check existence of paths
import sys
import math
from pathlib import Path
from sklearn.metrics import mean_squared_error

## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

from aerosol_evaluation_toolkit.utilities.get_lat_lon import get_lat_lon_and_indices


def get_model_year_str(model_years,nmodels):
    '''
    Calculate and return model_year_str where years may not be identical across models and 
    there may be multiple years for each model suite_id (accessed as lists here)
    '''
    model_year_min=30000
    model_year_max=0
    for imodel in np.arange(nmodels):
        model_years_local= model_years[imodel]
        if int(model_years_local[0]) < model_year_min:
            print('replacing old min '+str(model_year_min)+' with '+model_years_local[0])
            model_year_min= int(model_years_local[0])
        if int(model_years_local[-1]) > model_year_max:
            print('replacing old max '+str(model_year_max)+' with '+model_years_local[-1])
            model_year_max= int(model_years_local[-1])
    if int(model_year_min)==int(model_year_max):
        model_year_str=str(model_year_min)
    else:
        model_year_str=str(model_year_min)+'_'+str(model_year_max)
    return(model_year_str)


def get_season(month):
    '''
    convert individual month labels into associated season labels - for use within seasonal averaging code
    '''
    if month in ['jan','feb','dec']:
        return('DJF')
    if month in ['mar','apr','may']:
        return('MAM')
    if month in ['jun','jul','aug']:
        return('JJA')
    if month in ['sep','oct','nov']:
        return('SON')

def get_half_year(month):
    '''
    convert individual month labels into half-year labels - for use within half-year averaging code
    '''
    if month in ['oct','nov','dec','jan','feb','mar']:
        return('ONDJFM')
    if month in ['apr','may','jun','jul','aug','sep']:
        return('AMJJAS')



def dictionary_initialization(suite_ids,model_years,month_season_list):
    '''
    Initialize nested dictionaries with 3 nested layers for model data
    1) suite_id, 2) years, and 3) month_seasons
    The final sub-dictionaries can be filled with any item. Intended to be cubes here
    Can be accessed using strings as:
    dictionary_all_models_seasons[suite_id][model_year][month_season]
    or sub-layers can be accessed as, e.g.:
    for model_name, model_specific_data in dictionary.items():
        for year in model_specific_data.keys(): ## etc.
    '''
    # Initialize dictionaries to store model data across all years at months where observational data is non-zero
    dictionary_all_models_seasons = {}
    # Iterate over model_version and model_years to populate the dictionary structure
    # Each dictionary needs to be initialized distinctly to avoid coupling, but follows same code structure
    # Iterate over model_version and model_years to populate each dictionary
    for model, years in zip(suite_ids, model_years):
        # Initialize a new model dictionary for each model
        dictionary_all_models_seasons[model] = {}
        # Iterate over years to populate each model dictionary
        for year in years:
            # Initialize a new year dictionary for each year
            dictionary_all_models_seasons[model][year] = {}
            # Initialize each observation with None data within each model/year sub-dictionary
            for season in month_season_list:
                dictionary_all_models_seasons[model][year][season] = None
    return(dictionary_all_models_seasons)



def obs_station_subsets(month_target,month_original,month_subset,station_original,station_subset,value_original,value_subset,year_original,year_subset,ilat_original,ilat_subset,ilon_original,ilon_subset,ilev_original,ilev_subset):
    '''
    Retrieve specific subsets of each list that match month_target text - used within obs_station_data_compilation below
    '''
    station_subset.append(station_original[np.where(month_original==month_target)])
    month_subset.append(month_original[np.where(month_original==month_target)])
    value_subset.append(value_original[np.where(month_original==month_target)])
    year_subset.append(year_original[np.where(month_original==month_target)])
    ilat_subset.append(ilat_original[np.where(month_original==month_target)])
    ilon_subset.append(ilon_original[np.where(month_original==month_target)])
    ilev_subset.append(ilev_original[np.where(month_original==month_target)])
    return(month_subset,station_subset,value_subset,year_subset,ilat_subset,ilon_subset,ilev_subset)



def obs_station_data_compilation(obs_str_pre_year,obs_str_post_year,observation_years,obs_data_directory,var_cube_name,month_season_mapping):
    '''
    Wrapper for obs_station_subsets function to put obs. station data into merged lists that correspond to month_season values in 'month_season_mapping'
    '''
    obs_station_list=[]
    obs_value_list=[]
    obs_month_list=[]
    obs_year_list=[]
    obs_ilat_list=[]
    obs_ilon_list=[]
    obs_ilev_list=[] ## here processing station data, so always 0, but this designed to provide flexibility for future comparisons w/ in-situ for other variables
    month_target_list=list(month_season_mapping.keys())
    for iobs_year in np.arange(len(observation_years)):
        obs_year=observation_years[iobs_year]
        #print(obs_year)
        obs_filename=obs_data_directory+obs_str_pre_year+str(obs_year)+obs_str_post_year
        var_obs_nc= nd(obs_filename)
        obs_aod=var_obs_nc.variables[var_cube_name][:] ## written out as obs_value_list
        nobs=len(obs_aod)
        obs_ilat=var_obs_nc['ilat'][:]
        obs_ilon=var_obs_nc['ilon'][:]
        obs_month=var_obs_nc['month'][:]
        obs_station=var_obs_nc['station_name'][:]
        obs_year_replicated=np.repeat(obs_year,nobs)
        #print(obs_year_replicated)
        obs_ilev= np.repeat(0,nobs) ## not needed here, but future-proofing
        for imonth_season in np.arange(len(month_target_list)): ## append obs data from each month_season included in list
            month_target=month_target_list[imonth_season]
            obs_month_list,obs_station_list,obs_value_list,obs_year_list,obs_ilat_list,obs_ilon_list,obs_ilev_list=obs_station_subsets(month_target,obs_month,obs_month_list,obs_station,obs_station_list,obs_aod,obs_value_list,obs_year_replicated,obs_year_list,obs_ilat,obs_ilat_list,obs_ilon,obs_ilon_list,obs_ilev,obs_ilev_list)
        ## list comprehension to flatten lists of lists into single list
        obs_month_merged_list= [item for sublist in obs_month_list for item in sublist]
        obs_station_merged_list= [item for sublist in obs_station_list for item in sublist]
        obs_value_merged_list= [item for sublist in obs_value_list for item in sublist]
        obs_year_merged_list= [item for sublist in obs_year_list for item in sublist]
        #print(obs_year_merged_list)
        obs_ilat_merged_list= [item for sublist in obs_ilat_list for item in sublist]
        obs_ilon_merged_list= [item for sublist in obs_ilon_list for item in sublist]
        obs_ilev_merged_list= [item for sublist in obs_ilev_list for item in sublist]
        ## Rename month_season values to match season_list as specified for model data
        obs_month_merged_list_renamed= [month_season_mapping.get(item, item) for item in obs_month_merged_list]
    return(obs_month_merged_list_renamed,obs_station_merged_list,obs_value_merged_list,obs_year_merged_list,obs_ilat_merged_list,obs_ilon_merged_list,obs_ilev_merged_list)


def average_over_months_seasons(month_or_season_list,obs_value_merged_list,obs_ilat_list,obs_ilon_list,obs_ilev_list,obs_month_list,obs_year_list,month_season_mapping):
    '''
    Subselects rows of pandas dataframe that share ilat/ilon/ilev/month IF month is in the specificed month_or_season_list
    Additionally, month_or_season_list may contain seasons (e.g. 'DJF') or half-year ('ONDJFM' or 'AMJJAS')
    averages within months at same location
    returns concatenated pandas dataframe with revised index - some/all months may be empty, so returned df may be empty too
    '''
    obs_data= {'value':obs_value_merged_list,'ilat':obs_ilat_list,'ilon':obs_ilon_list,'ilev':obs_ilev_list,'month':obs_month_list,'year':obs_year_list}
    obs_df= pd.DataFrame(obs_data)
    # months are just months, so no issue. But, seasons and half-years may need renaming for consistency 
    obs_df_season_list=list(obs_df['month'].apply(get_season))
    obs_df_season_list_renamed= [month_season_mapping.get(item, item) for item in obs_df_season_list]
    obs_df['season'] = obs_df_season_list_renamed
    obs_df_half_year_list=list(obs_df['month'].apply(get_half_year))
    obs_df_half_year_list_renamed= [month_season_mapping.get(item, item) for item in obs_df_half_year_list]
    obs_df['half_year'] = obs_df_half_year_list_renamed
    all_average_results=[]
    for month_season in month_or_season_list:
        print(month_season)
        filtered_df=obs_df[(obs_df['month'].isin([month_season])) | (obs_df['season'].isin([month_season])) | (obs_df['half_year'].isin([month_season]))]
        average_of_filtered_values= filtered_df.groupby(['ilat','ilon','ilev']).agg(value=('value','mean'), year=('year','first')).reset_index() #.agg() applies different aggregation functions to the groupby object. 
        average_of_filtered_values['month_or_season']=month_season
        all_average_results.append(average_of_filtered_values)
        revised_index_average_df= pd.concat(all_average_results, ignore_index=True)
    return(revised_index_average_df)



def obs_array_data_subselection(obs_str_pre_year,obs_str_post_year,observation_years,obs_data_directory,var_cube_name,target_cube,month_or_season_list,lon_list,lat_list,month_season_mapping):
    '''
    Compiles subset of lists into pandas df according to elements of month_or_season_list
    Returns averages within ilat/ilon/ilev/month combinations across years for each month_season element of month_or_season_list
    obs_str_pre_year and obs_str_post_year will surround the varying value of 'year' in data source filenames - will vary between sources
    var_cube_name needed to extract correct variable
    target_cube used to identify ilat and ilon values for comparion to model output
    ''' 
    month_list=['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']
    lon_grid,lat_grid= np.meshgrid(lon_list,lat_list) ## note order of lat lon - meshgrid used to identify non_zero_indices or N96 arrays with many zero (masked) values
    obs_value_average_list=[]  ## lists will be returned
    obs_month_season_average_list=[]
    obs_year_average_list=[]
    obs_ilat_average_list=[]
    obs_ilon_average_list=[]
    obs_ilev_average_list=[] ## always 0 for station data, but this designed to provide flexibility for future comparisons w/ in-situ for other variables
    for iobs_year in np.arange(len(observation_years)): ## treat values in each year distinctly - multi-year averaging may happen elsewhere as defined by l_average_obs_years
        obs_year=observation_years[iobs_year]
        obs_filename=obs_data_directory+obs_str_pre_year+str(obs_year)+obs_str_post_year
        if not os.path.exists(obs_filename):
            print('No observation data for :'+observation_years[iobs_year])
        else:
            var_obs_nc= nd(obs_filename)
            obs_var_array_all_months=var_obs_nc.variables[var_cube_name][:] ## written out as obs_value_list
            obs_value_list=[] ## local lists within observation year  used to create pandas df and average within ilat/ilon/ilev/month combinations (averaged_df)
            obs_ilat_list=[]
            obs_ilon_list=[]
            obs_ilev_list=[]
            obs_month_list=[]
            obs_year_list=[]
            obs_value_list=[]
            for imonth in np.arange(len(month_list)): ## append non-zero obs data from each month into local lists
                non_zero_indices= obs_var_array_all_months[imonth,:] != 0
                obs_value_list.append(obs_var_array_all_months[imonth,non_zero_indices]) 
                obs_lat_list=lat_grid[non_zero_indices]
                obs_lon_list=lon_grid[non_zero_indices]
                for ilon in np.arange(len(obs_lon_list)):
                    lats,lons,ilat,ilon=get_lat_lon_and_indices(target_cube, obs_lat_list[ilon], obs_lon_list[ilon]) # ilat and ilon on target_cube grid
                    obs_ilat_list.append(ilat)
                    obs_ilon_list.append(ilon)
                    obs_ilev_list.append(0) ## here always zero, but will change w/ flights
                    obs_month_list.append(month_list[imonth])
                    obs_year_list.append(obs_year)
                obs_value_merged_list= [item for sublist in obs_value_list for item in sublist]
            ## Call to above funtion to average within elements of month_or_season_list, which may be a) months, b) seasons, or c) half-years
            averaged_df=average_over_months_seasons(month_or_season_list,obs_value_merged_list,obs_ilat_list,obs_ilon_list,obs_ilev_list,obs_month_list,obs_year_list,month_season_mapping)
            obs_value_average_list.extend(list(averaged_df['value']))
            obs_ilat_average_list.extend(list(averaged_df['ilat']))
            obs_ilon_average_list.extend(list(averaged_df['ilon']))
            obs_ilev_average_list.extend(list(averaged_df['ilev']))
            obs_month_season_average_list.extend(list(averaged_df['month_or_season']))
            obs_year_average_list.extend(list(averaged_df['year']))
    return(obs_month_season_average_list,obs_value_average_list,obs_year_average_list,obs_ilat_average_list,obs_ilon_average_list,obs_ilev_average_list)




def average_obs_w_proportion(df_obs,nobs_years):
    '''
    Average observation values across years and calculate proportion of years where obs was available at specified station
    1) Separate unique observations (no replicants of station name / month_season pairs) from non-unique, 
    2) average non-unique values, 
    3) calculate proportions of years data available, and 
    4) merge into a single dataframe to return
    '''
    average_obs_index_list=[] ## for lists of indices where averaging across years is needed for specific observation_location/month comparison -- used by all code blocks a) plot averages, b) plot non-averaged
    average_obs_month_list=[]
    average_obs_name_list=[]
    df_unique_obs_subset= df_obs.groupby(['name','month_season']).filter(lambda x: len(x)==1) ## observations where combinations of name/month_season are unique
    df_non_unique_obs_subset= df_obs.groupby(['name','month_season']).filter(lambda x: len(x)>1) ## observations where combinations of name/month are multiple -- requires additional index information for averaging
    non_unique_obs_indices_dictionary = df_non_unique_obs_subset.groupby(['name', 'month_season']).apply(lambda x: x.index.tolist(), include_groups=False).to_dict() ## include_groups excludes pandas groupings from the lambda operation
    nobs_average= len(non_unique_obs_indices_dictionary)
    ## sometimes no averaging required, but proportion still needs to be added for consistent display
    if df_non_unique_obs_subset.shape[0]==0:
        proportion_fill_value = round(1/nobs_years*100/20)*20 ## /20 within round, then multiple 20 to push values onto scale 0,20,40,60,80,100 but need to remove zeros
        if proportion_fill_value<20: ## remove zeros 
            proportion_fill_value=20
        df_unique_obs_subset.insert(7,'proportion_of_years',np.repeat(proportion_fill_value,df_unique_obs_subset.shape[0]))
        df_unique_and_averaged_observations_all_years=df_unique_obs_subset
    else:
        ## store non_unique obs keys for later averaging
        for (name, month_season),indices in non_unique_obs_indices_dictionary.items():
            average_obs_index_list.append(indices)
            average_obs_month_list.append(month_season)
            average_obs_name_list.append(name)
        proportion_fill_value = round(1/nobs_years*100/20)*20 ## /20 within round, then multiple 20 to push values onto scale 0,20,40,60,80,100 but need to remove zeros
        if proportion_fill_value<20:
            proportion_fill_value=20
        df_unique_obs_subset.insert(7,'proportion_of_years',np.repeat(proportion_fill_value,df_unique_obs_subset.shape[0]))
        ## actual calculation of average values, inserting all associated information into new 'averaged' lists
        averaged_obs_month_season_list=[]
        averaged_obs_year_list=[]
        averaged_obs_name_list=[]
        averaged_obs_ilat_list=[]
        averaged_obs_ilon_list=[]
        averaged_obs_ilev_list=[]
        averaged_obs_value_list=[]
        averaged_obs_proportion_list=[]
        for key, index_list in non_unique_obs_indices_dictionary.items():
            name, month_season = key  # Unpack the tuple key used in the dictionary creation, since name and month_season used to determine non-uniqueness and need for averaging
            # Access the rows from the non-unique DataFrame using the indices
            subset_df = df_non_unique_obs_subset.loc[index_list]
            averaged_obs_name_list.append(subset_df['name'][index_list[0]]) ## index_list is the set of indices associated with the pandas dataframes. Indices are needed to access elements of dataframes
            averaged_obs_month_season_list.append(subset_df['month_season'][index_list[0]])
            averaged_obs_ilat_list.append(subset_df['ilat'][index_list[0]])
            averaged_obs_ilon_list.append(subset_df['ilon'][index_list[0]])
            averaged_obs_ilev_list.append(subset_df['ilev'][index_list[0]])
            nyear_local= len(index_list)
            year_str_local=''
            value_sum=0
            for iyear in np.arange(nyear_local):
                if iyear==0:
                    #print(subset_df['year'][index_list[iyear]])
                    year_str_local+=subset_df['year'][index_list[iyear]]
                else:
                    year_str_local+='_'+subset_df['year'][index_list[iyear]]
                value_sum+=subset_df['value'][index_list[iyear]]
            averaged_obs_value_list.append(value_sum/nyear_local)
            averaged_obs_year_list.append(year_str_local)
            averaged_obs_proportion_list.append(round((nyear_local / nobs_years)*100/20) * 20) ## Divide 20 within round, then multiply 20 to rescale. Brings all values into 0,20,40,60,80,100 proportions for plotting
        ## Combine newly calculated non-unique (name / month_season) lists with unique df
        ## new lists to append to existing unique dataframe lists
        unique_and_non_unique_obs_month_season_list=df_unique_obs_subset['month_season'].tolist()
        unique_and_non_unique_obs_month_season_list.extend(averaged_obs_month_season_list)
        unique_and_non_unique_obs_year_list=df_unique_obs_subset['year'].tolist()
        unique_and_non_unique_obs_year_list.extend(averaged_obs_year_list)
        unique_and_non_unique_obs_name_list=df_unique_obs_subset['name'].tolist()
        unique_and_non_unique_obs_name_list.extend(averaged_obs_name_list)
        unique_and_non_unique_obs_ilat_list=df_unique_obs_subset['ilat'].tolist()
        unique_and_non_unique_obs_ilat_list.extend(averaged_obs_ilat_list)
        unique_and_non_unique_obs_ilon_list=df_unique_obs_subset['ilon'].tolist()
        unique_and_non_unique_obs_ilon_list.extend(averaged_obs_ilon_list)
        unique_and_non_unique_obs_ilev_list=df_unique_obs_subset['ilev'].tolist()
        unique_and_non_unique_obs_ilev_list.extend(averaged_obs_ilev_list)
        unique_and_non_unique_obs_value_list=df_unique_obs_subset['value'].tolist()
        unique_and_non_unique_obs_value_list.extend(averaged_obs_value_list)
        unique_and_non_unique_obs_proportion_list=df_unique_obs_subset['proportion_of_years'].tolist()
        unique_and_non_unique_obs_proportion_list.extend(averaged_obs_proportion_list)
        ## remake pandas dataframe
        unique_and_averaged_observations_all_years = {'name': unique_and_non_unique_obs_name_list, 'year': unique_and_non_unique_obs_year_list, 'month_season': unique_and_non_unique_obs_month_season_list, 'ilat': unique_and_non_unique_obs_ilat_list, 'ilon': unique_and_non_unique_obs_ilon_list, 'ilev': unique_and_non_unique_obs_ilev_list, 'value': unique_and_non_unique_obs_value_list, 'proportion_of_years': unique_and_non_unique_obs_proportion_list}
        df_unique_and_averaged_observations_all_years= pd.DataFrame(unique_and_averaged_observations_all_years)
        ## end else where averaging needed
    return(df_unique_and_averaged_observations_all_years)


def average_obs_by_gridbox_w_proportion(df_obs,nobs_years):
    '''
    Average observation values across years and calculate proportion of years where obs was available at specified ilat/ilon/ilev (rather than station as above)
    1) Separate unique observations (no replicants of ilat/ilon/ilev / month_season pairs) from non-unique, 
    2) average non-unique values, 
    3) calculate proportions of years data available, and 
    4) merge into a single dataframe to return
    '''
    average_obs_index_list=[] ## for lists of indices where averaging across years is needed for specific observation_location/month comparison -- used by all code blocks a) plot averages, b) plot non-averaged
    average_obs_month_list=[]
    average_obs_ilat_list=[]
    average_obs_ilon_list=[]
    average_obs_ilev_list=[]
    df_unique_obs_subset= df_obs.groupby(['ilat','ilon','ilev','month_season']).filter(lambda x: len(x)==1) ## observations where combinations of ilat/ilon/ilev//month_season are unique
    df_non_unique_obs_subset= df_obs.groupby(['ilat','ilon','ilev','month_season']).filter(lambda x: len(x)>1) ## observations where combinations of ilat/ilon/ilev/month are multiple -- requires additional index information for averaging
    non_unique_obs_indices_dictionary = df_non_unique_obs_subset.groupby(['ilat','ilon','ilev','month_season']).apply(lambda x: x.index.tolist(), include_groups=False).to_dict() ## include_groups excludes pandas groupings from the lambda operation
    nobs_average= len(non_unique_obs_indices_dictionary)
    ## sometimes no averaging required, but proportion still needs to be added for consistent display
    if df_non_unique_obs_subset.shape[0]==0:
        proportion_fill_value = round(1/nobs_years*100/20)*20 ## /20 within round, then multiple 20 to push values onto scale 0,20,40,60,80,100 but need to remove zeros
        if proportion_fill_value<20: ## remove zeros 
            proportion_fill_value=20
        df_unique_obs_subset.insert(6,'proportion_of_years',np.repeat(proportion_fill_value,df_unique_obs_subset.shape[0])) # 6 not 7 as above function b/c no 'name'
        df_unique_and_averaged_observations_all_years=df_unique_obs_subset
    else:
        ## store non_unique obs keys for later averaging - LR not actually used
        for (ilat, ilon, ilev, month_season),indices in non_unique_obs_indices_dictionary.items():
            average_obs_index_list.append(indices)
            average_obs_month_list.append(month_season)
            average_obs_ilat_list.append(ilat)
            average_obs_ilon_list.append(ilon)
            average_obs_ilev_list.append(ilev)
        proportion_fill_value = round(1/nobs_years*100/20)*20 ## /20 within round, then multiple 20 to push values onto scale 0,20,40,60,80,100 but need to remove zeros
        if proportion_fill_value<20:
            proportion_fill_value=20
        df_unique_obs_subset.insert(6,'proportion_of_years',np.repeat(proportion_fill_value,df_unique_obs_subset.shape[0])) ## 6 not 7 as above function b/c no 'name'
        ## actual calculation of average values, inserting all associated information into new 'averaged' lists
        averaged_obs_month_season_list=[]
        averaged_obs_year_list=[]
        averaged_obs_ilat_list=[]
        averaged_obs_ilon_list=[]
        averaged_obs_ilev_list=[]
        averaged_obs_value_list=[]
        averaged_obs_proportion_list=[]
        for key, index_list in non_unique_obs_indices_dictionary.items():
            ilat, ilon, ilev, month_season = key  # Unpack the tuple key used in the dictionary creation, since these headers used to determine non-uniqueness, needed for averaging
            # Access the rows from the non-unique DataFrame using the indices
            subset_df = df_non_unique_obs_subset.loc[index_list]
            averaged_obs_month_season_list.append(subset_df['month_season'][index_list[0]]) ## index_list is the set of indices associated with the pandas dataframes. Indices are needed to access elements of dataframes
            averaged_obs_ilat_list.append(subset_df['ilat'][index_list[0]])
            averaged_obs_ilon_list.append(subset_df['ilon'][index_list[0]])
            averaged_obs_ilev_list.append(subset_df['ilev'][index_list[0]])
            nyear_local= len(index_list)
            year_str_local=''
            value_sum=0
            for iyear in np.arange(nyear_local):
                if iyear==0:
                    #print(subset_df['year'][index_list[iyear]])
                    year_str_local+=subset_df['year'][index_list[iyear]]
                else:
                    year_str_local+='_'+subset_df['year'][index_list[iyear]]
                value_sum+=subset_df['value'][index_list[iyear]]
            averaged_obs_value_list.append(value_sum/nyear_local)
            averaged_obs_year_list.append(year_str_local)
            averaged_obs_proportion_list.append(round((nyear_local / nobs_years)*100/20) * 20) ## Divide 20 within round, then multiply 20 to rescale. Brings all values into 0,20,40,60,80,100 proportions for plotting
        ## Combine newly calculated non-unique (name / month_season) lists with unique df
        ## new lists to append to existing unique dataframe lists
        unique_and_non_unique_obs_month_season_list=df_unique_obs_subset['month_season'].tolist()
        unique_and_non_unique_obs_month_season_list.extend(averaged_obs_month_season_list)
        unique_and_non_unique_obs_year_list=df_unique_obs_subset['year'].tolist()
        unique_and_non_unique_obs_year_list.extend(averaged_obs_year_list)
        unique_and_non_unique_obs_ilat_list=df_unique_obs_subset['ilat'].tolist()
        unique_and_non_unique_obs_ilat_list.extend(averaged_obs_ilat_list)
        unique_and_non_unique_obs_ilon_list=df_unique_obs_subset['ilon'].tolist()
        unique_and_non_unique_obs_ilon_list.extend(averaged_obs_ilon_list)
        unique_and_non_unique_obs_ilev_list=df_unique_obs_subset['ilev'].tolist()
        unique_and_non_unique_obs_ilev_list.extend(averaged_obs_ilev_list)
        unique_and_non_unique_obs_value_list=df_unique_obs_subset['value'].tolist()
        unique_and_non_unique_obs_value_list.extend(averaged_obs_value_list)
        unique_and_non_unique_obs_proportion_list=df_unique_obs_subset['proportion_of_years'].tolist()
        unique_and_non_unique_obs_proportion_list.extend(averaged_obs_proportion_list)
        ## remake pandas dataframe
        unique_and_averaged_observations_all_years = {'year': unique_and_non_unique_obs_year_list, 'month_season': unique_and_non_unique_obs_month_season_list, 'ilat': unique_and_non_unique_obs_ilat_list, 'ilon': unique_and_non_unique_obs_ilon_list, 'ilev': unique_and_non_unique_obs_ilev_list, 'value': unique_and_non_unique_obs_value_list, 'proportion_of_years': unique_and_non_unique_obs_proportion_list}
        df_unique_and_averaged_observations_all_years= pd.DataFrame(unique_and_averaged_observations_all_years)
        ## end else where averaging needed
    return(df_unique_and_averaged_observations_all_years)





def calculate_model_multiyear_mean(single_model_dictionary,cube_name):
    '''
    Calculate multi-year model mean values (where l_average_model_years==True in aerosol evaluation toolkit plot functions)
    multi-model data stored in nested dictionaries in evaluation toolikt code, but here only single suite_id dictionary subsets are used
    '''
    mean_dictionary = {}
    all_years_data = {}
    # Initialize lists to accumulate data for each observation
    for year, month_season in single_model_dictionary.items(): ## for loops used to access nested dictionary elements
        for imonth_season, cube in month_season.items():
            if imonth_season not in all_years_data:
                all_years_data[imonth_season] = [] 
            # Extract data from cube and accumulate
            all_years_data[imonth_season].append(cube.data)
    # Compute mean for each month_season across years
    for imonth_season, data_list in all_years_data.items():
        mean_data = np.mean(data_list, axis=0) ## averages across cubes
        mean_cube = iris.cube.Cube(mean_data)
        # Rename the cube
        mean_cube.long_name = 'mean_'+cube_name
        mean_cube.units = cube.units  # Assuming all cubes have the same units
        mean_dictionary[imonth_season]= mean_cube
    return(mean_dictionary)






def average_model_years(suite_ids,l_average_model_years,model_years,season_list,dictionary_all_models_seasons,cube_name):
    '''
    Average across model years within nested disctionary, if l_average_model_years==True for that model
    else return copy of associated dictionaries unchanged
    '''
    model_years_w_averaging=[]
    for imodel in np.arange(len(suite_ids)):
        if l_average_model_years[imodel]==False or len(model_years[imodel])==1:
            model_years_w_averaging.append(model_years[imodel])
        else:
            model_years_local=model_years[imodel]
            model_years_w_averaging.append([str(model_years_local[0])+'_'+str(model_years_local[-1])])
    # Re-initialize base dictionary to store model data across all years at months where observational data is non-zero
    dictionary_all_models_seasons_w_averaging=dictionary_initialization(suite_ids,model_years_w_averaging,season_list)
    ##########################################################################################
    ## Calculate model multi-year averages if needed - otherwise use existing dictionary
    ##########################################################################################
    for imodel, (model,year) in enumerate(zip(suite_ids,model_years_w_averaging)):
        if l_average_model_years[imodel]==True and len(model_years[imodel])>1: ## calculate averages
            print('Calculating multiyear average for '+model+' '+year[0])
            dictionary_all_models_seasons_w_averaging[model][year[0]]=calculate_model_multiyear_mean(dictionary_all_models_seasons[model],cube_name)
        else:
            print('using single year data for '+model+' '+year[0])
            dictionary_all_models_seasons_w_averaging[model]= dictionary_all_models_seasons[model]
    return(dictionary_all_models_seasons_w_averaging)




def append_seasonal_EMEP_CASTNET_obs_if_missing(obs_month_season_list, obs_value_list, obs_year_list, obs_ilat_list, obs_ilon_list, obs_ilev_list, observation_years, seasonal_data_directory, var_short_name, target_cube, month_season_mapping, seasonal_file_template="{var}_seasonal_mean_GASSP_EMEP_CASTNET_{year}.nc", seasonal_var_name="mass_concentration_of_{var}_seasonal_mean"):
    ##obs_month_season_list - existing list from base dataset (e.g., 'Mar-May', 'DJF', etc.)
    ##obs_value_list - existing values list
    ##obs_year_list - existing years list (ints)
    ##obs_ilat_list - existing ilat list (ints)
    ##obs_ilon_list - existing ilon list (ints)
    ##obs_ilev_list - existing ilev list (ints; 0 for station data)
    ##observation_years - list[int] (or str convertible)
    ##seasonal_data_directory - directory with seasonal files
    ##var_short_name - e.g. 'so4_mass' (matches your short_name/title expectation)
    ##target_cube - for grid-index lookup
    ##month_season_mapping - dictionary mapping e.g. {'DJF':'Dec-Feb', 'MAM':'Mar-May', ...}
    ##seasonal_file_template="{var}_seasonal_mean_GASSP_EMEP_CASTNET_{year}.nc", ## a template for files, where var and year set later. e.g. seasonal_file_template.format(var="so4_mass",year="2007")
    ##seasonal_var_name="mass_concentration_of_{var}_seasonal_mean" - template where var can be prescribed. e.g. seasonal_var_name.format(var="so4")
    """
    Appends seasonal-mean observations from a gridded seasonal dataset averaged over GASSP, EMEP, and CASTNET (where any available)
    but ONLY for (ilat, ilon, ilev, year, season) combinations that do not already exist.
    Returns the same lists (mutated in place) for compatibility.
    """
    # 1) Build an anti-join index of what's already present
    #    Use normalized season labels so keys align with how we'll label the seasonal files.
    existing_keys = set(zip(obs_ilat_list, obs_ilon_list, obs_ilev_list, map(int, obs_year_list), obs_month_season_list))
    # 2) Iterate seasonal files for the requested years
    for year in observation_years:
        year = int(year)
        seasonal_filename = os.path.join(seasonal_data_directory, seasonal_file_template.format(var=var_short_name, year=year))
        if not os.path.exists(seasonal_filename):
            print(f"[appending seasonal data] No seasonal file for year={year}: {seasonal_filename}")
            continue
        with nd(seasonal_filename) as dataset:
            varname = seasonal_var_name.format(var=var_short_name)
            if varname not in dataset.variables:
                # Fallback: try to find a variable whose short_name/title matches var_short_name
                candidates = [
                    v for v in dataset.variables
                    if getattr(dataset.variables[v], "short_name", None) == var_short_name
                    or getattr(dataset.variables[v], "title", None) == var_short_name
                ]
                if not candidates:
                    raise KeyError(f"Could not find seasonal variable for short_name/title='{var_short_name}' in {seasonal_filename}")
                varname = candidates[0]
            data = dataset.variables[varname][:]   # pre-defined shape: (time, lat, lon)
            lat = dataset.variables["lat"][:]
            lon = dataset.variables["lon"][:]
            seasons = ["DJF", "MAM", "JJA", "SON"]
            # 3) time × lat × lon
            ntime = data.shape[0]
            for t in range(ntime):
                season_norm = month_season_mapping[seasons[t].strip().upper()] ## harmless confirmation in correct format
                # Loop over grid and append where not present and value is finite (non-NaN)
                slice_2d = data[t, :, :]
                valid_mask = np.isfinite(slice_2d)
                # Iterate only valid points
                valid_ij = np.argwhere(valid_mask)
                for (j, i) in valid_ij:
                    # Note: convention is lat[j], lon[i] if data[t, lat, lon]
                    t1, t2, ilat_idx, ilon_idx = get_lat_lon_and_indices(target_cube, float(lat[j]), float(lon[i])) ## sourced from utilities get_lat_lon file within utilities processing file
                    ilev_idx = 0  # as per station-level convention
                    key = (ilat_idx, ilon_idx, ilev_idx, year, season_norm)
                    if key in existing_keys:
                        continue  # already present from monthly aggregation or previous seasonal appends
                    # Append to your working lists
                    obs_ilat_list.append(ilat_idx)
                    obs_ilon_list.append(ilon_idx)
                    obs_ilev_list.append(ilev_idx)
                    obs_year_list.append(year)
                    obs_month_season_list.append(season_norm)
                    obs_value_list.append(float(slice_2d[j, i]))
                    existing_keys.add(key)  # keep set in sync
    return (obs_month_season_list, obs_value_list, obs_year_list, obs_ilat_list, obs_ilon_list, obs_ilev_list)






def calculate_station_error_metrics_all_models(obs_dataframe,model_dictionary): ## all model dictionaries, nested 
    '''
    Calculate model - observation SNMB (and other metrics - RMSE and coefficient of determination, Pearson) and returns nested dictionaries with identical naming convention
    to nested dictionary containing model data for potentially multuiple models (each treated distinctly here)

    Nested dictionary model layers may have as their year layer, individual years, or averaged years, 
    with appropriate string identifiers (see average_model_years and calculate_model_multiyear_mean functions)
    
    Observations are passed in as a pandas dataframe,  where obs ilat and ilon values (N96 grid) are used to identify appropriate model values for error calculations
    '''
    # extract dataframe columns needed for co-loactions with obs
    obs_data_local= obs_dataframe['value']
    obs_ilat_local= obs_dataframe['ilat']
    obs_ilon_local= obs_dataframe['ilon']
    l_ilev = 0 ## logical to determine nature of dataframe passed in and thus how to process observations and model data
    if 'ilev' in obs_dataframe:
        obs_ilev_local = obs_dataframe['ilev']
        l_ilev = 1
    obs_month_season_local = obs_dataframe['month_season']
    model_dict_local = model_dictionary
    snmb_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    rmse_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    pearson_results= {} 
    for model_name, model_specific_data in model_dictionary.items():  ## model_name is 1st level of dictionary
        snmb_results[model_name]= {} ## 2nd nested layer of dictionary
        rmse_results[model_name]= {} ## 2nd nested layer of dictionary
        pearson_results[model_name]= {} ## 2nd nested layer of dictionary
        for year in model_specific_data.keys():
            snmb_results[model_name][year]= {} ## 3rd and final layer of dictionary - snmb values here will be comparison of model data at same layer depth and position, to obs that match month_season
            rmse_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            pearson_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            model_year_data= model_specific_data[year] 
            for month_season in set(obs_month_season_local): ## set used to identify unique elements of obs month_seasons df column
                print(f'Processing model {model_name}, for year {year} and month_season {month_season}')
                ## initialize lists for appending values that need comparison for this model / year / month_season comparison
                model_values= []
                obs_values= []
                for iobs in np.arange(len(obs_data_local)):
                    ## Only process model values where the observation matches the current month_season value
                    if obs_month_season_local[iobs]!= month_season:
                        continue
                    ## Get observation value and ilat, ilon
                    ilat = int(obs_ilat_local[iobs])
                    ilon = int(obs_ilon_local[iobs])
                    if l_ilev==1:
                        ilev = int(obs_ilev_local[iobs])
                    obs_value = obs_data_local[iobs]
                    # Try to get the model value for this lat/lon and month/season
                    try:
                        # Access the model data for the given month_season in this year
                        model_month_season_data = model_year_data[month_season]
                        # Extract the model value for the current lat/lon and possibly ilev
                        if model_month_season_data.ndim==2:
                            model_value = model_month_season_data[ilat, ilon]
                        else: ## assume 3D model data and force to surface
                            if model_month_season_data.shape[0] == 144: ## latitude first
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilat, ilon, ilev]
                                else:
                                    model_value = model_month_season_data[ilat, ilon, 0]
                            else: ## vertical level at front
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilev, ilat, ilon]
                                else:
                                    model_value = model_month_season_data[0, ilat, ilon]
                        # Append values to the lists for error calculation
                        model_values.append(model_value.data)
                        obs_values.append(obs_value)
                    except (KeyError, IndexError) as e:
                        # Skip if there's an issue accessing model data
                        print(f"Skipping: Model data not found for model: {model_name}, year: {year}, month_season: {month_season}, ilat: {ilat}, ilon: {ilon}")
                        continue
                # Convert to numpy arrays for easy calculations
                model_values = np.array(model_values)
                obs_values = np.array(obs_values)
                # Calculate symmetric normalised mean bias (SNMB) for this year and month_season if there are valid data points
                if len(model_values) > 0 and len(obs_values) > 0:
                    # SNMB positive implies model overestimates - (normalization equalizes differences in low/high obs value comparisons)
                    snmb = np.sum(model_values - obs_values) / np.sum(model_values + obs_values) *100
                    snmb_results[model_name][year][month_season] = snmb
                    if len(model_values) > 6 and len(obs_values) > 6:
                        # RMSE - large error effects amplified by squaring
                        rmse = np.sqrt(mean_squared_error(model_values,obs_values))
                        rmse_results[model_name][year][month_season] = rmse
                        # Pearson correlation coefficient - strength of linear relationship b/w obs and model values -- expect positive correlation
                        pearson = np.corrcoef(obs_values,model_values)[0,1]
                        pearson_results[model_name][year][month_season] = pearson
                    else:
                        rmse_results[model_name][year][month_season] = None  # No data for this month_season
                        pearson_results[model_name][year][month_season] = None  # No data for this month_season
                        print(f"Insufficient data for error metrics in model: {model_name}, year: {year}, month_season: {month_season}")
                else:
                    snmb_results[model_name][year][month_season] = None  # No data for this month_season
                    rmse_results[model_name][year][month_season] = None  # No data for this month_season
                    pearson_results[model_name][year][month_season] = None  # No data for this month_season
    return(snmb_results,rmse_results,pearson_results)


def calculate_station_error_metrics_all_models_ignore_month_season(obs_dataframe,model_dictionary,obs_month_season_list): ## all model dictionaries, nested 
    '''
    Calculate model - observation SNMB (and other metrics - RMSE and coefficient of determination, Pearson) and returns 2-level dictionaries for model/suite-id and year (ignoring month/season)
    Only strings that match items in 'obs_month_season_list' will be processed - to avoid duplication using 1/2 years !! Must be unique

    Observations are passed in as a pandas dataframe,  where obs ilat and ilon values (N96 grid) are used to identify appropriate model values for error calculations
    '''
    # extract dataframe columns needed for co-loactions with obs
    obs_data_local= obs_dataframe['value']
    obs_ilat_local= obs_dataframe['ilat']
    obs_ilon_local= obs_dataframe['ilon']
    obs_month_season_local = obs_dataframe['month_season']
    l_ilev = 0 ## logical to determine nature of dataframe passed in and thus how to process observations and model data
    if 'ilev' in obs_dataframe:
        obs_ilev_local = obs_dataframe['ilev']
        l_ilev = 1
    model_dict_local = model_dictionary
    snmb_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    rmse_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    pearson_results= {} 
    for model_name, model_specific_data in model_dictionary.items():  ## model_name is 1st level of dictionary
        snmb_results[model_name]= {} ## 2nd nested layer of dictionary
        rmse_results[model_name]= {} ## 2nd nested layer of dictionary
        pearson_results[model_name]= {} ## 2nd nested layer of dictionary
        for year in model_specific_data.keys():
            #snmb_results[model_name][year]= {} ## 3rd and final layer of dictionary - snmb values here will be comparison of model data at same layer depth and position, to obs that match month_season
            #rmse_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            #pearson_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            model_year_data = model_specific_data[year] 
            model_values = []
            obs_values = []
            for month_season in obs_month_season_list: #set(obs_month_season_local): ## set used to identify unique elements of obs month_seasons df column
                print(f'Processing model {model_name}, for year {year} and month_season {month_season}')
                for iobs in np.arange(len(obs_data_local)):
                    ## Only process model values where the observation matches the current month_season value
                    if obs_month_season_local[iobs]!= month_season:
                        continue
                    ## Get observation value and ilat, ilon
                    ilat = int(obs_ilat_local[iobs])
                    ilon = int(obs_ilon_local[iobs])
                    if l_ilev==1:
                        ilev = int(obs_ilev_local[iobs])
                    obs_value = obs_data_local[iobs]
                    # Try to get the model value for this lat/lon and month/season
                    try:
                        # Access the model data for the given month_season in this year
                        model_month_season_data = model_year_data[month_season]
                        # Extract the model value for the current lat/lon and possibly ilev
                        if model_month_season_data.ndim==2:
                            model_value = model_month_season_data[ilat, ilon]
                        else: ## assume 3D model data
                            if model_month_season_data.shape[0] == 144: ## latitude first
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilat, ilon, ilev]
                                else:
                                    model_value = model_month_season_data[ilat, ilon, 0]
                            else: ## vertical level at front
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilev, ilat, ilon]
                                else:
                                    model_value = model_month_season_data[0, ilat, ilon]
                        # Append values to the lists for error calculation
                        model_values.append(model_value.data)
                        obs_values.append(obs_value)
                    except (KeyError, IndexError) as e:
                        # Skip if there's an issue accessing model data
                        print(f"Skipping: Model data not found for model: {model_name}, year: {year}, month_season: {month_season}, ilat: {ilat}, ilon: {ilon}")
                        continue
            # Convert to numpy arrays for easy calculations
            model_values = np.array(model_values)
            obs_values = np.array(obs_values)
            # Calculate SNMB for this year if there are valid data points
            if len(model_values) > 0 and len(obs_values) > 0:
                # SNMB positive implies model overestimates - (normalization equalizes differences in low/high obs value comparisons)
                snmb = np.sum(model_values - obs_values) / np.sum(model_values + obs_values) *100
                snmb_results[model_name][year] = snmb
                if len(model_values) > 6 and len(obs_values) > 6:
                    # RMSE - large error effects amplified by squaring
                    rmse = np.sqrt(mean_squared_error(model_values,obs_values))
                    rmse_results[model_name][year] = rmse
                    # Pearson correlation coefficient - strength of linear relationship b/w obs and model values -- expect positive correlation
                    pearson = np.corrcoef(obs_values,model_values)[0,1]
                    pearson_results[model_name][year] = pearson
                else:
                    print(f"Insufficient data for error metrics in model: {model_name}, year: {year}, month_season: {month_season}")
                    rmse_results[model_name][year] = None  # No data
                    pearson_results[model_name][year] = None  # No data
            else:
                snmb_results[model_name][year] = None  # No data
                rmse_results[model_name][year] = None  # No data
                pearson_results[model_name][year] = None  # No data
    return(snmb_results,rmse_results,pearson_results)



def calculate_station_error_metrics_all_models_with_log10(obs_dataframe,model_dictionary): ## all model dictionaries, nested 
    '''
    Calculate model - observation errors suitable for log10 space
    1/ log_SNMB - similar to SNMB but in log10 space
    2/ log_RMSE - just log10 before RMSE
    3/ log_Pearson - just log10 prior to pearson correlation coefficient calculation. Suitable for verifying proportional relationships (across scales)

    returns nested dictionaries with identical naming convention
    to nested dictionary containing model data for potentially multuiple models (each treated distinctly here)

    Nested dictionary model layers may have as their year layer, individual years, or averaged years, 
    with appropriate string identifiers (see average_model_years and calculate_model_multiyear_mean functions)
    
    Observations are passed in as a pandas dataframe,  where obs ilat and ilon values (N96 grid) are used to identify appropriate model values for error calculations
    '''
    # extract dataframe columns needed for co-loactions with obs
    obs_data_local= obs_dataframe['value']
    obs_ilat_local= obs_dataframe['ilat']
    obs_ilon_local= obs_dataframe['ilon']
    l_ilev = 0 ## logical to determine nature of dataframe passed in and thus how to process observations and model data
    if 'ilev' in obs_dataframe:
        obs_ilev_local = obs_dataframe['ilev']
        l_ilev = 1
    obs_month_season_local = obs_dataframe['month_season']
    model_dict_local = model_dictionary
    log_snmb_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    log_rmse_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    log_pearson_results= {} 
    for model_name, model_specific_data in model_dictionary.items():  ## model_name is 1st level of dictionary
        log_snmb_results[model_name]= {} ## 2nd nested layer of dictionary
        log_rmse_results[model_name]= {} ## 2nd nested layer of dictionary
        log_pearson_results[model_name]= {} ## 2nd nested layer of dictionary
        for year in model_specific_data.keys():
            log_snmb_results[model_name][year]= {} ## 3rd and final layer of dictionary - snmb values here will be comparison of model data at same layer depth and position, to obs that match month_season, both on log10 scale
            log_rmse_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            log_pearson_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            model_year_data= model_specific_data[year] 
            for month_season in set(obs_month_season_local): ## set used to identify unique elements of obs month_seasons df column
                print(f'Processing log10 values from model {model_name}, for year {year} and month_season {month_season}')
                ## initialize lists for appending values that need comparison for this model / year / month_season comparison
                log_model_values= []
                log_obs_values= []
                for iobs in np.arange(len(obs_data_local)):
                    ## Only process model values where the observation matches the current month_season value
                    if obs_month_season_local[iobs]!= month_season:
                        continue
                    ## Get observation value and ilat, ilon
                    ilat = int(obs_ilat_local[iobs])
                    ilon = int(obs_ilon_local[iobs])
                    if l_ilev==1:
                        ilev = int(obs_ilev_local[iobs])
                    obs_value = obs_data_local[iobs]
                    # Try to get the model value for this lat/lon and month/season
                    try:
                        # Access the model data for the given month_season in this year
                        model_month_season_data = model_year_data[month_season]
                        # Extract the model value for the current lat/lon and possibly ilev
                        if model_month_season_data.ndim==2:
                            model_value = model_month_season_data[ilat, ilon]
                        else: ## assume 3D model data
                            if model_month_season_data.shape[0] == 144: ## latitude first
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilat, ilon, ilev]
                                else:
                                    model_value = model_month_season_data[ilat, ilon, 0]
                            else: ## vertical level at front
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilev, ilat, ilon]
                                else:
                                    model_value = model_month_season_data[0, ilat, ilon]
                        # Append values to the lists for error calculation
                        log_model_values.append(math.log10(model_value.data))
                        log_obs_values.append(math.log10(obs_value))
                    except (KeyError, IndexError) as e:
                        # Skip if there's an issue accessing model data
                        print(f"Skipping: Model data not found for model: {model_name}, year: {year}, month_season: {month_season}, ilat: {ilat}, ilon: {ilon}")
                        continue
                # Convert to numpy arrays for easy calculations
                model_values = np.array(log_model_values)
                obs_values = np.array(log_obs_values)
                # Calculate SNMB for this year and month_season if there are valid data points
                if len(model_values) > 0 and len(obs_values) > 0:
                    # SNMB positive implies model overestimates - (normalization equalizes differences in low/high obs value comparisons)
                    log_snmb = np.sum(model_values - obs_values) / np.sum(model_values + obs_values) *100
                    log_snmb_results[model_name][year][month_season] = log_snmb
                    if len(model_values) > 6 and len(obs_values) > 6:
                        # RMSE - large error effects amplified by squaring
                        log_rmse = np.sqrt(mean_squared_error(model_values,obs_values))
                        log_rmse_results[model_name][year][month_season] = log_rmse
                        # Pearson correlation coefficient - strength of linear relationship b/w obs and model values -- expect positive correlation
                        log_pearson = np.corrcoef(obs_values,model_values)[0,1]
                        log_pearson_results[model_name][year][month_season] = log_pearson
                    else:
                        print(f"Insufficient data for error metrics in model: {model_name}, year: {year}, month_season: {month_season}")
                        log_rmse_results[model_name][year][month_season] = None  # No data for this month_season
                        log_pearson_results[model_name][year][month_season] = None  # No data for this month_season
                else:
                    log_snmb_results[model_name][year][month_season] = None  # No data for this month_season
                    log_rmse_results[model_name][year][month_season] = None  # No data for this month_season
                    log_pearson_results[model_name][year][month_season] = None  # No data for this month_season
    return(log_snmb_results,log_rmse_results,log_pearson_results)


def calculate_station_error_metrics_all_models_ignore_month_season_with_log10(obs_dataframe,model_dictionary,obs_month_season_list): ## all model dictionaries, nested 
    '''
    Calculate model - observation error metrics suitable for log10 space
    1/ log_SNMB - similar to SNMB but in log10 space
    2/ log_RMSE - just log10 before RMSE
    3/ log_Pearson - just log10 prior to pearson correlation coefficient calculation. Suitable for verifying proportional relationships (across scales)

    returns 2-level dictionaries for model/suite-id and year (ignoring month/season)
    Only strings that match items in 'obs_month_season_list' will be processed - to avoid duplication using 1/2 years !! Must be unique

    Observations are passed in as a pandas dataframe,  where obs ilat and ilon values (N96 grid) are used to identify appropriate model values for error calculations
    '''
    # extract dataframe columns needed for co-loactions with obs
    obs_data_local= obs_dataframe['value']
    obs_ilat_local= obs_dataframe['ilat']
    obs_ilon_local= obs_dataframe['ilon']
    obs_month_season_local = obs_dataframe['month_season']
    l_ilev = 0 ## logical to determine nature of dataframe passed in and thus how to process observations and model data
    if 'ilev' in obs_dataframe:
        obs_ilev_local = obs_dataframe['ilev']
        l_ilev = 1
    model_dict_local = model_dictionary
    log_snmb_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    log_rmse_results= {} ## empty dictionary, which will be filled with keys matching the original nested dictionary
    log_pearson_results= {} 
    for model_name, model_specific_data in model_dictionary.items():  ## model_name is 1st level of dictionary
        log_snmb_results[model_name]= {} ## 2nd nested layer of dictionary
        log_rmse_results[model_name]= {} ## 2nd nested layer of dictionary
        log_pearson_results[model_name]= {} ## 2nd nested layer of dictionary
        for year in model_specific_data.keys():
            #log_snmb_results[model_name][year]= {} ## 3rd and final layer of dictionary - snmb values here will be comparison of model data at same layer depth and position, to obs that match month_season
            #log_rmse_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            #log_pearson_results[model_name][year]= {} ## 3rd and final layer of dictionary 
            model_year_data = model_specific_data[year] 
            log_model_values = []
            log_obs_values = []
            for month_season in obs_month_season_list: #set(obs_month_season_local): ## set used to identify unique elements of obs month_seasons df column
                print(f'Processing model {model_name}, for year {year} and month_season {month_season}')
                for iobs in np.arange(len(obs_data_local)):
                    ## Only process model values where the observation matches the current month_season value
                    if obs_month_season_local[iobs]!= month_season:
                        continue
                    ## Get observation value and ilat, ilon
                    ilat = int(obs_ilat_local[iobs])
                    ilon = int(obs_ilon_local[iobs])
                    if l_ilev==1:
                        ilev = int(obs_ilev_local[iobs])
                    obs_value = obs_data_local[iobs]
                    # Try to get the model value for this lat/lon and month/season
                    try:
                        # Access the model data for the given month_season in this year
                        model_month_season_data = model_year_data[month_season]
                        # Extract the model value for the current lat/lon and possibly ilev
                        if model_month_season_data.ndim==2:
                            model_value = model_month_season_data[ilat, ilon]
                        else: ## assume 3D model data - but cubes come in multiple forms
                            if model_month_season_data.shape[0] == 144: ## latitude first
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilat, ilon, ilev]
                                else:
                                    model_value = model_month_season_data[ilat, ilon, 0]
                            else: ## vertical level at front
                                if l_ilev==1:
                                    model_value = model_month_season_data[ilev, ilat, ilon]
                                else:
                                    model_value = model_month_season_data[0, ilat, ilon]
                        # Append values to the lists for error calculation
                        log_model_values.append(math.log10(model_value.data))
                        log_obs_values.append(math.log10(obs_value))
                    except (KeyError, IndexError) as e:
                        # Skip if there's an issue accessing model data
                        print(f"Skipping: Model data not found for model: {model_name}, year: {year}, month_season: {month_season}, ilat: {ilat}, ilon: {ilon}")
                        continue
            # Convert to numpy arrays for easy calculations
            model_values = np.array(log_model_values)
            obs_values = np.array(log_obs_values)
            # Calculate SNMB for this year if there are valid data points
            if len(model_values) > 0 and len(obs_values) > 0:
                # SNMB positive implies model overestimates - (normalization equalizes differences in low/high obs value comparisons)
                log_snmb = np.sum(model_values - obs_values) / np.sum(model_values + obs_values) *100
                log_snmb_results[model_name][year] = log_snmb
                if len(model_values) > 6 and len(obs_values) > 6:
                    # RMSE - large error effects amplified by squaring
                    log_rmse = np.sqrt(mean_squared_error(model_values,obs_values))
                    log_rmse_results[model_name][year] = log_rmse
                    # Pearson correlation coefficient - strength of linear relationship b/w obs and model values -- expect positive correlation
                    log_pearson = np.corrcoef(obs_values,model_values)[0,1]
                    log_pearson_results[model_name][year] = log_pearson
                else:
                    print(f"Insufficient data for error metrics in model: {model_name}, year: {year}, month_season: {month_season}")
                    log_rmse_results[model_name][year] = None  # No data
                    log_pearson_results[model_name][year] = None  # No data
            else:
                log_snmb_results[model_name][year] = None  # No data
                log_rmse_results[model_name][year] = None  # No data
                log_pearson_results[model_name][year] = None  # No data
    return(log_snmb_results,log_rmse_results,log_pearson_results)




def obs_has_model_year(obs_df, model_year):
    obs_years_str = obs_df['year'].astype(str)
    return obs_years_str.str.contains(str(model_year)).any()






def match_lon_conventions(source_vals, target_points):
    """Normalize longitude points or bounds to target convention."""
    # source_vals can be 1D points or 2D bounds; operations are elementwise
    source_vals = np.asarray(source_vals, dtype=float)
    if np.min(target_points) < 0:
        # target is [-180, 180)
        out = ((source_vals + 180.0) % 360.0) - 180.0
        # Make sure +180 doesn't linger; use -180 instead to avoid a seam
        out = np.where(np.isclose(out, 180.0), -180.0, out)
        return out
    else:
        # target is [0, 360)
        out = np.mod(source_vals, 360.0)
        # Replace 360 with 0 to avoid duplicate bin
        out = np.where(np.isclose(out, 360.0), 0.0, out)
        return out


def ensure_lon_circular(cube, lon_name='longitude'):
    """Mark longitude coordinate as circular and clean any duplicate edge column."""
    lon = cube.coord(lon_name)
    lon.circular = True
    return cube


## VERSION - avoids white space at 360 degrees longitude after cube time collapse
def regrid_cube(cube, target_cube):
    """
    Regrid a cube onto target_cube dimensions using area-weighted regridding.
    Align longitude conventions for both points and bounds BEFORE guessing bounds.
    Set longitude as circular to avoid seams at 0/360.
    """
    src_lon = cube.coord('longitude')
    tgt_lon = target_cube.coord('longitude')
    # Normalize points
    src_lon.points = match_lon_conventions(src_lon.points, tgt_lon.points)
    # Normalize bounds if present; otherwise guess bounds after normalization
    if src_lon.bounds is not None:
        src_lon.bounds = match_lon_conventions(src_lon.bounds, tgt_lon.points)
    # Ensure target bounds exist (required by AreaWeighted)
    if target_cube.coord('latitude').bounds is None:
        target_cube.coord('latitude').guess_bounds()
    if target_cube.coord('longitude').bounds is None:
        target_cube.coord('longitude').guess_bounds()
    # Ensure source bounds exist (after normalization)
    if cube.coord('latitude').bounds is None:
        cube.coord('latitude').guess_bounds()
    if cube.coord('longitude').bounds is None:
        cube.coord('longitude').guess_bounds()
    # **Mark both as circular**, which tells Iris how to treat the wrap
    cube = ensure_lon_circular(cube)
    target_cube = ensure_lon_circular(target_cube)
    # Regrid
    cube = cube.regrid(target_cube, iris.analysis.AreaWeighted())
    return cube






































