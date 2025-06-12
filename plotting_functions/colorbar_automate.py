## Multiple functions to automate colorbar definitions


import numpy as np
from netCDF4 import Dataset as nd
import pandas as pd
import iris
from iris.cube import CubeList
import matplotlib.pyplot as plt



def round_to_2_sig_figs(arr):
    '''
    Round value list based on magnitude, to avoid multiple significant digits in automated colorbar xticks where values range from deciamls to 100k's
    '''
    rounded = []
    for v in arr:
        l_negative=0
        if v<0:
            l_negative=1
        v_abs=np.abs(v)
        if v_abs == 0:
            rounded_val=0
            scale = 1
            decimals = 0
        elif v_abs<=0.001:
            rounded_val=np.round(v_abs,4) ## should probaly use scientific notation for such small values
            scale = 0.0001
            decimals = 4
        elif v_abs<=0.01:
            rounded_val=np.round(v_abs,3)
            scale = 0.001
            decimals = 3
        elif v_abs<=1:
            rounded_val=np.round(v_abs,2)
            scale = 0.01
            decimals = 2
        elif v_abs<=10:
            rounded_val=np.round(v_abs,1)
            scale = 0.1
            decimals = 1
        elif v_abs<=100:
            rounded_val= np.round(v_abs/10)*10
            scale = 10
            decimals = 0
        else:
            # Compute the order of magnitude (10^x)
            order = np.floor(np.log10(v_abs))
            scale = 10 ** (order - 1)  # Scale for two significant figures
            # Compute first two digits and round to nearest multiple
            rounded_val = np.round(v_abs / scale) * scale
            decimals = 10
        if l_negative:
            rounded_val = -rounded_val
        while rounded_val in rounded:
            rounded_val += scale / 10
            if decimals > 0:
                rounded_val = np.round(rounded_val, decimals)
            elif scale > 10:
                rounded_val = np.round(rounded_val / scale) * scale
        #if rounded_val>=10:
        #    if l_negative:
        #        rounded.append(int(-rounded_val))
        #    else:
        #        rounded.append(int(rounded_val))
        #else:
        #    if l_negative:
        #        rounded.append(-rounded_val)
        #    else:
        #        rounded.append(rounded_val)
        rounded.append(rounded_val)
    return(rounded)


def round_to_2_sig_figs_or_2_non_zero(arr):
    '''
    Round value list based on magnitude, to avoid multiple significant digits in automated colorbar xticks where values range from deciamls to 100k's
    '''
    rounded = []
    for v in arr:
        l_negative=0
        if v<0:
            l_negative=1
        v_abs=np.abs(v)
        if v_abs == 0:
            rounded_val=0
        elif v_abs<=0.001:
            rounded_val=np.round(v_abs,4) ## should probaly use scientific notation for such small values
        elif v_abs<=0.01:
            rounded_val=np.round(v_abs,3)
        elif v_abs<=1:
            rounded_val=np.round(v_abs,2)
        elif v_abs<=10:
            rounded_val=np.round(v_abs,1)
        elif v_abs<=100:
            rounded_val= np.round(v_abs,0)
        else:
            # Compute the order of magnitude (10^x)
            order = np.floor(np.log10(v_abs))
            scale = 10 ** (order - 1)  # Scale for two significant figures
            # Compute first two digits and round to nearest multiple
            rounded_val = np.round(v_abs / scale) * scale
        if rounded_val>=10:
            if l_negative:
                rounded.append(int(-rounded_val))
            else:
                rounded.append(int(rounded_val))
        else:
            if l_negative:
                rounded.append(-rounded_val)
            else:
                rounded.append(rounded_val)
    return(rounded)





def assign_power_unidirectional(ratio): 
    '''
    Define power values for degree of logarithmic scaling on unidirectional colorbars
    based on ratio (as percentage) of median of absolute cube values to the range (or 98% CI, if e.g. extreme_variable_values_expected) of values
    If median value much less than range, need higher power for compression near zero

    'power' indicates the degree of compression near zero - power increases if absolute median of data is low compared to range of values
    or (for divergent colorbars) where min or max values are imbalanced
    '''
    if ratio<0.5:
        power=3.
    elif ratio<1:
        power=2.5
    elif ratio<2:
        power=2.25
    elif ratio<5:
        power=2
    elif ratio<10:
        power=1.5
    elif ratio<20:
        power=1.25
    else:
        power=1
    return(power)


def assign_power_divergent(ratio,abs_min_val,abs_max_val): 
    '''
    Define power values for degree of logarithmic scaling on 2D (divergent) colorbars
    based on ratio (as percentage) of median of absolute cube values to the range (or 98% CI, if e.g. extreme_variable_values_expected) of values
    If median value much less than range, need higher power for compression near zero
    Additionally, if the difference between negative and positive values varies, need compression near zero

    'power' indicates the degree of compression near zero - power increases if absolute median of data is low compared to range of values
    or (for divergent colorbars) where min or max values are imbalanced
    '''
    if abs_min_val > abs_max_val:
        divergent_ratio= abs_min_val / abs_max_val
    else:
        divergent_ratio = abs_max_val / abs_min_val
    print(f"divergent ratio: {divergent_ratio}")
    if ratio<0.5 or divergent_ratio<250:
        power=2.5
    elif ratio<1 or divergent_ratio<180:
        power=2.25
    elif ratio<2 or divergent_ratio<150:
        power=2
    elif ratio<5 or divergent_ratio<120:
        power=1.75
    elif ratio<10 or divergent_ratio<70:
        power=1.5
    elif ratio<20 or divergent_ratio<40:
        power=1.25
    else:
        power=1
    print(f"power: {power}")
    return(power)




def round_for_colorbar_limits(value):
    '''Round value based on custom rules to find appropriate automated colorbar limits
    used in function 'get_cbar_limits' below
    where 'value' is the maximum of the min/max  values from divergent colorbar
    '''
    if value<0.12:   
        return np.ceil(value*10)/10 # return next decimal place
    elif value < 0.15:
        return 0.15  # Round to 0.15
    elif value < 0.2:
        return 0.2  # Round to 0.2
    if value<1.2:   
        return np.ceil(value*10)/10 # return next decimal place
    elif value < 1.5:
        return 1.5  # Round to 1.5
    elif value < 2.0:
        return 2.0  # Round to 2.0
    elif value < 12:
        return np.ceil(value)  # Round to next integer
    elif value < 15:
        return 15  # Round to 15
    elif value < 20:
        return 20  # Round to 20
    elif value < 250:
        return 10 * np.ceil(value / 10)  # Round to the next 10
    elif value < 500:
        return 50 * np.ceil(value / 50)  # Round to the next 50
    elif value < 750:
        return 100 * np.ceil(value / 100)  # Round to the next 50
    else:
        # For values >= 120, round to the next power of 10
        return 10 ** np.ceil(np.log10(value))



def power_space(vmin, vmax, power, num_points):
    '''
    Rescale vmin to vmax linear scale according to 'power' to make non-linear by compressing values near zero for colorbars
    '''
    x = np.linspace(0, 1, num_points) ** power  # Adjust density with 'power' exponent
    return vmin + (vmax - vmin) * x



def get_cbar_limits(min_val,max_val, power, alternative_cmap,nticks,l_reduce_extremes):
    '''
    Function to automatically calculate divergent colourbar limits and cmap 
    calls power_space to convert linear spacing into non-linear with compression near zero, according to 'power' exponent
    'l_reduce_extremes' logical used where very few values on range ends, so remove the final colorbar limit
    Different colormaps depending on if unidirectional/divergent and if alternative_colormap
    '''
    upper_lim=round_for_colorbar_limits(np.max(np.abs((min_val,max_val))))
    if min_val>=0:
        if alternative_cmap==0:
            cmap_diff= plt.get_cmap('inferno_r') # A colorblind friendly, unidirectional colormap
        else:
            cmap_diff=plt.get_cmap("viridis_r")
        colorbar_limits= (0,upper_lim)
        if l_reduce_extremes==1:
            colorbar_ticks= power_space(colorbar_limits[0],colorbar_limits[1],power,nticks)
            colorbar_ticks=colorbar_ticks[0:-2]
        elif l_reduce_extremes==2:
            colorbar_ticks= power_space(colorbar_limits[0],colorbar_limits[1]/2,power,nticks)
            colorbar_ticks=colorbar_ticks[0:-3]
        elif l_reduce_extremes==3:
            colorbar_ticks= power_space(colorbar_limits[0],colorbar_limits[1]/3,power,nticks)
            colorbar_ticks=colorbar_ticks[0:-3]
        else:
            colorbar_ticks= power_space(colorbar_limits[0],colorbar_limits[1],power,nticks)
    else:
        if alternative_cmap==0:
            cmap_diff= plt.get_cmap('PRGn_r')
        else:
            cmap_diff= plt.get_cmap("PiYG_r")
        if l_reduce_extremes==1:
            colorbar_limits= (0,upper_lim)
            colorbar_ticks_one_sided= power_space(colorbar_limits[0],colorbar_limits[1],power,nticks)
            colorbar_ticks_one_sided=colorbar_ticks_one_sided[0:-1]
            colorbar_ticks= np.concatenate((-colorbar_ticks_one_sided[::-1][0:-1],colorbar_ticks_one_sided))
        elif l_reduce_extremes==2:
            colorbar_limits= (0,upper_lim)
            colorbar_ticks_one_sided= power_space(colorbar_limits[0],colorbar_limits[1]/2,power,nticks)
            colorbar_ticks_one_sided=colorbar_ticks_one_sided[0:-3]
            colorbar_ticks= np.concatenate((-colorbar_ticks_one_sided[::-1][0:-1],colorbar_ticks_one_sided))
        elif l_reduce_extremes==3:
            colorbar_limits= (0,upper_lim)
            colorbar_ticks_one_sided= power_space(colorbar_limits[0],colorbar_limits[1]/3,power,nticks)
            colorbar_ticks_one_sided=colorbar_ticks_one_sided[0:-3]
            colorbar_ticks= np.concatenate((-colorbar_ticks_one_sided[::-1][0:-1],colorbar_ticks_one_sided))
        else:
            colorbar_limits= (0,upper_lim)
            colorbar_ticks_one_sided= power_space(colorbar_limits[0],colorbar_limits[1],power,nticks)
            colorbar_ticks= np.concatenate((-colorbar_ticks_one_sided[::-1][0:-1],colorbar_ticks_one_sided))
    return(colorbar_ticks,cmap_diff)



def automate_rounding(list_of_values_list,initial_decimals):
    '''
    Round a list of lists of values to sufficient decimal places (93 max) to avoid duplicates in automation of colorbar limits
    returns 'final_accuracy', a list of number of decimal points needed to ensure no duplicates (for colorbar xtick labels)
    '''
    final_accuracy=[]
    for sublist in list_of_values_list:
        decimals = initial_decimals
        while True:
            # Round the current sublist to the current number of decimal places
            rounded = [round(v, decimals) for v in sublist]
            # Check for duplicates within the sublist
            if len(rounded) == len(set(rounded)):
                # No duplicates; store the required decimals for this sublist
                final_accuracy.append(decimals)
                break
            if decimals >= 3:
                final_accuracy.append(decimals)
                break
            # Duplicates found; increase precision
            decimals += 1
    return final_accuracy




def get_min_max_from_nested_dictionary(nested_dictionary,l_extreme):
    '''
    Return the minimum and maximum values of cubes within nested dictionary - for automation of colorbar limit definition
    Nested dictionary must have 3 levels of keys to access cubes at deepest level
    l_extreme logical indicates need to return 98% Credible Interval limits to avoid extreme value influence
    '''
    min_value=1e9
    max_value= -1e9
    for model_pair,year_dictionaries in nested_dictionary.items():
        for year, month_season_dictionaries in year_dictionaries.items():
            for month_season,value_cube in month_season_dictionaries.items():
                if l_extreme:
                    max_cube_value= np.percentile(value_cube.data,99)
                    min_cube_value= np.percentile(value_cube.data,1)
                else:
                    max_cube_value= np.max(value_cube.data)
                    min_cube_value= np.min(value_cube.data)
                if max_cube_value>max_value:
                    max_value=max_cube_value
                if min_cube_value<min_value:
                    min_value=min_cube_value
    return(min_value,max_value)



def get_two_sets_min_max_from_nested_dictionary(nested_dictionary,third_level_split_index,l_extreme):
    '''
    Returns the minimum and maximum values of cubes within nested dictionary - automation of colorbar limit definition
    where 2 sets of colorbar limits are needed for season/month subsets
    Nested dictionary has 3 levels of keys to access cubes at deepest level
    'third_level_split_index' - where to switch from using min/max_a to min/max_b, according to keys on 3rd level of nested dictionary
    'l_extreme' logical indicates need to return 98% Credible Interval limits to avoid extreme value influence on colorbar limits
    '''
    min_value_a=1e9
    max_value_a= -1e9
    min_value_b=1e9
    max_value_b= -1e9
    for model_pair,year_dictionaries in nested_dictionary.items():
        for year, month_season_dictionaries in year_dictionaries.items():
            for icube, (month_season, value_cube) in enumerate(month_season_dictionaries.items()):
                if l_extreme:
                    max_cube_value= np.percentile(value_cube.data,99)  ## not actually maximum -- 99th percentile
                    min_cube_value= np.percentile(value_cube.data,1) ## not actually min -- 1st percentile
                else:
                    max_cube_value= np.max(value_cube.data)
                    min_cube_value= np.min(value_cube.data)
                if icube<third_level_split_index:
                    if max_cube_value>max_value_a:
                        max_value_a=max_cube_value
                    if min_cube_value<min_value_a:
                        min_value_a=min_cube_value
                else:
                    if max_cube_value>max_value_b:
                        max_value_b=max_cube_value
                    if min_cube_value<min_value_b:
                        min_value_b=min_cube_value
    return(min_value_a,max_value_a,min_value_b,max_value_b)



def minimum_median_season_month_values_from_nested_dictionary(nested_dictionary, season_list):
    '''
    Searches through deepest nested dictionary level, to quantify minimum median season and minimum median month within season_list (3rd level names)
    '''
    minimum_median_season=1e9
    minimum_median_month=1e9
    for model,year_dictionaries in nested_dictionary.items():
        for year, month_season_dictionaries in year_dictionaries.items():
            for iseason,season in enumerate(season_list):
                cube=nested_dictionary[model][year][season]
                if iseason<4:
                    if np.median(np.abs(cube.data))<=minimum_median_season:
                        print(f'Changing minimum season from {minimum_median_season} to {np.median(np.abs(cube.data))}')
                        minimum_median_season= np.median(np.abs(cube.data))
                else:
                    if np.median(np.abs(cube.data))<=minimum_median_month:
                        print(f'Changing minimum month from {minimum_median_month} to {np.median(np.abs(cube.data))}')
                        minimum_median_month= np.median(np.abs(cube.data))
    return(minimum_median_season, minimum_median_month)


def minimum_median_month_values_from_nested_dictionary(nested_dictionary, month_list):
    '''
    Searches through deepest nested dictionary level, to quantify minimum median month value within month_list (3rd level names)
    '''
    minimum_median_month=1e9
    for model,year_dictionaries in nested_dictionary.items():
        for year, month_dictionaries in year_dictionaries.items():
            for imonth,month in enumerate(month_list):
                cube=nested_dictionary[model][year][month]
                if np.median(np.abs(cube.data))<=minimum_median_month:
                    print(f'Changing minimum month from {minimum_median_month} to {np.median(np.abs(cube.data))}')
                    minimum_median_month= np.median(np.abs(cube.data))
    return(minimum_median_month)



def get_colorbar_ticks_months_only(nested_dictionary,minimum_median_month,extreme_values,alternative_map):
    '''
    Automatically calculate colorbar and ticks for multiple cubes across multiple months (no seasons, so only 1 set of colorbar attributes calculated and returned)
    accounting for magnitude differences in median and range to compress values near zero where appropriate
    '''
    min_month_val, max_month_val = get_min_max_from_nested_dictionary(nested_dictionary,extreme_values) ## distinct set of min/max values for months, split at index==4
    range_month_val= max_month_val - min_month_val
    ratio_month_val= minimum_median_month / range_month_val *100
    ## power values calculated to indicate the degree of scaling exponent to assign in automated colorbar limit calculations - higher power vales have greater degree of compression near zero
    ## colorbar xlimits may be positive (unidirectional) or positive and negative (diverergent)
    if min_month_val >= 0 or max_month_val<= 0:
        power_val=assign_power_unidirectional(ratio_month_val)
        colorbar_ticks_month,cmap_month= get_cbar_limits(min_month_val,max_month_val,assign_power_unidirectional(ratio_month_val),alternative_map,12,extreme_values)
    else:
        power_divergent_val=assign_power_divergent(ratio_month_val,np.abs(min_month_val),np.abs(max_month_val))
        colorbar_ticks_month,cmap_month= get_cbar_limits(min_month_val,max_month_val,assign_power_divergent(ratio_month_val,np.abs(min_month_val),np.abs(max_month_val)),alternative_map,7,extreme_values)
    return(colorbar_ticks_month,cmap_month)



def get_colorbar_ticks_seasons_months(nested_dictionary,minimum_median_season,minimum_median_month,extreme_values,alternative_map):
    '''
    Automatically calculate colorbar and ticks for multiple cubes across multiple seasons and months
    accounting for magnitude differences in median and range to compress values near zero where appropriate
    '''
    min_season_val,max_season_val,min_month_val,max_month_val = get_two_sets_min_max_from_nested_dictionary(nested_dictionary,4,extreme_values) ## distinct set of min/max values for months, split at index==4
    range_season_val= max_season_val - min_season_val
    range_month_val= max_month_val - min_month_val
    ratio_season_val= minimum_median_season / range_season_val *100
    ratio_month_val= minimum_median_month / range_month_val *100
    ## power values calculated to indicate the degree of scaling exponent to assign in automated colorbar limit calculations - higher power vales have greater degree of compression near zero
    ## colorbar xlimits may be positive (unidirectional) or positive and negative (diverergent)
    if min_season_val >= 0 or max_season_val <= 0: ## unidirectional
        power_val=assign_power_unidirectional(ratio_season_val)
        colorbar_ticks_season,cmap_season= get_cbar_limits(min_season_val,max_season_val,power_val,alternative_map,12,extreme_values) ## alternative_map==0, nticks==12 colorbar ticks return 11 if extreme removed
    else: ## divergent
        power_divergent_val=assign_power_divergent(ratio_season_val,np.abs(min_season_val),max_season_val)
        colorbar_ticks_season,cmap_season= get_cbar_limits(min_season_val,max_season_val,power_divergent_val,alternative_map,7,extreme_values) ##7 levels to be reduced for either side if extreme removed
    if min_month_val >= 0 or max_month_val <= 0:
        power_val=assign_power_unidirectional(ratio_month_val)
        colorbar_ticks_month,cmap_month= get_cbar_limits(min_month_val,max_month_val,assign_power_unidirectional(ratio_month_val),alternative_map,12,extreme_values)
    else:
        power_divergent_val=assign_power_divergent(ratio_month_val,np.abs(min_month_val),np.abs(max_month_val))
        colorbar_ticks_month,cmap_month= get_cbar_limits(min_month_val,max_month_val,assign_power_divergent(ratio_month_val,np.abs(min_month_val),np.abs(max_month_val)),alternative_map,7,extreme_values)
    return(colorbar_ticks_season,colorbar_ticks_month,cmap_season,cmap_month)

