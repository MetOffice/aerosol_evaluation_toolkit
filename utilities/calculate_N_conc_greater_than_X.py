'''
Calculate and return the 3D cube of number concentration (cm-3) greater than specified DRY DIAMETER
Adapted from code supplied by Ruth Price (RP)
'''

import iris
import sys
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract
import numpy as np
import scipy as sp
from pathlib import Path  

## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

from aerosol_evaluation_toolkit.utilities.lognormal_functions import * ## lognornmal functions for size distribution aspect of N_X calculation if needed (may be written out as stash items, which is preferential)


## LR - removed '5' from 5mode aspect of title. Should work for all casesm, so long as care taken to pass correct mode_dictionary (mode names and sigma values)

def calculate_mode_Nx(radius_in_meters,number_conc_cubes,diameter_cubes,mode_dictionary,N_total):
    cubes_to_sum_less_than_x = []
    mode_dictionary_keys= mode_dictionary.keys()
    for mode in mode_dictionary_keys:
        print("\nIntegrating {} mode".format(mode))
        print('for radius= '+str(radius_in_meters)+'m')
        number_conc = number_conc_cubes[mode]
        diameter = diameter_cubes[mode]
        radius = diameter / 2 # the function wants radius
        sigma = mode_dictionary[mode]
        less_than_d_x_mode = lognormal_cumulative(number_conc,radius_in_meters,radius.data,sigma)
        cubes_to_sum_less_than_x.append(less_than_d_x_mode)
    less_than_x = np.sum(cubes_to_sum_less_than_x)
    if int(radius_in_meters*2e9)>10:
        less_than_x.long_name='number_concentration_of_particles_smaller_than_diameter_'+str(round(int(radius_in_meters*2e9),-1))+'_nm' # the -1 in round command indicates 1st dp on left of units
    else:
        less_than_x.long_name='number_concentration_of_particles_smaller_than_diameter_'+str(int(radius_in_meters*2e9))+'_nm' 
    N_x= N_total - less_than_x
    if int(radius_in_meters*2e9)>10:
        N_x.var_name='N'+str(round(int(radius_in_meters*2e9),-1))
        N_x.long_name='number_concentration_of_particles_larger_than_diameter_'+str(round(int(radius_in_meters*2e9),-1))+'_nm'
    else:
        N_x.var_name='N'+str(int(radius_in_meters*2e9))
        N_x.long_name='number_concentration_of_particles_larger_than_diameter_'+str(int(radius_in_meters*2e9))+'_nm'
    return(N_x)



def cumulative_bin(ibin,radius_in_meters,cube,bin_median_radii,bin_sigma_list):
    bin_radius=bin_median_radii[ibin]/1000000 ## convert from um to m
    bin_sigma=bin_sigma_list[ibin]
    less_than_d_X_bin= lognormal_cumulative(cube,radius_in_meters,bin_radius,bin_sigma)
    return(less_than_d_X_bin)

## remove '5' from 5more b/c should work in all i_mode_setup cases

def calculate_mode_6bin_Nx(radius_in_meters,number_conc_cubes,diameter_cubes,mode_dictionary,N_total,N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,bin_median_radii,bin_sigma_list):
    cubes_to_sum_less_than_x = []
    mode_dictionary_keys= mode_dictionary.keys()
    for mode in mode_dictionary_keys:
        print("\nIntegrating {} mode".format(mode))
        number_conc = number_conc_cubes[mode]
        diameter = diameter_cubes[mode]
        radius = diameter / 2 # the function requires radii ## RP
        sigma = mode_dictionary[mode]
        less_than_d_x_mode = lognormal_cumulative(number_conc,radius_in_meters,radius.data,sigma)
        cubes_to_sum_less_than_x.append(less_than_d_x_mode)
    bin_1_cube_less_than_d=cumulative_bin(0,radius_in_meters,N_bin_1,bin_median_radii,bin_sigma_list)
    cubes_to_sum_less_than_x.append(bin_1_cube_less_than_d)
    bin_2_cube_less_than_d=cumulative_bin(1,radius_in_meters,N_bin_2,bin_median_radii,bin_sigma_list)
    cubes_to_sum_less_than_x.append(bin_2_cube_less_than_d)
    bin_3_cube_less_than_d=cumulative_bin(2,radius_in_meters,N_bin_3,bin_median_radii,bin_sigma_list)
    cubes_to_sum_less_than_x.append(bin_3_cube_less_than_d)
    bin_4_cube_less_than_d=cumulative_bin(3,radius_in_meters,N_bin_4,bin_median_radii,bin_sigma_list)
    cubes_to_sum_less_than_x.append(bin_4_cube_less_than_d)
    bin_5_cube_less_than_d=cumulative_bin(4,radius_in_meters,N_bin_5,bin_median_radii,bin_sigma_list)
    cubes_to_sum_less_than_x.append(bin_5_cube_less_than_d)
    bin_6_cube_less_than_d=cumulative_bin(5,radius_in_meters,N_bin_6,bin_median_radii,bin_sigma_list)
    cubes_to_sum_less_than_x.append(bin_6_cube_less_than_d)
    less_than_x = np.sum(cubes_to_sum_less_than_x)
    if int(radius_in_meters*2e9)>10:
        less_than_x.long_name='number_concentration_of_particles_smaller_than_diameter_'+str(round(int(radius_in_meters*2e9),-1))+'_nm'
        N_x= N_total - less_than_x
        N_x.var_name='N'+str(round(int(radius_in_meters*2e9),-1))
        N_x.long_name='number_concentration_of_particles_larger_than_diameter_'+str(round(int(radius_in_meters*2e9),-1))+'_nm'
    else:
        less_than_x.long_name='number_concentration_of_particles_smaller_than_diameter_'+str(int(radius_in_meters*2e9))+'_nm'
        N_x= N_total - less_than_x
        N_x.var_name='N'+str(int(radius_in_meters*2e9))
        N_x.long_name='number_concentration_of_particles_larger_than_diameter_'+str(int(radius_in_meters*2e9))+'_nm'
    return(N_x)
