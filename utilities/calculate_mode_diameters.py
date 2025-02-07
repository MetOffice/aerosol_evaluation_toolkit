'''
Functions to calculate and return 3D cube of mode diameters
based on mode volume fractions and number concentrations - used to plot size distributions
Follows code from RPrice (RP) and L0/L1_processing (KP/JVT)
'''

import iris
import sys
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract
import numpy as np
from pathlib import Path


## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl  ## UKCA_Library within github_root_path.aerosol_evaluation_toolkit.UKCA_postproc


## Specify species densities according to ukca_mode_setup.F90

species_densities = {
    'black_carbon': iris.coords.AuxCoord(1500,units='kg m-3'),
    'particulate_organic_matter': iris.coords.AuxCoord(1500,units='kg m-3'),
    'sulfuric_acid': iris.coords.AuxCoord(1769,units='kg m-3'),
    'seasalt': iris.coords.AuxCoord(2650,units='kg m-3')
    }


def calc_diameters_5mode(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    '''
    # load mass mixing ratios of each mode/species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126' }
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    mass_conc_cubes = {}
    for cube in mmr_cubes_list:
        label = ukl.get_label(mmr_stashcodes.keys(),cube)
        mcon = cube * cube_air_density # 3D data
        mcon.long_name = "mass_concentration_of_{}_mode".format(label)
        mcon.convert_units('ug.m-3')
        mass_conc_cubes[label] = mcon
    ###############################################################
    ## Convert mass concentration to volume fraction using species densities
    ###############################################################
    volume_cubes = iris.cube.CubeList([]) ## switching from dictionaries to cube lists
    for label in mass_conc_cubes:
        cube = mass_conc_cubes[label]
        mode = [mode for mode in mode_names if "_"+mode in label][0]
        species = [species for species in species_densities.keys() if species in cube.long_name][0]
        volume = cube / species_densities[species]
        volume.long_name = "volume_fraction_of_{}_in_{}_mode".format(species,mode)
        volume_cubes.append(volume)
    #####################################
    ## Calculate volume totals per mode
    #####################################
    volume_per_mode = {}
    for mode in mode_names:
        cubes_to_sum = [cube for cube in volume_cubes if "_"+mode in cube.long_name]
        total_volume_of_mode = np.sum(cubes_to_sum)
        if len(cubes_to_sum):
            total_volume_of_mode.long_name = "total_volume_fraction_of_{}_mode".format(mode)
            volume_per_mode[mode] = total_volume_of_mode
    ###################################################################
    ## Calculate median diameter of each mode based on volume and number
    ###################################################################
    diameter_cubes = {}
    for i,mode in enumerate(mode_names):
        volume_fraction = volume_per_mode[mode]
        number_conc = cubelist_number_conc_cubes[mode]
        sigma = mode_sigmas[mode]
        diameter = iris.analysis.maths.exponentiate((6*volume_fraction/number_conc)/(np.pi*np.exp(4.5*(np.log(sigma))**2)),1./3.)  # natural logs
        ## above raises 1st term to power 1/3. Term matchs calculation in ukca_mode_setup.F90 subroutine
        diameter.long_name = "mean_diameter_of_{}_mode".format(mode)
        diameter.convert_units('m')
        diameter_cubes[mode] = diameter
    return(diameter_cubes)



def regrid_mmr_cube(mmr_cube,target_cube):
    if mmr_cube.coord('latitude').bounds is None:
        mmr_cube.coord('latitude').guess_bounds()
    if mmr_cube.coord('longitude').bounds is None:
        mmr_cube.coord('longitude').guess_bounds()
    if target_cube.coord('latitude').bounds is None:
        target_cube.coord('latitude').guess_bounds()
    if target_cube.coord('longitude').bounds is None:
        target_cube.coord('longitude').guess_bounds()
    mmr_cube= mmr_cube.regrid(target_cube, iris.analysis.AreaWeighted())
    return(mmr_cube)

def calc_diameters_5mode_regrid(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes,target_cube_path): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    cubes read in here using stash codes are regridded. Others passed in are already on the target grid
    '''
    # load mass mixing ratios of each mode/species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126' }
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    ## Regrid all cubes
    ## SO4 NUC SOL
    target_so4_nuc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_nucleation'))
    if isinstance(target_so4_nuc_sol_cube, iris.cube.CubeList):
        target_so4_nuc_sol_cube=target_so4_nuc_sol_cube[0]
    mmr_cubes_list[0]= regrid_mmr_cube(mmr_cubes_list[0],target_so4_nuc_sol_cube)
    ## SO4 AIT SOL
    target_so4_ait_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_aitken'))
    if isinstance(target_so4_ait_sol_cube, iris.cube.CubeList):
        target_so4_ait_sol_cube=target_so4_ait_sol_cube[0]
    mmr_cubes_list[1]= regrid_mmr_cube(mmr_cubes_list[1],target_so4_ait_sol_cube)
    ## BC AIT SOL
    target_bc_ait_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'black_carbon_in_soluble_aitken'))
    if isinstance(target_bc_ait_sol_cube, iris.cube.CubeList):
        target_bc_ait_sol_cube=target_bc_ait_sol_cube[0]
    mmr_cubes_list[2]= regrid_mmr_cube(mmr_cubes_list[2],target_bc_ait_sol_cube)
    ## PM AIT SOL
    target_pom_ait_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'particulate_organic_matter_in_soluble_aitken'))
    if isinstance(target_pom_ait_sol_cube, iris.cube.CubeList):
        target_pom_ait_sol_cube=target_pom_ait_sol_cube[0]
    mmr_cubes_list[3]= regrid_mmr_cube(mmr_cubes_list[3],target_pom_ait_sol_cube)
    ## SO4 ACC SOL
    target_so4_acc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_accumulation'))
    if isinstance(target_so4_acc_sol_cube, iris.cube.CubeList):
        target_so4_acc_sol_cube=target_so4_acc_sol_cube[0]
    mmr_cubes_list[4]= regrid_mmr_cube(mmr_cubes_list[4],target_so4_acc_sol_cube)
    ## BC ACC SOL
    target_bc_acc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'black_carbon_in_soluble_accumulation'))
    if isinstance(target_bc_acc_sol_cube, iris.cube.CubeList):
        target_bc_acc_sol_cube=target_bc_acc_sol_cube[0]
    mmr_cubes_list[5]= regrid_mmr_cube(mmr_cubes_list[5],target_bc_acc_sol_cube)
    ##  POM ACC SOL
    target_pom_acc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'particulate_organic_matter_in_soluble_accumulation'))
    if isinstance(target_pom_acc_sol_cube, iris.cube.CubeList):
        target_pom_acc_sol_cube=target_pom_acc_sol_cube[0]
    mmr_cubes_list[6]= regrid_mmr_cube(mmr_cubes_list[6],target_pom_acc_sol_cube)
    ## SS  ACC SOL
    target_ss_acc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'seasalt_in_soluble_accumulation'))
    if isinstance(target_ss_acc_sol_cube, iris.cube.CubeList):
        target_ss_acc_sol_cube=target_ss_acc_sol_cube[0]
    mmr_cubes_list[7]= regrid_mmr_cube(mmr_cubes_list[7],target_ss_acc_sol_cube)
    ## SO4 COR SOL
    target_so4_cor_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_coarse'))
    if isinstance(target_so4_cor_sol_cube, iris.cube.CubeList):
        target_so4_cor_sol_cube=target_so4_cor_sol_cube[0]
    mmr_cubes_list[8]= regrid_mmr_cube(mmr_cubes_list[8],target_so4_cor_sol_cube)
    ## BC COR SOL
    target_bc_cor_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'black_carbon_in_soluble_coarse'))
    if isinstance(target_bc_cor_sol_cube, iris.cube.CubeList):
        target_bc_cor_sol_cube=target_bc_cor_sol_cube[0]
    mmr_cubes_list[9]= regrid_mmr_cube(mmr_cubes_list[9],target_bc_cor_sol_cube)
    ## POM COR SOL
    target_pom_cor_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'particulate_organic_matter_in_soluble_coarse'))
    if isinstance(target_pom_cor_sol_cube, iris.cube.CubeList):
        target_pom_cor_sol_cube=target_pom_cor_sol_cube[0]
    mmr_cubes_list[10]= regrid_mmr_cube(mmr_cubes_list[10],target_pom_cor_sol_cube)
    ## SS COR SOL
    target_ss_cor_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'seasalt_in_soluble_coarse'))
    if isinstance(target_ss_cor_sol_cube, iris.cube.CubeList):
        target_ss_cor_sol_cube=target_ss_cor_sol_cube[0]
    mmr_cubes_list[11]= regrid_mmr_cube(mmr_cubes_list[11],target_ss_cor_sol_cube)
    ## BC AIT INS
    target_bc_ait_ins_cube=iris.load(ukl.Obtain_name(target_cube_path,'black_carbon_in_insoluble_aitken'))
    if isinstance(target_bc_ait_ins_cube, iris.cube.CubeList):
        target_bc_ait_ins_cube=target_bc_ait_ins_cube[0]
    mmr_cubes_list[12]= regrid_mmr_cube(mmr_cubes_list[12],target_bc_ait_ins_cube)
    ## POM AIT INS
    target_pom_ait_ins_cube=iris.load(ukl.Obtain_name(target_cube_path,'particulate_organic_matter_in_insoluble_aitken'))
    if isinstance(target_pom_ait_ins_cube, iris.cube.CubeList):
        target_pom_ait_ins_cube=target_pom_ait_ins_cube[0]
    mmr_cubes_list[13]= regrid_mmr_cube(mmr_cubes_list[13],target_pom_ait_ins_cube)
    ## POM AIT SOL
    target_pom_ait_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'particulate_organic_matter_in_soluble_nucleation'))
    if isinstance(target_pom_ait_sol_cube, iris.cube.CubeList):
        target_pom_ait_sol_cube=target_pom_ait_sol_cube[0]
    mmr_cubes_list[14]= regrid_mmr_cube(mmr_cubes_list[14],target_pom_ait_sol_cube)
    mass_conc_cubes = {}
    for cube in mmr_cubes_list:
        label = ukl.get_label(mmr_stashcodes.keys(),cube)
        mcon = cube * cube_air_density # 3D data
        mcon.long_name = "mass_concentration_of_{}_mode".format(label)
        mcon.convert_units('ug.m-3')
        mass_conc_cubes[label] = mcon
    ###############################################################
    ## Convert mass concentration to volume fraction using species densities
    ###############################################################
    volume_cubes = iris.cube.CubeList([]) ## switching from dictionaries to cube lists
    for label in mass_conc_cubes:
        cube = mass_conc_cubes[label]
        mode = [mode for mode in mode_names if "_"+mode in label][0]
        species = [species for species in species_densities.keys() if species in cube.long_name][0]
        volume = cube / species_densities[species]
        volume.long_name = "volume_fraction_of_{}_in_{}_mode".format(species,mode)
        volume_cubes.append(volume)
    #####################################
    ## Calculate volume totals per mode
    #####################################
    volume_per_mode = {}
    for mode in mode_names:
        cubes_to_sum = [cube for cube in volume_cubes if "_"+mode in cube.long_name]
        total_volume_of_mode = np.sum(cubes_to_sum)
        if len(cubes_to_sum):
            total_volume_of_mode.long_name = "total_volume_fraction_of_{}_mode".format(mode)
            volume_per_mode[mode] = total_volume_of_mode
    ###################################################################
    ## Calculate median diameter of each mode based on volume and number
    ###################################################################
    diameter_cubes = {}
    for i,mode in enumerate(mode_names):
        volume_fraction = volume_per_mode[mode]
        number_conc = cubelist_number_conc_cubes[mode]
        sigma = mode_sigmas[mode]
        diameter = iris.analysis.maths.exponentiate((6*volume_fraction/number_conc)/(np.pi*np.exp(4.5*(np.log(sigma))**2)),1./3.)  # natural logs
        ## above raises 1st term to power 1/3. Term matchs calculation in ukca_mode_setup.F90 subroutine
        diameter.long_name = "mean_diameter_of_{}_mode".format(mode)
        diameter.convert_units('m')
        diameter_cubes[mode] = diameter
    return(diameter_cubes)
