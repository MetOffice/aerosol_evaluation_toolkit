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
import warnings ## to suppress specific, excessive runtime warnings
from iris.warnings import IrisUserWarning
from iris.warnings import IrisVagueMetadataWarning
from cf_units import Unit



## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl  ## UKCA_Library within github_root_path.aerosol_evaluation_toolkit.UKCA_postproc


## Specify species densities according to ukca_mode_setup.F90
## Learning that nitrate (NO3) is likely the sum of ammonium (NH4) and sodium nitrate (NANO3)

species_densities = {
    'sulfuric_acid': iris.coords.AuxCoord(1769,units='kg m-3'),
    'black_carbon': iris.coords.AuxCoord(1500,units='kg m-3'),
    'particulate_organic_matter': iris.coords.AuxCoord(1500,units='kg m-3'),
    'seasalt': iris.coords.AuxCoord(2165,units='kg m-3'),
    'dust': iris.coords.AuxCoord(2650,units='kg m-3'),
    'nitrate': iris.coords.AuxCoord(1500,units='kg m-3'),
    'sodium_nitrate': iris.coords.AuxCoord(1600,units='kg m-3'),
    'ammonium': iris.coords.AuxCoord(1769,units='kg m-3'),
    }  ## set within 'ukca_mode_setup.F90' - then seasalt value overwritten using l_fix_nacl_density_in

# original densities
## 1769.0,1500.0,1500.0,1600.0,2650.0,1500.0
## h2so4 bc    oc     nacl    dust  so
## IF ( l_fix_nacl_density_in ) THEN
#  glomap_variables_local%rhocomp(cp_cl) = rho_nacl

## where
## REAL, PARAMETER :: rho_nacl = 2165.0       ! Correct NaCl density (kg m^-3)







def calc_diameters_i_mode_setup_2(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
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
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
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

def calc_diameters_i_mode_setup_2_regrid(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes,target_cube_path): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    cubes read in here using stash codes are regridded. Others passed in are already on the target grid
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126' }
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    ## Regrid all cubes
    ## SO4 NUC SOL
    target_so4_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_nucleation'))
    if isinstance(target_so4_cube, iris.cube.CubeList):
        target_so4_cube=target_so4_cube[0]
    for i_cube, cube in enumerate(mmr_cubes_list):
        mmr_cubes_list[i_cube]= regrid_mmr_cube(mmr_cubes_list[i_cube],target_so4_cube)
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



#############################################
## i_mode_setup==8 version
## i_sussbcocdu_7mode
## du in acc and coa (as i_mode_setup==11)
## else as i_mode_setup==2
#############################################

def calc_diameters_i_mode_setup_8(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126','dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol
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




def calc_diameters_i_mode_setup_8_regrid(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes,target_cube_path): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    cubes read in here using stash codes are regridded. Others passed in are already on the target grid
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol 
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    ## Regrid all cubes
    ## SO4 NUC SOL
    target_so4_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_nucleation'))
    if isinstance(target_so4_cube, iris.cube.CubeList):
        target_so4_cube=target_so4_cube[0]
    for i_cube, cube in enumerate(mmr_cubes_list):
        mmr_cubes_list[i_cube]= regrid_mmr_cube(mmr_cubes_list[i_cube],target_so4_cube)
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


## 10
##
## note scaling for sodium nitrate applied
## to MMR values from stash 250 and 251

def calc_diameters_i_mode_setup_10(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    ## Revision based on understanding that nitrate (NO3) is the total of ammonium (NH4) and sodium nitrate (NANO3)
    ##mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'ammonium_in_soluble_aitken': 'm01s34i133', 'ammonium_in_soluble_accumulation': '34134', 'ammonium_in_soluble_coarse': 'm01s34i135', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139'} # dust classic for i_mode_setup==10.. 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol 
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139','sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251'} # dust classic for i_mode_setup==10.. 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol 
    ##
    ## NOTE - Nitrate species concentrations in nucleation mode ammonium_nitrate_in_soluble_nucleation: 34132 and :34136 are currently only placeholds - can be added here later!
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    mass_conc_cubes = {}
    for cube in mmr_cubes_list:
        ## scaling sodium nitrate
        if "sodium_nitrate" in cube.name(): ## need to convert mass fraction by molar mass ratio
            scaling_ratio = 62.0049 / 84.9947
            print("rescaling sodium nitrate mass fraction using molar mass ratio")
            cube = cube*scaling_ratio
        ## end scaling sodium nitrate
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




def calc_diameters_i_mode_setup_10_regrid(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes,target_cube_path): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    cubes read in here using stash codes are regridded. Others passed in are already on the target grid
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    ## Revision based on understanding that nitrate (NO3) is the total of ammonium (NH4) and sodium nitrate (NANO3)
    ##mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'ammonium_in_soluble_aitken': 'm01s34i133', 'ammonium_in_soluble_accumulation': '34134', 'ammonium_in_soluble_coarse': 'm01s34i135', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139'} # dust classic for i_mode_setup==10.. 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol 
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251'} # dust classic for i_mode_setup==10.. 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol 
    ##
    ## NOTE - Nitrate species concentrations in nucleation mode ammonium_nitrate_in_soluble_nucleation: 34132 and :34136 are currently only placeholds - can be added here later!
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    ## Regrid all cubes
    ## SO4 NUC SOL
    target_so4_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_nucleation'))
    if isinstance(target_so4_cube, iris.cube.CubeList):
        target_so4_cube=target_so4_cube[0]
    for i_cube, cube in enumerate(mmr_cubes_list):
        mmr_cubes_list[i_cube]= regrid_mmr_cube(mmr_cubes_list[i_cube],target_so4_cube)
    mass_conc_cubes = {}
    for cube in mmr_cubes_list:
        ## scaling sodium nitrate
        if "sodium_nitrate" in cube.name(): ## need to convert mass fraction by molar mass ratio
            scaling_ratio = 62.0049 / 84.9947
            print("rescaling sodium nitrate mass fraction using molar mass ratio")
            cube = cube*scaling_ratio
        ## end scaling sodium nitrate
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







####################################
## i_mode_setup==11 version
## solinsol
## sulfate in soluble modes
## dust in accumulation and coarse
####################################


def calc_diameters_i_mode_setup_11(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species - sol/insol only has 2 species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'sulfuric_acid_in_soluble_accumulation': 'm01s34i108', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol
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


def calc_diameters_i_mode_setup_11_regrid(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes,target_cube_path): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    cubes read in here using stash codes are regridded. Others passed in are already on the target grid
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'sulfuric_acid_in_soluble_accumulation': 'm01s34i108', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125'} #'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118' -- removed solube dust b/c not evident in sol/insol
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    ## Regrid all cubes
    ## SO4 NUC SOL
    target_so4_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_nucleation'))
    for i_cube, cube in enumerate(mmr_cubes_list):
        mmr_cubes_list[i_cube]= regrid_mmr_cube(mmr_cubes_list[i_cube],target_so4_cube)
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


## 12


def calc_diameters_i_mode_setup_12(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    ## Revision based on understanding that nitrate (NO3) is the total of ammonium (NH4) and sodium nitrate (NANO3)
    ##mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'ammonium_in_soluble_aitken': 'm01s34i133', 'ammonium_in_soluble_accumulation': '34134', 'ammonium_in_soluble_coarse': 'm01s34i135', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125', 'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118', 'dust_in_insoluble_supercoarse': 'm01s34i263'}
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125', 'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118', 'dust_in_insoluble_supercoarse': 'm01s34i263', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251'}
    ##
    ## NOTE - Nitrate species concentrations in nucleation mode ammonium_nitrate_in_soluble_nucleation: 34132 and :34136 are currently only placeholds - can be added here later!
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    mass_conc_cubes = {}
    for cube in mmr_cubes_list:
        ## Temporary fix for mode_setup==12 where science development suite had 262 instead of 263 for stash item insoluble supercoarse
        if cube.name() == 'm01s34i262': # temporary naming convention for supercoarse dust in i_mode_setup ==12 - should be 263 in future
            print('renaming supercoarse')
            cube.rename('mass_fraction_of_dust_in_insoluble_supercoarse_mode_dry_aerosol_in_air')
            if cube.units.is_unknown():
                cube.units =  Unit('kg kg-1')
        ## end of Temporary fix
        ## scaling sodium nitrate
        if "sodium_nitrate" in cube.name(): ## need to convert mass fraction by molar mass ratio
            scaling_ratio = 62.0049 / 84.9947
            print("rescaling sodium nitrate mass fraction using molar mass ratio")
            cube = cube*scaling_ratio
        ## end scaling sodium nitrate
        label = ukl.get_label(mmr_stashcodes.keys(),cube)
        mcon = cube * cube_air_density # 3D data
        mcon.long_name = "mass_concentration_of_{}_mode".format(label)
        if mcon.units.is_unknown():
            mcon.units = Unit('ug.m-3')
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




def calc_diameters_i_mode_setup_12_regrid(filepath_month,mode_sigmas,cube_air_density,mode_names,cubelist_number_conc_cubes,target_cube_path): ## where 'mode_names' are dictionary keys from dictionary of mode name and sigma values
    '''
    Calculate mean diameter from modal number and mass
    Requires a) total mass for each mode (ug.m-3)
    b) mode densities to calculate volume fractions 
    c) total volume fraction of each mode
    d) mode sigma values to calculate diameters
    cubes read in here using stash codes are regridded. Others passed in are already on the target grid
    '''
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # load mass mixing ratios of each mode/species
    ## Revision based on understanding that nitrate (NO3) is the total of ammonium (NH4) and sodium nitrate (NANO3)
    ##mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'ammonium_in_soluble_aitken': 'm01s34i133', 'ammonium_in_soluble_accumulation': '34134', 'ammonium_in_soluble_coarse': 'm01s34i135', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125', 'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118', 'dust_in_insoluble_supercoarse': 'm01s34i263'}
    mmr_stashcodes = {'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_aitken': 'm01s34i104', 'black_carbon_in_soluble_aitken': 'm01s34i105','particulate_organic_matter_in_soluble_aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126', 'nitrate_in_soluble_aitken': 'm01s34i137', 'nitrate_in_soluble_accumulation': 'm01s34i138', 'nitrate_in_soluble_coarse': 'm01s34i139', 'dust_in_insoluble_accumulation': 'm01s34i123', 'dust_in_insoluble_coarse': 'm01s34i125', 'dust_in_soluble_accumulation': 'm01s34i112', 'dust_in_soluble_coarse': 'm01s34i118', 'dust_in_insoluble_supercoarse': 'm01s34i263', 'sodium_nitrate_in_soluble_accumulation': 'm01s34i250', 'sodium_nitrate_in_soluble_coarse': 'm01s34i251'}
    ##
    ## NOTE - Nitrate species concentrations in nucleation mode ammonium_nitrate_in_soluble_nucleation: 34132 and :34136 are currently only placeholds - can be added here later!
    mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in mmr_stashcodes.values()])
    ## Regrid all cubes
    ## SO4 NUC SOL
    target_so4_cube=iris.load(ukl.Obtain_name(target_cube_path,'sulfuric_acid_in_soluble_nucleation'))
    if isinstance(target_so4_cube, iris.cube.CubeList):
        target_so4_cube=target_so4_cube[0]
    for i_cube, cube in enumerate(mmr_cubes_list):
        mmr_cubes_list[i_cube]= regrid_mmr_cube(mmr_cubes_list[i_cube],target_so4_cube)
    mass_conc_cubes = {}
    for cube in mmr_cubes_list:
        ## Temporary fix for mode_setup==12 where science development suite had 262 instead of 263 for stash item insoluble supercoarse
        if cube.name() == 'm01s34i262': # temporary naming convention for supercoarse dust in i_mode_setup ==12 - should be 263 in future
            print('renaming supercoarse')
            cube.rename('mass_fraction_of_dust_in_insoluble_supercoarse_mode_dry_aerosol_in_air')
            if cube.units.is_unknown():
                cube.units =  Unit('kg kg-1')
        ## end of Temporary fix
        ## scaling sodium nitrate
        if "sodium_nitrate" in cube.name(): ## need to convert mass fraction by molar mass ratio
            scaling_ratio = 62.0049 / 84.9947
            print("rescaling sodium nitrate mass fraction using molar mass ratio")
            cube = cube*scaling_ratio
        ## end scaling sodium nitrate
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



