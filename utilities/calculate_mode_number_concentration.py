'''
Functions to calculate mode number concentrations (cm-3) - currently only for UKCA 5 mode setupmultiple i_mode_setup options available
Converts number mixing ratios according to particle density of air - renames long_name for each cube
Returns a cubelist of number concentrations per mode
'''

import iris
import sys
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract ## likely not used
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


from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA_Library within github_root_path.aerosol_evaluation_toolkit.UKCA_postproc


def calc_N_conc_i_mode_setup_2(filepath_month,particle_density_of_air,mode_names):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



def calc_N_conc_i_mode_setup_2_regrid(filepath_month,particle_density_of_air,mode_names,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    ## target cubes and regrid
    ## NUC SOL
    target_nuc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'nuc_sol'))
    if isinstance(target_nuc_sol_cube, iris.cube.CubeList):
        target_nuc_sol_cube=target_nuc_sol_cube[0]
    if number_cubes_list[0].coord('latitude').bounds is None:
        number_cubes_list[0].coord('latitude').guess_bounds()
    if number_cubes_list[0].coord('longitude').bounds is None:
        number_cubes_list[0].coord('longitude').guess_bounds()
    if target_nuc_sol_cube.coord('latitude').bounds is None:
        target_nuc_sol_cube.coord('latitude').guess_bounds()
    if target_nuc_sol_cube.coord('longitude').bounds is None:
        target_nuc_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[0]= number_cubes_list[0].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ##  AIT SOL
    number_cubes_list[1]= number_cubes_list[1].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## ACC SOL
    number_cubes_list[2]= number_cubes_list[2].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## COR SOL
    number_cubes_list[3]= number_cubes_list[3].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## AIT INS
    number_cubes_list[4]= number_cubes_list[4].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



#############################################
## i_mode_setup==8 version
## i_sussbcocdu_7mode
## du in acc and coa (as modal)
## else as i_mode_setup==2
#############################################



def calc_N_conc_i_mode_setup_8(filepath_month,particle_density_of_air,mode_names):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins, acc_ins, coa_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119', 'm01s34i122','m01s34i124']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



def calc_N_conc_i_mode_setup_8_regrid(filepath_month,particle_density_of_air,mode_names,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins, acc_ins, coa_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119', 'm01s34i122','m01s34i124']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    ## target cubes and regrid
    ## NUC SOL
    target_nuc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'nuc_sol'))
    if isinstance(target_nuc_sol_cube, iris.cube.CubeList):
        target_nuc_sol_cube=target_nuc_sol_cube[0]
    if number_cubes_list[0].coord('latitude').bounds is None:
        number_cubes_list[0].coord('latitude').guess_bounds()
    if number_cubes_list[0].coord('longitude').bounds is None:
        number_cubes_list[0].coord('longitude').guess_bounds()
    if target_nuc_sol_cube.coord('latitude').bounds is None:
        target_nuc_sol_cube.coord('latitude').guess_bounds()
    if target_nuc_sol_cube.coord('longitude').bounds is None:
        target_nuc_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[0]= number_cubes_list[0].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ##  AIT SOL
    number_cubes_list[1]= number_cubes_list[1].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## ACC SOL
    number_cubes_list[2]= number_cubes_list[2].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## COR SOL
    number_cubes_list[3]= number_cubes_list[3].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## AIT INS
    number_cubes_list[4]= number_cubes_list[4].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    ## ACC INS
    number_cubes_list[5]= number_cubes_list[5].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    ## COA INS
    number_cubes_list[6]= number_cubes_list[6].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



#############################################
## i_mode_setup==10 version
## sussbcocntnh_5mode_7cpt
## nitrates included but dust classic 
## essentially identical to setup 2
#############################################


def calc_N_conc_i_mode_setup_10(filepath_month,particle_density_of_air,mode_names):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



def calc_N_conc_i_mode_setup_10_regrid(filepath_month,particle_density_of_air,mode_names,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    ## target cubes and regrid
    ## NUC SOL
    target_nuc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'nuc_sol'))
    if isinstance(target_nuc_sol_cube, iris.cube.CubeList):
        target_nuc_sol_cube=target_nuc_sol_cube[0]
    if number_cubes_list[0].coord('latitude').bounds is None:
        number_cubes_list[0].coord('latitude').guess_bounds()
    if number_cubes_list[0].coord('longitude').bounds is None:
        number_cubes_list[0].coord('longitude').guess_bounds()
    if target_nuc_sol_cube.coord('latitude').bounds is None:
        target_nuc_sol_cube.coord('latitude').guess_bounds()
    if target_nuc_sol_cube.coord('longitude').bounds is None:
        target_nuc_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[0]= number_cubes_list[0].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ##  AIT SOL
    number_cubes_list[1]= number_cubes_list[1].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## ACC SOL
    number_cubes_list[2]= number_cubes_list[2].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## COR SOL
    number_cubes_list[3]= number_cubes_list[3].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## AIT INS
    number_cubes_list[4]= number_cubes_list[4].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)




####################################
## i_mode_setup==11 version
## solinsol
## sulfate in soluble modes
## dust in accumulation and coarse
####################################


def calc_N_conc_i_mode_setup_11(filepath_month,particle_density_of_air,mode_names):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, acc_ins, coa_ins -  Number mixing ratios including h2so4 soluble and dust insoluble (appending supercoarse m01s34i262 if it exists)
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i122','m01s34i124']
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    ## Test for sup_coa and if exists add - could in future use this functionality, but neglected for now -> LFRic
    #super_coarse_filename = iris.load(ukl.Obtain_name(filepath_month,'m01s34i262'))
    #if super_coarse_filename!=[]:
    #    number_cubes_list.append([iris.load(super_coarse_filename[0])
    number_conc_cubes = {}
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



def calc_N_conc_i_mode_setup_11_regrid(filepath_month,particle_density_of_air,mode_names,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, acc_ins, coa_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i122','m01s34i124']
    ## Test for sup_coa and if exists add - could in future use this functionality, but neglected for now -> LFRic
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    #super_coarse_filename = iris.load(ukl.Obtain_name(filepath_month,'m01s34i262'))
    #if super_coarse_filename!=[]:
    #    number_cubes_list.append([iris.load(super_coarse_filename[0])
    number_conc_cubes = {}
    ## target cubes and regrid
    ## NUC SOL
    target_nuc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'nuc_sol'))
    if isinstance(target_nuc_sol_cube, iris.cube.CubeList):
        target_nuc_sol_cube=target_nuc_sol_cube[0]
    if number_cubes_list[0].coord('latitude').bounds is None:
        number_cubes_list[0].coord('latitude').guess_bounds()
    if number_cubes_list[0].coord('longitude').bounds is None:
        number_cubes_list[0].coord('longitude').guess_bounds()
    if target_nuc_sol_cube.coord('latitude').bounds is None:
        target_nuc_sol_cube.coord('latitude').guess_bounds()
    if target_nuc_sol_cube.coord('longitude').bounds is None:
        target_nuc_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[0]= number_cubes_list[0].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ##  AIT SOL
    number_cubes_list[1]= number_cubes_list[1].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## ACC SOL
    number_cubes_list[2]= number_cubes_list[2].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## COR SOL
    number_cubes_list[3]= number_cubes_list[3].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## ACC INS - but still make use of existing target cube b/c just for resolution
    number_cubes_list[4]= number_cubes_list[4].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## COA INS - but still make use of existing target cube b/c just for resolution
    number_cubes_list[5]= number_cubes_list[5].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)


## 12
## Some temporary sidesteps here b/c the suits used in testing are those from science review, with poorly-defined stash and cube properties

def calc_N_conc_i_mode_setup_12(filepath_month,particle_density_of_air,mode_names):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins, acc_ins, coa_ins, sup_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119', 'm01s34i122','m01s34i124', 'm01s34i262'] ## 261 in AJ test suite - changed manually
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    for cube in number_cubes_list:
        ## Temporary fix for mode_setup==12 where science development suite had 261 instead of 262 for stash item insoluble supercoarse
        if cube.name() == 'm01s34i261': # temporary naming convention for supercoarse dust in i_mode_setup ==12 - should be 262 in future
            print('renaming supercoarse')
            cube.rename('number_concentration_of_insoluble_supercoarse_mode_aerosol')
            if cube.units.is_unknown():
                cube.units =  Unit('1')
        ## end of Temporary fix
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        if not number_conc.units or str(number_conc.units)=="unknown":
            number_conc.units = "m-3"
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)



def calc_N_conc_i_mode_setup_12_regrid(filepath_month,particle_density_of_air,mode_names,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ## nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins, acc_ins, coa_ins -  Number mixing ratios
    number_stashcodes = ['m01s34i101', 'm01s34i103', 'm01s34i107', 'm01s34i113', 'm01s34i119', 'm01s34i122','m01s34i124', 'm01s34i262'] ## 261 in AJ test suite - changed manually
    number_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in number_stashcodes])
    number_conc_cubes = {}
    ## target cubes and regrid
    ## NUC SOL
    target_nuc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'nuc_sol'))
    if isinstance(target_nuc_sol_cube, iris.cube.CubeList):
        target_nuc_sol_cube=target_nuc_sol_cube[0]
    if number_cubes_list[0].coord('latitude').bounds is None:
        number_cubes_list[0].coord('latitude').guess_bounds()
    if number_cubes_list[0].coord('longitude').bounds is None:
        number_cubes_list[0].coord('longitude').guess_bounds()
    if target_nuc_sol_cube.coord('latitude').bounds is None:
        target_nuc_sol_cube.coord('latitude').guess_bounds()
    if target_nuc_sol_cube.coord('longitude').bounds is None:
        target_nuc_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[0]= number_cubes_list[0].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ##  AIT SOL
    number_cubes_list[1]= number_cubes_list[1].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## ACC SOL
    number_cubes_list[2]= number_cubes_list[2].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## COR SOL
    number_cubes_list[3]= number_cubes_list[3].regrid(target_nuc_sol_cube, iris.analysis.AreaWeighted())
    ## AIT INS
    number_cubes_list[4]= number_cubes_list[4].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    ## ACC INS
    number_cubes_list[5]= number_cubes_list[5].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    ## COA INS
    number_cubes_list[6]= number_cubes_list[6].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    ## SUP INS
    number_cubes_list[7]= number_cubes_list[7].regrid(target_nuc_ins_cube, iris.analysis.AreaWeighted())
    for cube in number_cubes_list:
        ## Temporary fix for mode_setup==12 where science development suite had 261 instead of 262 for stash item insoluble supercoarse
        if cube.name() == 'm01s34i261': # temporary naming convention for supercoarse dust in i_mode_setup ==12 - should be 262 in future
            print('renaming supercoarse')
            cube.rename('number_concentration_of_insoluble_supercoarse_mode_aerosol')
            if cube.units.is_unknown():
                cube.units =  Unit('1')
        ## end of Temporary fix
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        if not number_conc.units or str(number_conc.units)=="unknown":
            number_conc.units = "m-3"
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)













