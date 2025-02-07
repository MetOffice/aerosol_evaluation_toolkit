'''
Functions to calculate mode number concentrations (cm-3) - currently only for UKCA 5 mode setup
Converts number mixing ratios according to particle density of air - renames long_name for each cube
Returns a cubelist of number concentrations per mode
'''

import iris
import sys
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract ## likely not used
import numpy as np
from pathlib import Path


## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break


from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA_Library within github_root_path.aerosol_evaluation_toolkit.UKCA_postproc


def calc_N_conc_5mode(filepath_month,particle_density_of_air,mode_names):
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



def calc_N_conc_5mode_regrid(filepath_month,particle_density_of_air,mode_names,target_cube_path):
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
    target_ait_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'ait_sol'))
    if isinstance(target_ait_sol_cube, iris.cube.CubeList):
        target_ait_sol_cube=target_ait_sol_cube[0]
    if number_cubes_list[1].coord('latitude').bounds is None:
        number_cubes_list[1].coord('latitude').guess_bounds()
    if number_cubes_list[1].coord('longitude').bounds is None:
        number_cubes_list[1].coord('longitude').guess_bounds()
    if target_ait_sol_cube.coord('latitude').bounds is None:
        target_ait_sol_cube.coord('latitude').guess_bounds()
    if target_ait_sol_cube.coord('longitude').bounds is None:
        target_ait_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[1]= number_cubes_list[1].regrid(target_ait_sol_cube, iris.analysis.AreaWeighted())
    ## ACC SOL
    target_acc_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'acc_sol'))
    if isinstance(target_acc_sol_cube, iris.cube.CubeList):
        target_acc_sol_cube=target_acc_sol_cube[0]
    if number_cubes_list[2].coord('latitude').bounds is None:
        number_cubes_list[2].coord('latitude').guess_bounds()
    if number_cubes_list[2].coord('longitude').bounds is None:
        number_cubes_list[2].coord('longitude').guess_bounds()
    if target_acc_sol_cube.coord('latitude').bounds is None:
        target_acc_sol_cube.coord('latitude').guess_bounds()
    if target_acc_sol_cube.coord('longitude').bounds is None:
        target_acc_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[2]= number_cubes_list[2].regrid(target_acc_sol_cube, iris.analysis.AreaWeighted())
    ## COR SOL
    target_cor_sol_cube=iris.load(ukl.Obtain_name(target_cube_path,'cor_sol'))
    if isinstance(target_cor_sol_cube, iris.cube.CubeList):
        target_cor_sol_cube=target_cor_sol_cube[0]
    if number_cubes_list[3].coord('latitude').bounds is None:
        number_cubes_list[3].coord('latitude').guess_bounds()
    if number_cubes_list[3].coord('longitude').bounds is None:
        number_cubes_list[3].coord('longitude').guess_bounds()
    if target_cor_sol_cube.coord('latitude').bounds is None:
        target_cor_sol_cube.coord('latitude').guess_bounds()
    if target_cor_sol_cube.coord('longitude').bounds is None:
        target_cor_sol_cube.coord('longitude').guess_bounds()
    number_cubes_list[3]= number_cubes_list[3].regrid(target_cor_sol_cube, iris.analysis.AreaWeighted())
    ## AIT INS
    target_ait_ins_cube=iris.load(ukl.Obtain_name(target_cube_path,'ait_ins'))
    if isinstance(target_ait_ins_cube, iris.cube.CubeList):
        target_ait_ins_cube=target_ait_ins_cube[0]
    if number_cubes_list[4].coord('latitude').bounds is None:
        number_cubes_list[4].coord('latitude').guess_bounds()
    if number_cubes_list[4].coord('longitude').bounds is None:
        number_cubes_list[4].coord('longitude').guess_bounds()
    if target_ait_ins_cube.coord('latitude').bounds is None:
        target_ait_ins_cube.coord('latitude').guess_bounds()
    if target_ait_ins_cube.coord('longitude').bounds is None:
        target_ait_ins_cube.coord('longitude').guess_bounds()
    number_cubes_list[4]= number_cubes_list[4].regrid(target_ait_ins_cube, iris.analysis.AreaWeighted())
    for cube in number_cubes_list:
        # line below gets the mode name as a string
        label = ukl.get_label(mode_names,cube) # DG - uses ukl rather than [mode for mode in mode_names if "_"+mode in cube.long_name][0]
        number_conc = particle_density_of_air * cube
        number_conc.long_name = "number_concentration_of_{}_mode_aerosol".format(label)
        number_conc.convert_units('cm-3')
        number_conc_cubes[label] = number_conc
    return(number_conc_cubes)
