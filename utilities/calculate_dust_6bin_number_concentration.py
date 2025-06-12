'''
Function to calculate and return the 3D cube of dust bin number concentrations (cm-3)
based on bin MMRs, density, volume fraction and equations 16, 17 of AJones (AJ) document 'Dust_CLASSIC_into_modes.doc'
and bin bounds as used in CLASSIC (summarised in Table 3 of the .doc)
Assumes 6 bin CLASSIC dust scheme used
'''

import iris
import sys
from iris.analysis.maths import exponentiate, multiply, add, divide, IFunc, subtract
import numpy as np
from pathlib import Path
import warnings ## to suppress specific, excessive runtime warnings
from iris.warnings import IrisUserWarning
from iris.warnings import IrisVagueMetadataWarning


## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## found directory that is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA_Library within github_root_path.aerosol_evaluation_toolkit.UKCA_postproc


def calc_Ci_term(bin_min,bin_max,mass_conc_cube): ## AJ .doc Eq. 16
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    dust_density = {
        'dust': iris.coords.AuxCoord(2650,units='kg m-3')
        }
    D_ratio= bin_max/bin_min
    D_ratio_log= np.log10(D_ratio)
    density_by_D_ratio_log= dust_density['dust']*D_ratio_log
    Ci_cube= divide(mass_conc_cube,density_by_D_ratio_log)
    return(Ci_cube)

def calc_dust_bin_N(Ci_cube,inverted_bin_diam_diff): ## AJ .doc Eq. 17
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    ci_multiplier= 6/np.pi/3/np.log(10)
    n_bin_cube=Ci_cube*ci_multiplier*inverted_bin_diam_diff
    n_bin_cube.convert_units('cm-3')
    return(n_bin_cube)


def calculate_dust_6bin_N_conc(filepath_month,air_density):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    dust_mmr_stashcodes = {
        'division_1_dry_aerosol_in_air': 'm01s00i431', 'division_2_dry_aerosol_in_air': 'm01s00i432', 'division_3_dry_aerosol_in_air': 'm01s00i433', 'division_4_dry_aerosol_in_air': 'm01s00i434', 'division_5_dry_aerosol_in_air': 'm01s00i435', 'division_6_dry_aerosol_in_air': 'm01s00i436'} ## dictionary
    dust_mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in dust_mmr_stashcodes.values()])
    dust_bin_labels= dust_mmr_stashcodes.keys() ## descriptors e.g. 'division_1_dry_aerosol_in_air'
    print("\nConverting from dust mass mixing ratio to dust mass concentration")
    dust_mass_conc_cubes = {}
    for cube in dust_mmr_cubes_list:
        # label = [bin_index for bin_index in dust_bin_labels if "_"+bin_index in cube.long_name][0] ## DG
        label = ukl.get_label(dust_bin_labels,cube)  ## DG
        mcon = cube * air_density # 3D data
        mcon.long_name = "mass_concentration_of_{}".format(label)
        mcon.convert_units('ug.m-3')
        dust_mass_conc_cubes[label] = mcon
    ##############################################################################################################
    ## Calculate bin number concentrations using of AJ method described in Eq. 16 and 17 and Table 3 of 'Dust_CLASSIC_into_modes.doc'
    ##############################################################################################################
    bin_lower_bounds=[0.0632456,0.2,0.632456,2,6.32456,20] ##  (um)
    bin_upper_bounds=[0.2,0.632456,2,6.32456,20,63.2456]
    # Eq. 16
    bin_1_Ci=calc_Ci_term(bin_lower_bounds[0],bin_upper_bounds[0],dust_mass_conc_cubes['division_1_dry_aerosol_in_air'])
    bin_2_Ci=calc_Ci_term(bin_lower_bounds[1],bin_upper_bounds[1],dust_mass_conc_cubes['division_2_dry_aerosol_in_air'])
    bin_3_Ci=calc_Ci_term(bin_lower_bounds[2],bin_upper_bounds[2],dust_mass_conc_cubes['division_3_dry_aerosol_in_air'])
    bin_4_Ci=calc_Ci_term(bin_lower_bounds[3],bin_upper_bounds[3],dust_mass_conc_cubes['division_4_dry_aerosol_in_air'])
    bin_5_Ci=calc_Ci_term(bin_lower_bounds[4],bin_upper_bounds[4],dust_mass_conc_cubes['division_5_dry_aerosol_in_air'])
    bin_6_Ci=calc_Ci_term(bin_lower_bounds[5],bin_upper_bounds[5],dust_mass_conc_cubes['division_6_dry_aerosol_in_air'])
    ## Auxilliary coordinates requires for tracking units in iris
    inverted_bin_lower_bounds_cubed=[1/(pow(bin_lower_bounds[0],3)),1/(pow(bin_lower_bounds[1],3)),1/(pow(bin_lower_bounds[2],3)),1/(pow(bin_lower_bounds[3],3)),1/(pow(bin_lower_bounds[4],3)),1/(pow(bin_lower_bounds[5],3))]
    inverted_bin_upper_bounds_cubed=[1/(pow(bin_upper_bounds[0],3)),1/(pow(bin_upper_bounds[1],3)),1/(pow(bin_upper_bounds[2],3)),1/(pow(bin_upper_bounds[3],3)),1/(pow(bin_upper_bounds[4],3)),1/(pow(bin_upper_bounds[5],3))]
    invert_bin_D_cubed_diff_1=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[0] - inverted_bin_upper_bounds_cubed[0]),long_name='inverted_dust_bin_1_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_2=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[1] - inverted_bin_upper_bounds_cubed[1]),long_name='inverted_dust_bin_2_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_3=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[2] - inverted_bin_upper_bounds_cubed[2]),long_name='inverted_dust_bin_3_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_4=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[3] - inverted_bin_upper_bounds_cubed[3]),long_name='inverted_dust_bin_4_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_5=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[4] - inverted_bin_upper_bounds_cubed[4]),long_name='inverted_dust_bin_5_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_6=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[5] - inverted_bin_upper_bounds_cubed[5]),long_name='inverted_dust_bin_6_diameter_cubed_difference',units='um-3')
    # Eq. 17 from .doc
    N_bin_1= calc_dust_bin_N(bin_1_Ci,invert_bin_D_cubed_diff_1)
    N_bin_2= calc_dust_bin_N(bin_2_Ci,invert_bin_D_cubed_diff_2)
    N_bin_3= calc_dust_bin_N(bin_3_Ci,invert_bin_D_cubed_diff_3)
    N_bin_4= calc_dust_bin_N(bin_4_Ci,invert_bin_D_cubed_diff_4)
    N_bin_5= calc_dust_bin_N(bin_5_Ci,invert_bin_D_cubed_diff_5)
    N_bin_6= calc_dust_bin_N(bin_6_Ci,invert_bin_D_cubed_diff_6)
    dust_N_total = N_bin_1+N_bin_2+N_bin_3+N_bin_4+N_bin_5+N_bin_6
    dust_N_total.rename('number_concentration_dust_particles')
    return(N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,dust_N_total)



def regrid_division_cube(division_cube,target_cube):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    if division_cube.coord('latitude').bounds is None:
        division_cube.coord('latitude').guess_bounds()
    if division_cube.coord('longitude').bounds is None:
        division_cube.coord('longitude').guess_bounds()
    if target_cube.coord('latitude').bounds is None:
        target_cube.coord('latitude').guess_bounds()
    if target_cube.coord('longitude').bounds is None:
        target_cube.coord('longitude').guess_bounds()
    division_cube= division_cube.regrid(target_cube, iris.analysis.AreaWeighted())
    return(division_cube)



def calculate_dust_6bin_N_conc_regrid(filepath_month,air_density,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    dust_mmr_stashcodes = {
        'division_1_dry_aerosol_in_air': 'm01s00i431', 'division_2_dry_aerosol_in_air': 'm01s00i432', 'division_3_dry_aerosol_in_air': 'm01s00i433', 'division_4_dry_aerosol_in_air': 'm01s00i434', 'division_5_dry_aerosol_in_air': 'm01s00i435', 'division_6_dry_aerosol_in_air': 'm01s00i436'} ## dictionary
    dust_mmr_cubes_list = iris.cube.CubeList([iris.load(ukl.Obtain_name(filepath_month,stash))[0] for stash in dust_mmr_stashcodes.values()])
    dust_bin_labels= dust_mmr_stashcodes.keys() ## descriptors e.g. 'division_1_dry_aerosol_in_air'
    ## Regrid all cubes
    ## division_1_dry_aerosol_in_air
    target_div1_cube=iris.load(ukl.Obtain_name(target_cube_path,'division_1_dry_aerosol_in_air'))
    if isinstance(target_div1_cube, iris.cube.CubeList):
        target_div1_cube=target_div1_cube[0]
    dust_mmr_cubes_list[0]= regrid_division_cube(dust_mmr_cubes_list[0],target_div1_cube)
    ## division_2_dry_aerosol_in_air
    target_div2_cube=iris.load(ukl.Obtain_name(target_cube_path,'division_2_dry_aerosol_in_air'))
    if isinstance(target_div2_cube, iris.cube.CubeList):
        target_div2_cube=target_div2_cube[0]
    dust_mmr_cubes_list[1]= regrid_division_cube(dust_mmr_cubes_list[1],target_div2_cube)
    ## division_3_dry_aerosol_in_air
    target_div3_cube=iris.load(ukl.Obtain_name(target_cube_path,'division_3_dry_aerosol_in_air'))
    if isinstance(target_div3_cube, iris.cube.CubeList):
        target_div3_cube=target_div3_cube[0]
    dust_mmr_cubes_list[2]= regrid_division_cube(dust_mmr_cubes_list[2],target_div3_cube)
    ## division_4_dry_aerosol_in_air
    target_div4_cube=iris.load(ukl.Obtain_name(target_cube_path,'division_4_dry_aerosol_in_air'))
    if isinstance(target_div4_cube, iris.cube.CubeList):
        target_div4_cube=target_div4_cube[0]
    dust_mmr_cubes_list[3]= regrid_division_cube(dust_mmr_cubes_list[3],target_div4_cube)
    ## division_5_dry_aerosol_in_air
    target_div5_cube=iris.load(ukl.Obtain_name(target_cube_path,'division_5_dry_aerosol_in_air'))
    if isinstance(target_div5_cube, iris.cube.CubeList):
        target_div5_cube=target_div5_cube[0]
    dust_mmr_cubes_list[4]= regrid_division_cube(dust_mmr_cubes_list[4],target_div5_cube)
    ## division_6_dry_aerosol_in_air
    target_div6_cube=iris.load(ukl.Obtain_name(target_cube_path,'division_6_dry_aerosol_in_air'))
    if isinstance(target_div6_cube, iris.cube.CubeList):
        target_div6_cube=target_div6_cube[0]
    dust_mmr_cubes_list[5]= regrid_division_cube(dust_mmr_cubes_list[5],target_div6_cube)
    print("\nConverting from dust mass mixing ratio to dust mass concentration")
    dust_mass_conc_cubes = {}
    for cube in dust_mmr_cubes_list:
        # label = [bin_index for bin_index in dust_bin_labels if "_"+bin_index in cube.long_name][0] ## DG
        label = ukl.get_label(dust_bin_labels,cube)  ## DG
        mcon = cube * air_density # 3D data
        mcon.long_name = "mass_concentration_of_{}".format(label)
        mcon.convert_units('ug.m-3')
        dust_mass_conc_cubes[label] = mcon
    ##############################################################################################################
    ## Calculate bin number concentrations using of AJ method described in Eq. 16 and 17 and Table 3 of 'Dust_CLASSIC_into_modes.doc'
    ##############################################################################################################
    bin_lower_bounds=[0.0632456,0.2,0.632456,2,6.32456,20] ##  (um)
    bin_upper_bounds=[0.2,0.632456,2,6.32456,20,63.2456]
    # Eq. 16
    bin_1_Ci=calc_Ci_term(bin_lower_bounds[0],bin_upper_bounds[0],dust_mass_conc_cubes['division_1_dry_aerosol_in_air'])
    bin_2_Ci=calc_Ci_term(bin_lower_bounds[1],bin_upper_bounds[1],dust_mass_conc_cubes['division_2_dry_aerosol_in_air'])
    bin_3_Ci=calc_Ci_term(bin_lower_bounds[2],bin_upper_bounds[2],dust_mass_conc_cubes['division_3_dry_aerosol_in_air'])
    bin_4_Ci=calc_Ci_term(bin_lower_bounds[3],bin_upper_bounds[3],dust_mass_conc_cubes['division_4_dry_aerosol_in_air'])
    bin_5_Ci=calc_Ci_term(bin_lower_bounds[4],bin_upper_bounds[4],dust_mass_conc_cubes['division_5_dry_aerosol_in_air'])
    bin_6_Ci=calc_Ci_term(bin_lower_bounds[5],bin_upper_bounds[5],dust_mass_conc_cubes['division_6_dry_aerosol_in_air'])
    ## Auxilliary coordinates requires for tracking units in iris
    inverted_bin_lower_bounds_cubed=[1/(pow(bin_lower_bounds[0],3)),1/(pow(bin_lower_bounds[1],3)),1/(pow(bin_lower_bounds[2],3)),1/(pow(bin_lower_bounds[3],3)),1/(pow(bin_lower_bounds[4],3)),1/(pow(bin_lower_bounds[5],3))]
    inverted_bin_upper_bounds_cubed=[1/(pow(bin_upper_bounds[0],3)),1/(pow(bin_upper_bounds[1],3)),1/(pow(bin_upper_bounds[2],3)),1/(pow(bin_upper_bounds[3],3)),1/(pow(bin_upper_bounds[4],3)),1/(pow(bin_upper_bounds[5],3))]
    invert_bin_D_cubed_diff_1=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[0] - inverted_bin_upper_bounds_cubed[0]),long_name='inverted_dust_bin_1_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_2=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[1] - inverted_bin_upper_bounds_cubed[1]),long_name='inverted_dust_bin_2_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_3=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[2] - inverted_bin_upper_bounds_cubed[2]),long_name='inverted_dust_bin_3_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_4=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[3] - inverted_bin_upper_bounds_cubed[3]),long_name='inverted_dust_bin_4_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_5=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[4] - inverted_bin_upper_bounds_cubed[4]),long_name='inverted_dust_bin_5_diameter_cubed_difference',units='um-3')
    invert_bin_D_cubed_diff_6=iris.coords.AuxCoord((inverted_bin_lower_bounds_cubed[5] - inverted_bin_upper_bounds_cubed[5]),long_name='inverted_dust_bin_6_diameter_cubed_difference',units='um-3')
    # Eq. 17 from .doc
    N_bin_1= calc_dust_bin_N(bin_1_Ci,invert_bin_D_cubed_diff_1)
    N_bin_2= calc_dust_bin_N(bin_2_Ci,invert_bin_D_cubed_diff_2)
    N_bin_3= calc_dust_bin_N(bin_3_Ci,invert_bin_D_cubed_diff_3)
    N_bin_4= calc_dust_bin_N(bin_4_Ci,invert_bin_D_cubed_diff_4)
    N_bin_5= calc_dust_bin_N(bin_5_Ci,invert_bin_D_cubed_diff_5)
    N_bin_6= calc_dust_bin_N(bin_6_Ci,invert_bin_D_cubed_diff_6)
    dust_N_total = N_bin_1+N_bin_2+N_bin_3+N_bin_4+N_bin_5+N_bin_6
    dust_N_total.rename('number_concentration_dust_particles')
    return(N_bin_1,N_bin_2,N_bin_3,N_bin_4,N_bin_5,N_bin_6,dust_N_total)








