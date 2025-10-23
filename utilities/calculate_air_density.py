'''
Functions to calculate and return 3D cube of air densities, with possible regridding

Based on atmospheric constants, air pressure and potential temperature, used to convert number mixing ratios to number concentrations
Method follows Anthony Jones's (AJ) code that uses specific humidity. Variation around 3% from method using reference pressure of 1k and R_specific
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
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl  ## UKCA_Library within github_root_path.aerosol_evaluation_toolkit.UKCA_postproc

R_specific=iris.coords.AuxCoord(287.058,long_name='R_specific',units='J-kilogram^-1-kelvin^-1') #J/(kg K)
molar_mass_air=iris.coords.AuxCoord(2.8991e-2,long_name='Molar mass of air',units='kilogram-mole^-1') #J/(kg K)
avogadro_number=iris.coords.AuxCoord(6.022e23,long_name='Avogadros number - particles per mol',units='mole^-1') #J/(kg K)


def air_pressure_data_function(p_data):
    return np.power(p_data,0.288).astype(np.float64)

def air_pressure_unit_function(p_cube):
    return p_cube.units

def air_pressure_cube_root_data_function(p_data):
    return np.power(p_data,1/3).astype(np.float64)

def air_pressure_cube_root_unit_function(p_cube):
    return p_cube.units

## Iris functions that retain cube functionality, without accessing cube data iris.analysis.math.IFunc
air_pressure_function = IFunc(air_pressure_data_function, air_pressure_unit_function) # iris.analysis.math.IFunc applies both functions (defined above) in series
air_pressure_cube_root_function = IFunc(air_pressure_cube_root_data_function, air_pressure_cube_root_unit_function) # iris.analysis.IFunc to apply both functions (defined above) in series

def calc_air_density_cube(filepath):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # Load data
    potential_temperature = iris.load(ukl.Obtain_name(filepath,'m01s00i004')) #Finds filenames that contain the given string within the filepath folder.
    if isinstance(potential_temperature, iris.cube.CubeList) and potential_temperature:
        potential_temperature= potential_temperature[0]
    else:
        raise ValueError("No cubes found for m01s00i004, potential temperature in: "+filepath)
    air_pressure = iris.load(ukl.Obtain_name(filepath,'m01s00i408'))
    if isinstance(air_pressure, iris.cube.CubeList):
        air_pressure=air_pressure[0]
    specific_humidity=iris.load(ukl.Obtain_name(filepath,'m01s00i010'))
    if isinstance(specific_humidity, iris.cube.CubeList):
        specific_humidity=specific_humidity[0]
    # Convert specific humidity to mixing ratio x=(q/1-q)
    x1=subtract(specific_humidity,1.,in_place=False) ## iris.analysis.subtract, hence in_place has meaning
    x2=multiply(x1,-1.,in_place=False)
    x=divide(specific_humidity,x2,in_place=False)
    # Calculate factor for humidity correction
    spfac1=divide(x,0.622,in_place=False)
    spfac=add(spfac1,1.,in_place=False)
    # Calculate the temperature
    tmp1=air_pressure_function(air_pressure, new_name=air_pressure.standard_name)
    tmp2=divide(tmp1,(1.e5)**0.288,in_place=False)
    temp=multiply(potential_temperature,tmp2,in_place=False)
    # Calculate the moist density
    wdens1=multiply(temp,287.05,in_place=False) ## Our R_d
    wdens=divide(air_pressure,wdens1,in_place=False)
    # Calculate dry density
    air_density=divide(wdens,spfac,in_place=False)
    air_density.units='kg m-3'
    air_density.standard_name='air_density'
    particle_density_of_air = (air_density/molar_mass_air)*avogadro_number
    particle_density_of_air.rename('particle_density_of_air')
    return(air_density,particle_density_of_air)


def calc_air_density_cube_regrid(filepath,target_cube_path):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=UserWarning, message="Saving to netcdf with legacy-style attribute handling for backwards compatibility")
    warnings.filterwarnings("ignore", category=IrisUserWarning, message=r".*HybridHeightFactory.*")
    warnings.filterwarnings("ignore", category=IrisVagueMetadataWarning)
    # Load data
    potential_temperature = iris.load(ukl.Obtain_name(filepath,'m01s00i004')) #Finds filenames that contain the given string within the filepath folder.
    if isinstance(potential_temperature, iris.cube.CubeList):
        potential_temperature= potential_temperature[0]
    air_pressure = iris.load(ukl.Obtain_name(filepath,'m01s00i408'))
    if isinstance(air_pressure, iris.cube.CubeList):
        air_pressure=air_pressure[0]
    specific_humidity=iris.load(ukl.Obtain_name(filepath,'m01s00i010'))
    if isinstance(specific_humidity, iris.cube.CubeList):
        specific_humidity=specific_humidity[0]
    ## target cubes
    target_potential_temperature=iris.load(ukl.Obtain_name(target_cube_path,'potential_temperature_N96'))
    if isinstance(target_potential_temperature, iris.cube.CubeList):
        target_potential_temperature=target_potential_temperature[0]
    target_air_pressure=iris.load(ukl.Obtain_name(target_cube_path,'air_pressure_N96'))
    if isinstance(target_air_pressure, iris.cube.CubeList):
        target_air_pressure=target_air_pressure[0]
    target_specific_humidity=iris.load(ukl.Obtain_name(target_cube_path,'specific_humidity_N96'))
    if isinstance(target_specific_humidity, iris.cube.CubeList):
        target_specific_humidity=target_specific_humidity[0]
    ## Regrid all cubes to target cube resolution
    ## a) potential_temperature
    if target_potential_temperature.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
        target_potential_temperature.coord('latitude').guess_bounds()
    if target_potential_temperature.coord('longitude').bounds is None:
        target_potential_temperature.coord('longitude').guess_bounds()
    if potential_temperature.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
        potential_temperature.coord('latitude').guess_bounds()
    if potential_temperature.coord('longitude').bounds is None:
        potential_temperature.coord('longitude').guess_bounds()
    potential_temperature= potential_temperature.regrid(target_potential_temperature, iris.analysis.AreaWeighted())
    ## b) air_pressure ## HERE HERE
    if target_air_pressure.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
        target_air_pressure.coord('latitude').guess_bounds()
    if target_air_pressure.coord('longitude').bounds is None:
        target_air_pressure.coord('longitude').guess_bounds()
    if air_pressure.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
        air_pressure.coord('latitude').guess_bounds()
    if air_pressure.coord('longitude').bounds is None:
        air_pressure.coord('longitude').guess_bounds()
    air_pressure= air_pressure.regrid(target_air_pressure, iris.analysis.AreaWeighted())
    ## c) specific_humidity
    if target_specific_humidity.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
        target_specific_humidity.coord('latitude').guess_bounds()
    if target_specific_humidity.coord('longitude').bounds is None:
        target_specific_humidity.coord('longitude').guess_bounds()
    if specific_humidity.coord('latitude').bounds is None: ## all bounds must exist for regridding to target grid
        specific_humidity.coord('latitude').guess_bounds()
    if specific_humidity.coord('longitude').bounds is None:
        specific_humidity.coord('longitude').guess_bounds()
    specific_humidity= specific_humidity.regrid(target_specific_humidity, iris.analysis.AreaWeighted())
    # Convert specific humidity to mixing ratio x=(q/1-q)
    x1=subtract(specific_humidity,1.,in_place=False) ## iris.analysis.subtract, hence in_place has meaning
    x2=multiply(x1,-1.,in_place=False)
    x=divide(specific_humidity,x2,in_place=False)
    # Calculate factor for humidity correction
    spfac1=divide(x,0.622,in_place=False)
    spfac=add(spfac1,1.,in_place=False)
    # Calculate the temperature
    tmp1=air_pressure_function(air_pressure, new_name=air_pressure.standard_name)
    tmp2=divide(tmp1,(1.e5)**0.288,in_place=False)
    temp=multiply(potential_temperature,tmp2,in_place=False)
    # Calculate the moist density
    wdens1=multiply(temp,287.05,in_place=False) ## Our R_d
    wdens=divide(air_pressure,wdens1,in_place=False)
    # Calculate dry density
    air_density=divide(wdens,spfac,in_place=False)
    air_density.units='kg m-3'
    air_density.standard_name='air_density'
    particle_density_of_air = (air_density/molar_mass_air)*avogadro_number
    particle_density_of_air.rename('particle_density_of_air')
    return(air_density,particle_density_of_air)
