'''
Functions to extract latitudes and longitudes from a cube
and return the index of closest pair for given values based on observation location
May return full list of latitudes and longitdues
May include altitudes
Full N96 lat_list and lon_list can be retrieved
Regridding from any resolution to N96 available
'''

import iris
import iris.coord_categorisation as cat ## for allocating year and month to cube
import iris.coord_systems as cs
from iris.analysis import AreaWeighted
from copy import deepcopy
import numpy as np
from netCDF4 import Dataset as nd 
from IPython import embed
import os

import sys
from pathlib import Path


## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))




# return closest latitude, longitude and associated indices
def get_lat_lon_and_indices(cube,lat,lon):
    lat_lon_cube= deepcopy(cube) ## iris function
    if not lat_lon_cube.coord('latitude').has_bounds(): ## check if bounds missing
        lat_lon_cube.coord('latitude').guess_bounds()
    if not lat_lon_cube.coord('longitude').has_bounds(): ## check if bounds missing
        lat_lon_cube.coord('longitude').guess_bounds()
    lats = np.unique(lat_lon_cube.coord('latitude').bounds.flatten()) # see https://ncas-cms.github.io/cf-python/3.0.3/method/cf.Bounds.flatten.html -- numpy function
    lons = np.unique(lat_lon_cube.coord('longitude').bounds.flatten()) # which reduces dimensionality of cube bounds, so they are provided as array of unique values, rather than pairs w/ overlap
    lat_diff_array= np.absolute(np.array(lats)-lat)
    ilat= lat_diff_array.argmin()
    lon_diff_array= np.absolute(np.array(lons)-lon)
    ilon= lon_diff_array.argmin()
    if int(ilon)==int(len(lons)-1): ## -1 b/c there are more longitude values than girdboxes due to 0,360 overlap    if int(ilon)==int(len(lons)):
        ilon=0
    del(lat_lon_cube)
    return(lats,lons,ilat,ilon)


# only indices returned
def get_lat_lon_indices_only(cube,lat,lon):
    lat_lon_cube= deepcopy(cube) ## iris function
    if not lat_lon_cube.coord('latitude').has_bounds(): ## check if bounds missing
        lat_lon_cube.coord('latitude').guess_bounds()
    if not lat_lon_cube.coord('longitude').has_bounds(): ## check if bounds missing
        lat_lon_cube.coord('longitude').guess_bounds()
    lats = np.unique(lat_lon_cube.coord('latitude').bounds.flatten()) # see https://ncas-cms.github.io/cf-python/3.0.3/method/cf.Bounds.flatten.html -- numpy function
    lons = np.unique(lat_lon_cube.coord('longitude').bounds.flatten()) # which reduces dimensionality of cube bounds, so they are provided as array of unique values, rather than pairs w/ overlap
    lat_diff_array= np.absolute(np.array(lats)-lat)
    ilat= lat_diff_array.argmin()
    lon_diff_array= np.absolute(np.array(lons)-lon)
    ilon= lon_diff_array.argmin()
    if int(ilon)==int(len(lons)-1): ## -1 b/c there are more longitude values than girdboxes due to 0,360 overlap
        ilon=0
    del(lat_lon_cube)
    return(ilat,ilon)


# alternative where cube has altitudes that need to be returned
def get_lat_lon_and_model_level_for_altitude(cube,lat,lon,altitude,surface_altitude):
    lat_lon_cube=deepcopy(cube)
    if not lat_lon_cube.coord('altitude').has_bounds():
        lat_lon_cube.coord('altitude').guess_bounds()
    if not lat_lon_cube.coord('latitude').has_bounds():
        lat_lon_cube.coord('latitude').guess_bounds()
    if not lat_lon_cube.coord('longitude').has_bounds(): ## check if bounds missing
        lat_lon_cube.coord('longitude').guess_bounds()
    lats = np.unique(lat_lon_cube.coord('latitude').bounds.flatten()) # see https://ncas-cms.github.io/cf-python/3.0.3/method/cf.Bounds.flatten.html -- numpy function
    lons = np.unique(lat_lon_cube.coord('longitude').bounds.flatten()) # which reduces dimensionality of cube bounds, so they are provided as array of unique values, rather than pairs w/ overlap
    lat_diff_array= np.absolute(np.array(lats)-lat)
    ilat= lat_diff_array.argmin()
    lon_diff_array= np.absolute(np.array(lons)-lon)
    ilon= lon_diff_array.argmin()
    if int(ilon)==int(len(lons)-1): ## -1 b/c there are more longitude values than girdboxes due to 0,360 overlap
        ilon=0
    altitudes= lat_lon_cube.coord('altitude')
    model_altitude_edges= np.unique(altitudes[:,ilat,ilon].bounds.flatten()).data
    model_altitudes= model_altitude_edges[0:-1] + np.ediff1d(model_altitude_edges/2)
    model_altitudes_sea_level_adjusted = model_altitudes - surface_altitude[ilat,ilon]
    altitude_diff_vector= np.absolute(model_altitudes_sea_level_adjusted - altitude)
    ilev = altitude_diff_vector.argmin()
    altitude= model_altitudes[ilev]
    del(lat_lon_cube)
    return(ilat,ilon,ilev,altitude)


# return full list of latitudes and longitudes from example cube
def example_N96_lat_lon(N96_file):
    if not os.path.exists(N96_file):
        print('Supplied file: '+N96_file+' does not exists. Using :'+'aerosol_evaluation_toolkit/utilities/N96_orography.nc'+' instead')
        N96_file='aerosol_evaluation_toolkit/utilities/N96_orography.nc' ## mistake w/ Netherlands!
    N96_dataframe=nd(N96_file,'r',format='NETCDF4')
    latitudes=N96_dataframe['latitude'][:]
    longitudes=N96_dataframe['longitude'][:]
    return(latitudes,longitudes)


