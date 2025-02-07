'''
Functions to allocate regional indices based on lat/lon criteria of interest
More options may be added depending on user feedback
'''

import numpy as np
from netCDF4 import Dataset as nd
from IPython import embed
import sys
from pathlib import Path

## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## found directory that is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))
        break

import aerosol_evaluation_toolkit.utilities.is_land_cartopy as is_land ## determine if land or not using cartopy


########################################
## Function to distinguish between specified
## observation locations using distinct markers
########################################

def get_marker_index(lat,lon,ilat,ilon):
    marker_index=11 ## Remote island is default (e.g. Hawaii)
    if np.logical_and((lat<78.751),(lat>78.749)): # Zeppelin station on Svalbard        
        if np.logical_and((lon>11.249),(lon<11.251)):
            marker_index=12  
    if marker_index!=12: #If not set for Zeppelin        
        if (lat>=60.0): #Arctic
            marker_index=0
    if (lat<=-60.0): ## Antarctica
        if is_land.is_land(lon,lat): 
            marker_index=1
    if (lat<=-60.0): ## Southern Ocean
        if not is_land.is_land(lon,lat):
            marker_index=2
    if np.logical_and((lat>0.),(lat<60.)):
        if (lon>350.): ## Europe part 1/3,  need another option for lon > 0
            if is_land.is_land(lon,lat):
                marker_index=3
    if np.logical_and((lat>0.),(lat<60.)):
        if (lon<62.): ## Europe part 2/3 -- includes some Russia, middle East for ease
            if is_land.is_land(lon,lat):
                marker_index=3
    if np.logical_and((lat>18.),(lat<49.)):
        if np.logical_or((lon>354.5),np.logical_and((lon>0.),(lon<56))): ## Europe part 3/3 - marine regions (mediteranean and other inland seas)
            marker_index=3
    if np.logical_and((lat>10.),(lat<60.)): ## NAmerica
        if np.logical_and((lon>220.),(lon<310.)):
            if is_land.is_land(lon,lat):
                marker_index=4
    if np.logical_and((lat>-60.),(lat<10.)): ## South America
        if np.logical_and((lon>277.),(lon<328.)):
            if is_land.is_land(lon,lat):
                marker_index=5
    if np.logical_and((lat<0.),(lat>-40.)): ## Africa part 1/2
        if (lon>340.):
            if is_land.is_land(lon,lat):
                marker_index=6
    if np.logical_and((lat<0.),(lat>-40.)): ## Africa part 2/2
        if np.logical_and((lon>0.),(lon<62.)):
            if is_land.is_land(lon,lat):
                marker_index=6
    if np.logical_and((lat<60.),(lat>-60.)): ## Australasia
        if np.logical_and((lon>62.0),(lon<191.)):
            if is_land.is_land(lon,lat):
                marker_index=7
    if np.logical_and((lat<60.),(lat>-60.)): # Atlantic Ocean part 1/3
        if np.logical_and((lon>277),(lat>10.)): ## 277 for North Hemisphere is near Guatalmal/Nicaragua Eastern border,[[[ but 293 for S Hemisphere
            if not is_land.is_land(lon,lat):
                marker_index=8
    if np.logical_and((lat<60.),(lat>-60.)): # Atlantic Ocean part 2/3
        if (lon<22.):
            if not is_land.is_land(lon,lat):
                marker_index=8
    if np.logical_and((lat<60.),(lat>-60.)): # Atlantic Ocean part 3/3
        if np.logical_and((lon>292),(lat<10.)): ## 292 within Drake Passage
            if not is_land.is_land(lon,lat):
                marker_index=8
    if np.logical_and((lat<30.),(lat>-60.)): # Indian Ocean
        if np.logical_and((lon>22.),(lon<129.)):
            if not is_land.is_land(lon,lat):
                marker_index=9
    if np.logical_and((lat<60.),(lat>-60.)): # Pacific Ocean - general
        if np.logical_and((lon>129.),(lon<283.)):
            if not is_land.is_land(lon,lat):
                marker_index=10
    if np.logical_and((lat<60.),(lat>-60.)): # Pacific Ocean  - special case near Chilean coast
        if np.logical_and((lon>277),(lat<10.)): ## opposite of Atlantic Ocean case
            if not is_land.is_land(lon,lat):
                marker_index=10
    if np.logical_and((lat>0.),(lat<54.)): ## SPECIAL CASE NETHERLANDS WHERE OROGRAPHY == 0 OVER LAND so land fracion ==0
        if np.logical_and((lon>4.),(lon<10.)): ## no test for land_flag == 1
                marker_index=3
    if np.logical_and((lat>0.),(lat<52.)): ## SPECIAL CASE NETHERLANDS WHERE OROGRAPHY == 0 OVER LAND
        if np.logical_and((lon>4.),(lon<10.)): ## no test for land_flag == 1
                marker_index=3             
    return(marker_index)
