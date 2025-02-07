'''
Functions to determine land or not using cartopy
'''

import cartopy.io.shapereader as shapereader
import shapely.geometry as sgeom
from shapely.ops import unary_union
from shapely.prepared import prep

land_shape_filename = shapereader.natural_earth(resolution='50m',category='physical', name='land')

land_geometry = unary_union(list(shapereader.Reader(land_shape_filename).geometries()))
land = prep(land_geometry)

def is_land(x, y):
    return land.contains(sgeom.Point(x, y))
