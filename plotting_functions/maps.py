'''
Set of functions to plot global maps
Either 1x1, 1x2, 2x2 (with difference and ratio)
and polar orientation maps
Currently using 3x2 figures (model data overlaid with obs / bias / difference / ratio)
'''

import numpy as np
import iris
import matplotlib as mp
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from copy import deepcopy
from iris import coord_categorisation
import cartopy.crs as ccrs ## maps relying on np
from iris import coord_categorisation ## essential for polar plots
import matplotlib.lines as mlines ## for adding bespoke markers to legends
import matplotlib.gridspec as gridspec
from IPython import embed
from iris.exceptions import CoordinateNotFoundError



## function to align plotting features. Cube data organisation does not match matplotlib function assumptions
def reverse_lat_lon_shift(var_array):
    lat_lon_cube=deepcopy(var_array) # cube must have latitude and longitude specified, otherwise distinct treatment with assumptions about array shape
    if 'latitude' in var_array.coords():
        ## guess bounds then flatten - unless they exist already
        lat_lon_cube.coord('latitude').guess_bounds()
        lat_lon_cube.coord('longitude').guess_bounds()
        lats = np.unique(lat_lon_cube.coord('latitude').bounds.flatten()) # see https://ncas-cms.github.io/cf-python/3.0.3/method/cf.Bounds.flatten.html -- numpy function
        lons = np.unique(lat_lon_cube.coord('longitude').bounds.flatten()) # which reduces dimensionality of cube bounds, so they are provided as array of unique values, rather than pairs w/ overlap
        ## these values are bounded, so have to subtract 1 for unique lat/lon values in original arrays
        nlat=lats.shape[0]-1
        nlon=lons.shape[0]-1
        half_lon= int(nlon/2)
        lat_flip_array=np.zeros((nlat,nlon))
        for ilon in np.arange(nlon):
            lat_flip_array[:,ilon]=np.flip(lat_lon_cube.data[:,ilon])
        lon_shift_array=np.zeros((nlat,nlon))
        lon_shift_array[:,0:half_lon]=lat_flip_array[:,half_lon:]
        lon_shift_array[:,half_lon:]=lat_flip_array[:,0:half_lon]
    else:
        nlat=var_array.data.shape[0]
        nlon=var_array.data.shape[1]
        half_lon= int(nlon/2)
        lat_flip_array=np.zeros((nlat,nlon))
        for ilon in np.arange(nlon):
            lat_flip_array[:,ilon]=np.flip(var_array.data[:,ilon])
        lon_shift_array=np.zeros((nlat,nlon))
        lon_shift_array[:,0:half_lon]=lat_flip_array[:,half_lon:]
        lon_shift_array[:,half_lon:]=lat_flip_array[:,0:half_lon]
    return(lon_shift_array)



def reverse_lat_lon_shift_w_o_bounds(var_array):
    nlat=var_array.data.shape[0]
    nlon=var_array.data.shape[1]
    half_lon= int(nlon/2)
    lat_flip_array=np.zeros((nlat,nlon))
    for ilon in np.arange(nlon):
        lat_flip_array[:,ilon]=np.flip(var_array.data[:,ilon])
    lon_shift_array=np.zeros((nlat,nlon))
    lon_shift_array[:,0:half_lon]=lat_flip_array[:,half_lon:]
    lon_shift_array[:,half_lon:]=lat_flip_array[:,0:half_lon]
    return(lon_shift_array)



def latflip_lonshift_2d(arr):
    # Flip latitude (vertical) then roll longitudes by half the size
    arr2=np.flipud(arr)
    nx=arr2.shape[1]
    return np.roll(arr2,shift=nx//2,axis=1)


## Multiple possible naming conventions for latitude/longitude, particularly with LFRic
def coordinate_or_axis_check(cube, std_name, axis_letter, fallbacks=()):
    # Try standard_name first
    coords = cube.coords(standard_name=std_name)
    if coords:
        return coords[0]
    # Then try axis (X/Y)
    try:
        return cube.coord(axis=axis_letter)
    except Exception:
        pass
    # Then common aliases
    for name in fallbacks:
        try:
            return cube.coord(name)
        except Exception:
            continue
    return None



def coordinate_points(c):
    return c.points if getattr(c, "points", None) is not None else c.bounds.mean(-1)


## Extract numeric coordinate values from iris coordinate
def points_or_midpoints(coord):
    pts = getattr(coord, "points", None)
    if pts is None and coord.has_bounds():
        return coord.bounds.mean(-1)
    return pts


def reduce_to_2d(cube_in):
    """Return a 2‑D iris cube by collapsing any extra dimensions via mean."""
    cube = iris.util.squeeze(cube_in)
    # Collapse leading dimensions until only 2 remain
    while cube.ndim > 2:
        # Collapse the first dimension coordinate
        # (safe: dim_coords always reflect leading axes in Iris)
        coord0 = cube.dim_coords[0]
        cube = cube.collapsed(coord0, iris.analysis.MEAN)
        cube = iris.util.squeeze(cube)
    if cube.ndim != 2:
        # If we fell to 1-D (e.g. degenerate case), try to expand with a dummy axis,
        # but it's more honest to fail here to catch mis-shaped inputs.
        raise ValueError(f"Expected 2‑D cube after collapsing, got shape {cube.shape}")
    return cube


def to_2d_data(cube):
    """
    Return a 2‑D numpy array by averaging over ALL leading axes,
    leaving only the final two (Y, X). This avoids reliance on cube coords.
    """
    arr = np.asanyarray(cube.data)
    if arr.ndim < 2:
        raise ValueError(f"Cannot plot array with ndim={arr.ndim}. Need at least 2D.")
    if arr.ndim > 2:
        axes_to_mean = tuple(range(arr.ndim - 2))  # mean over leading axes
        arr = arr.mean(axis=axes_to_mean)
    # Now arr should be (Y, X)
    return arr


def first_slice_to_2d(cube):
        arr=np.asanyarray(cube.data)
        if arr.ndim<2:
            raise ValueError(f"Cannot plot array with ndim={arr.ndim}; need at least 2D.")
        if arr.ndim>2:
            # Take the first element along all leading axes,keep last two intact
            idx=(0,)* (arr.ndim-2)+(slice(None),slice(None))
            arr=arr[idx]
        return arr



## Ensure lat lon arrays are correctly shaped for mapping
def coerce_latlon_to_data_shape(data, lat, lon):
    """Return lat, lon arrays that match data.shape (Y,X).
    Accepts: 
      - 2‑D lat/lon already matching data.shape, or
      - 1‑D lat and 1‑D lon, which we meshgrid to (Y,X)."""
    data_shape = data.shape[-2:]
    lat = np.asarray(lat); lon = np.asarray(lon)
    # Case A: 2D lat/lon
    if lat.ndim == 2 and lon.ndim == 2:
        if lat.shape == data_shape and lon.shape == data_shape:
            return lat, lon
    # Case B: 1D lat & 1D lon -> meshgrid
    if lat.ndim == 1 and lon.ndim == 1:
        if lat.size == data_shape[0] and lon.size == data_shape[1]:
            # XY indexing ensures shape (Y, X)
            Lon, Lat = np.meshgrid(lon, lat, indexing="xy")
            return Lat, Lon
    raise ValueError(f"Incompatible lat/lon shapes for data {data_shape}: lat {lat.shape}, lon {lon.shape}.")



def plot_1x1_map(cube1, filename, title1, levels_in, cbar_units, l_reverse_lat_lon_shift, l_show, l_save, l_sci_format):
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_a.set_global()
    ax_a.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube1a=reverse_lat_lon_shift(cube1)
        CS_a = ax_a.imshow(cube1a.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_a = ax_a.imshow(cube1.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    ax_a.coastlines()  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    CB_a.ax.set_xlabel(cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()


###################################
## Plot 1x1 map with observational data
## overlaid as points
###################################

def plot_1x1_map_w_obs(cube1, obs_lat, obs_lon, obs_var, filename, title1, levels_in, cbar_units, marker_size, l_reverse_lat_lon_shift, l_show, l_save, l_sci_format):
    '''
    cube1 is an 2D iris cube of a single variable
    obs_lat, obs_lon, obs_var are lists of netCDF4 variables
    filename and title1 are plot features
    levels_in, cbar_units define colorbar
    makrer_size used for observation points
    logicals for a) transforming cube data, b) showing plot to screen, c) saving figure and d) scientific notation
    '''
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.003
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_a.set_global()
    ax_a.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube1a=reverse_lat_lon_shift(cube1)
        CS_a = ax_a.imshow(cube1a.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_a = ax_a.imshow(cube1.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
#    plt.scatter(x=obs_lon, y=obs_lat, s=marker_size, c=obs_var, cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor='k', zorder=10,linewidth=0.05) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
    plt.scatter(x=obs_lon, y=obs_lat, s=marker_size, c=obs_var, cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), edgecolor='k', zorder=10,linewidth=0.5) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    CB_a.ax.set_xlabel(cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()



def plot_1x1_map_w_obs_w_o_bounds(cube1, obs_lat, obs_lon, obs_var, filename, title1, levels_in, cbar_units, marker_size, l_reverse_lat_lon_shift, l_show, l_save, l_sci_format): ## cube does not have explicit lat/lon bounds
    '''
    cube1 is an 2D iris cube of a single variable
    obs_lat, obs_lon, obs_var are lists of netCDF4 variables
    filename and title1 are plot features
    levels_in, cbar_units define colorbar
    makrer_size used for observation points
    logicals for a) transforming cube data, b) showing plot to screen, c) saving figure and d) scientific notation
    '''
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.003
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_a.set_global()
    ax_a.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube1a=reverse_lat_lon_shift_w_o_bounds(cube1)
        CS_a = ax_a.imshow(cube1a.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_a = ax_a.imshow(cube1.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    plt.scatter(x=obs_lon, y=obs_lat, s=marker_size, c=obs_var, cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor='w',zorder=10, linewidth=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    CB_a.ax.set_xlabel(cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()



###############################################################
## Repeat of plot_1x1_w_o_bounds
## but here, include LISTS OF OBSERVATION DATA WITH ADDITIONAL
## COLOR LIST FOR EDGE OF POINTS
###############################################################


def plot_1x1_map_w_obs_w_o_bounds_multi_obs_edges(cube1, obs_lat_list, obs_lon_list, obs_var_list, obs_edge_color_list, legend_text_list, filename, title1, levels_in, cbar_units, marker_size, l_reverse_lat_lon_shift, l_show, l_save, l_sci_format): ## cube does not have explicit lat/lon bounds
    '''
    cube1 is an 2D iris cube of a single variable
    obs_lat, obs_lon, obs_var are lists OF LISTS netCDF4 variables
    filename and title1 are plot features
    levels_in, cbar_units define colorbar
    makrer_size used for observation points
    logicals for a) transforming cube data, b) showing plot to screen, c) saving figure and d) scientific notation
    '''
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.003
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_a.set_global()
    ax_a.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube1a=reverse_lat_lon_shift_w_o_bounds(cube1)
        CS_a = ax_a.imshow(cube1a.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_a = ax_a.imshow(cube1.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    n_edges=len(obs_lon_list)
    ## plot edges distinctly for each set and create legend items that correspond, using legend_text_list
    legend_handle_list=[]
    for iedge in np.arange(n_edges): 
        plt.scatter(x=obs_lon_list[iedge], y=obs_lat_list[iedge], s=marker_size, c=obs_var_list[iedge], cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor=obs_edge_color_list[iedge],zorder=10, linewidth=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
        legend_handle_list.append(mlines.Line2D([],[],marker='',linestyle='-',label=legend_text_list[iedge],color=obs_edge_color_list[iedge],alpha=1.0))
    plt.legend(handles=legend_handle_list,loc='lower left',fontsize=6)
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    CB_a.ax.set_xlabel(cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()


########################################################################
## Repeat of plot_1x1_w_o_bounds_multi_obs_edges
## but here, as well as including lists of observation data w/ additional
## color list for edges, also INCLUDE
## LIST OF DIFFERENCES (W/ LIMITS AND COLORBAR) INSTEAD OF OBS VALUES
## AND INCREASE DOT SIZE SINCE NOTHING TO BE OVERSHADOWED
########################################################################


def plot_1x1_diff_map_w_obs_w_o_bounds_multi_obs_edges(obs_lat_list, obs_lon_list, obs_diff_list, obs_edge_color_list, legend_text_list, filename, title1, levels_in, cbar_units, marker_size, l_show, l_save, l_sci_format): ## cube does not have explicit lat/lon bounds
    '''
    obs_lat, obs_lon, obs_diff are lists OF LISTS netCDF4 variables
    filename and title1 are plot features
    levels_in, cbar_units define colorbar
    makrer_size used for observation points
    logicals for a) showing plot to screen, c) saving figure and d) scientific notation
    '''
    cmap_pos= plt.get_cmap('PRGn_r') # The viridis colormap is recommended as being colorblind friendly, but for differences, need a divergent map
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.03
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    n_edges=len(obs_lon_list)
    ## plot edges distinctly for each set and create legend items that correspond, using legend_text_list
    legend_handle_list=[]
    for iedge in np.arange(n_edges): 
        plt.scatter(x=obs_lon_list[iedge], y=obs_lat_list[iedge], s=marker_size, c=obs_diff_list[iedge], cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor=obs_edge_color_list[iedge],zorder=10, linewidth=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
        legend_handle_list.append(mlines.Line2D([],[],marker='',linestyle='-',label=legend_text_list[iedge],color=obs_edge_color_list[iedge],alpha=1.0))
        plt.scatter([0,0],[-90,90],c='w',transform=ccrs.PlateCarree(),edgecolor='w',alpha=0.0)
        plt.scatter([360,180,181,179],[0,0,0,0],c='w',transform=ccrs.PlateCarree(),edgecolor='w',alpha=0.0)
    plt.legend(handles=legend_handle_list,loc='lower left',fontsize=6)
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    sm = plt.cm.ScalarMappable(cmap=cmap_pos, norm=norm_pos) ## ScalarMappable color set for colorbar (without depending on plotting routine, which is chunked)
    sm.set_array([])
    if l_sci_format:
        CB_a = plt.colorbar(sm, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(sm, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    CB_a.ax.set_xlabel('Model value - observation '+cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1,pad=5)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()


###################################################################
## Repeat of plot_1x1_diff_map_w_o_bounds_multi_obs_edges
## but here, replaced multi-year edges with marker symbols to reduce info-overload
###################################################################

def plot_1x1_diff_map_w_obs_w_o_bounds_multi_obs_overlay(obs_lat_list, obs_lon_list, obs_diff_list, obs_marker_overlay_list, legend_text_list, filename, title1, levels_in, cbar_units, marker_size, l_show, l_save, l_sci_format): ## cube does not have explicit lat/lon bounds
    '''
    obs_lat, obs_lon, obs_diff are lists OF LISTS netCDF4 variables
    filename and title1 are plot features
    levels_in, cbar_units define colorbar
    marker_size used for observation points
    logicals for a) showing plot to screen, c) saving figure and d) scientific notation
    '''
    cmap_pos= plt.get_cmap('PRGn_r') # The viridis colormap is recommended as being colorblind friendly, but for differences, need a divergent map
    overlay_color='k' #'dimgrey'
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.03
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    nobs_sets=len(obs_lon_list)
    ## plot markers distinctly for each set and create legend items that correspond, using legend_text_list
    legend_handle_list=[]
    legend_handle_list.append(mlines.Line2D([],[],marker=obs_marker_overlay_list[0],linestyle='',label=legend_text_list[0],color=overlay_color,alpha=1.0))
    for imarker in np.arange(nobs_sets): 
        plt.scatter(x=obs_lon_list[imarker], y=obs_lat_list[imarker], s=marker_size, c=obs_diff_list[imarker], cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor='k',zorder=10, linewidth=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
        if imarker!=0:
            if obs_marker_overlay_list[imarker]!='x':
                plt.scatter(x=obs_lon_list[imarker], y=obs_lat_list[imarker], s=marker_size/4, c=overlay_color, marker=obs_marker_overlay_list[imarker], transform=ccrs.PlateCarree(), alpha=0.7, edgecolor=overlay_color,zorder=11, linewidth=0.01) ## OVERLAY
            else:
                plt.scatter(x=obs_lon_list[imarker], y=obs_lat_list[imarker], s=marker_size/8, c=overlay_color, marker=obs_marker_overlay_list[imarker], transform=ccrs.PlateCarree(), alpha=0.7, edgecolor=overlay_color,zorder=11, linewidth=0.01) ## OVERLAY for 'x' with reduced markersize
            legend_handle_list.append(mlines.Line2D([],[],marker=obs_marker_overlay_list[imarker],linestyle='',label=legend_text_list[imarker],color=overlay_color,alpha=1.0))
    plt.scatter([0,0],[-90,90],c='w',transform=ccrs.PlateCarree(),edgecolor='w',alpha=0.0)
    plt.scatter([360,180,181,179],[0,0,0,0],c='w',transform=ccrs.PlateCarree(),edgecolor='w',alpha=0.0)
    plt.legend(handles=legend_handle_list,loc='lower left',fontsize=6)
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    sm = plt.cm.ScalarMappable(cmap=cmap_pos, norm=norm_pos) ## ScalarMappable color set for colorbar (without depending on plotting routine, which is chunked)
    sm.set_array([])
    if l_sci_format:
        CB_a = plt.colorbar(sm, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(sm, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    CB_a.ax.set_xlabel('Model value - observation '+cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1,pad=5)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()




########################################################################
## Repeat of plot_1x1_diff_map_w_o_bounds_multi_obs_edges
## but here, multi-year edges are removed to focus on differences
########################################################################


def plot_1x1_diff_map_w_obs_w_o_bounds(obs_lat, obs_lon, obs_diff, legend_text_list, filename, title1, levels_in, cbar_units, marker_size, l_show, l_save, l_sci_format): ## cube does not have explicit lat/lon bounds
    '''
    obs_lat, obs_lon, obs_diff are lists
    filename and title1 are plot features
    levels_in, cbar_units define colorbar
    makrer_size used for observation points
    logicals for a) showing plot to screen, c) saving figure and d) scientific notation
    '''
    cmap_pos= plt.get_cmap('PRGn_r') # The viridis colormap is recommended as being colorblind friendly, but for differences, need a divergent map
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.003
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(111,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ## plot edges distinctly for each set and create legend items that correspond, using legend_text_list
    plt.scatter(x=obs_lon, y=obs_lat, s=marker_size, c=obs_diff, cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor='k',zorder=10, linewidth=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
    plt.scatter([0,0],[-90,90],c='w',transform=ccrs.PlateCarree(),edgecolor='w',alpha=0.0)
    plt.scatter([360,180,181,179],[0,0,0,0],c='w',transform=ccrs.PlateCarree(),edgecolor='w',alpha=0.0)
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    sm = plt.cm.ScalarMappable(cmap=cmap_pos, norm=norm_pos) ## ScalarMappable color set for colorbar (without depending on plotting routine, which is chunked)
    sm.set_array([])
    if l_sci_format:
        CB_a = plt.colorbar(sm, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(sm, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    CB_a.ax.set_xlabel('Model value - observation'+cbar_units,fontsize=12)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1,pad=5)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()







# 2 cubes to be plotted with same colorbar specified by 'levels_in'
# filename, and 2 figure titles
# 'l_reverse_latlon' is logical to invert the latitudes and longitudes of cube data for plotting (recommended if following L0_processing)
# 'l_show' is logical for plt.show
# 'l_save' is logical for plt.save
# l_sci_format is logical for scientific notation in colorbar

def plot_1x2_map(cube1,cube2,filename,title1,title2,levels_in,cbar_units,l_reverse_lat_lon_shift,l_show,l_save,l_sci_format):
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(121,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_a.set_global()
    ax_a.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube1a= reverse_lat_lon_shift(cube1)
        CS_a = ax_a.imshow(cube1a.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_a = ax_a.imshow(cube1.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    for label in CB_a.ax.xaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines - useful to confirm need for l_reverse_lat_lon_shift
    CB_a.ax.set_xlabel(cbar_units,fontsize=10)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1)#,fontsize=14)
    ax_b=fig.add_subplot(122,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_b.set_global()
    ax_b.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube2a=reverse_lat_lon_shift(cube2)
        CS_b = ax_b.imshow(cube2a.data,cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_b = ax_b.imshow(cube2, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:  ## shared colorbar
        CB_b = plt.colorbar(CS_b, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.03,use_gridspec=True,format='%.1e')
    else:
        CB_b = plt.colorbar(CS_b, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.03,use_gridspec=True)
    for label in CB_b.ax.xaxis.get_ticklabels()[::2]:
        label.set_visible(False)
    ax_b.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    CB_b.ax.set_xlabel(cbar_units,fontsize=10)
    if l_sci_format:
        ax_b.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_b.ticklabel_format(axis='both')
    ax_b.set_title(title2)#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()


##########################################
## 2x2 plot w/ difference and ratio
##########################################

# 2 cubes to be plotted with same colorbar specified by 'levels_in'
# filename, and 2 figure titles
# 'l_reverse_latlon' is logical to invert the latitudes and longitudes of cube data for plotting (recommended if following L0_processing)
# 'l_show' is logical for plt.show
# 'l_save' is logical for plt.save
# l_sci_format is logical for scientific notation in colorbar

def plot_2x2_map(cube1,cube2,filename,title1,title2,levels_in,levels_in_diff,levels_in_ratio,cbar_units,l_reverse_lat_lon_shift,l_show,l_save,l_sci_format):
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    cmap_diff= plt.get_cmap('RdBu_r') # Increase/decrease preference amongst many to be perceived using red/green, despite colorblind. MOffice Position??
    cmap_ratio= plt.get_cmap('PuOr_r')
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['axes.titlesize'] = font_size*2.3
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*1
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    norm_diff=BoundaryNorm(levels_in_diff, ncolors=cmap_diff.N, clip=True)
    norm_ratio=BoundaryNorm(levels_in_ratio, ncolors=cmap_ratio.N, clip=True)
    fig=plt.figure()
    ax_a=fig.add_subplot(221,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_a.set_global()
    ax_a.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube1a= reverse_lat_lon_shift(cube1)
        CS_a = ax_a.imshow(cube1a.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_a = ax_a.imshow(cube1.data, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_a = plt.colorbar(CS_a, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    for label in CB_a.ax.xaxis.get_ticklabels()[1::2]:
        label.set_visible(False)
    ax_a.coastlines(linewidth=0.2)  # Adds default coastlines - useful to confirm need for l_reverse_lat_lon_shift
    CB_a.ax.set_xlabel(cbar_units,fontsize=10)
    if l_sci_format:
        ax_a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_a.ticklabel_format(axis='both')
    ax_a.set_title(title1)#,fontsize=14)
    ax_b=fig.add_subplot(222,projection=ccrs.Mollweide()) ## The projection is Mollweide which is my preferred transformation for making maps.
    ax_b.set_global()
    ax_b.set_facecolor(cmap_pos(0))
    if l_reverse_lat_lon_shift:
        cube2a=reverse_lat_lon_shift(cube2)
        CS_b = ax_b.imshow(cube2a.data,cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    else:
        CS_b = ax_b.imshow(cube2, cmap=cmap_pos, norm=norm_pos, transform=ccrs.PlateCarree())
    if l_sci_format:  ## shared colorbar
        CB_b = plt.colorbar(CS_b, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.03,use_gridspec=True,format='%.1e')
    else:
        CB_b = plt.colorbar(CS_b, ticks=levels_in, shrink= 0.9, orientation= 'horizontal', pad=0.03,use_gridspec=True)
    for label in CB_b.ax.xaxis.get_ticklabels()[::2]:
        label.set_visible(False)
    ax_b.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
    CB_b.ax.set_xlabel(cbar_units,fontsize=10)
    if l_sci_format:
        ax_b.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_b.ticklabel_format(axis='both')
    ax_b.set_title(title2)#,fontsize=14)
    ax_c=fig.add_subplot(223,projection=ccrs.Mollweide()) ## 3rd figure for difference A - B
    ax_c.set_global()
    ax_c.set_facecolor(cmap_pos(0.5)) ## middle of divergent colorbar
    if l_reverse_lat_lon_shift:
        cube3a= reverse_lat_lon_shift(cube2) - reverse_lat_lon_shift(cube1)
        CS_c = ax_c.imshow(cube3a.data, cmap=cmap_diff, norm=norm_diff, transform=ccrs.PlateCarree())
    else:
        cube3= cube2 - cube1
        CS_c = ax_c.imshow(cube3.data, cmap=cmap_diff, norm=norm_diff, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_c = plt.colorbar(CS_c, ticks=levels_in_diff, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_c = plt.colorbar(CS_c, ticks=levels_in_diff, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True)
    ax_c.coastlines(linewidth=0.2)  # Adds default coastlines - useful to confirm need for l_reverse_lat_lon_shift
    CB_c.ax.set_xlabel(cbar_units,fontsize=10)
    if l_sci_format:
        ax_c.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_c.ticklabel_format(axis='both')
    ax_c.set_title('Difference (B - A)')#,fontsize=14)
    ax_d=fig.add_subplot(224,projection=ccrs.Mollweide()) ## 4th figure for ratio A / B
    ax_d.set_global()
    ax_d.set_facecolor(cmap_pos(0.5))
    if l_reverse_lat_lon_shift:
        cube4a= reverse_lat_lon_shift(cube2) / reverse_lat_lon_shift(cube1)
        CS_d = ax_d.imshow(cube4a.data, cmap=cmap_ratio, norm=norm_ratio, transform=ccrs.PlateCarree())
    else:
        cube4= cube2 / cube1
        CS_d = ax_d.imshow(cube4.data, cmap=cmap_ratio, norm=norm_ratio, transform=ccrs.PlateCarree())
    if l_sci_format:
        CB_d = plt.colorbar(CS_d, ticks=levels_in_ratio, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.1e')
    else:
        CB_d = plt.colorbar(CS_d, ticks=levels_in_ratio, shrink= 0.9, orientation= 'horizontal', pad=0.05,use_gridspec=True,format='%.3g') ## float w/ 3 sf but g removes excess zero
    ax_d.coastlines(linewidth=0.2)  # Adds default coastlines - useful to confirm need for l_reverse_lat_lon_shift
    CB_d.ax.set_xlabel(cbar_units,fontsize=10)
    if l_sci_format:
        ax_d.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
    else:
        ax_d.ticklabel_format(axis='both')
    ax_d.set_title('Ratio (B / A)')#,fontsize=14)
    if l_save:
        plt.savefig(filename+'.png',dpi=300,orientation='portrait')
        plt.savefig(filename+'.pdf',dpi=300,orientation='portrait')
    if l_show:
        plt.show()
    plt.close()







##########################################
## 3x2 plot
## w/ cubes for 6 distinct comparisons
## variation in figures may be from e.g.
## months, seasons, models, variables, etc...
##########################################

# some of these details not relevant for toolkit general use
# obs_subset_X are pandas dataframes with ilat, ilon and value columns
# 'l_reverse_latlon' is logical to invert the latitudes and longitudes of cube data for plotting (recommended if following L0_processing, but no longer toolkit default)
# l_sci_format is logical for scientific notation in colorbar
#def plot_3x2_map_obs_overlay(pdf,obs_subsets,cube1,cube2,cube3,cube4,cube5,cube6,title1,title2,title3,title4,title5,title6,levels1,levels2,levels3,levels4,levels5,levels6,cbar_units1,cbar_units2,cbar_units3,cbar_units4,cbar_units5,cbar_units6,cmap1,cmap2,cmap3,cmap4,cmap5,cmap6,l_reverse_lat_lon_shift,l_sci_format1,l_sci_format2,l_sci_format3,l_sci_format4,l_sci_format5,l_sci_format6,lat_list,lon_list):

def plot_3x2_map_obs_overlay(pdf,obs_subsets,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,l_float):
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.6
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['legend.fontsize'] = font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.05
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize'] = font_size*0.9
        mp.rcParams['axes.titlesize'] = font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.
        top_pad=0.96
        bottom_pad=0.05
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize'] = font_size*1
    ## Essential to fix matplotlib rendering issues with rotated axis labels
    plt.rcParams['text.usetex'] =False # disable tex rendering
    plt.rcParams['svg.fonttype'] = 'path' # render text as paths in vector graphics
    plt.rcParams['pdf.fonttype']= 42 # ensure compatibility with PDF rendering
    marker_size=25
    norm1=BoundaryNorm(levels_list[0], ncolors=cmap_list[0].N, clip=True)
    norm2=BoundaryNorm(levels_list[1], ncolors=cmap_list[1].N, clip=True)
    norm3=BoundaryNorm(levels_list[2], ncolors=cmap_list[2].N, clip=True)
    norm4=BoundaryNorm(levels_list[3], ncolors=cmap_list[3].N, clip=True)
    norm5=BoundaryNorm(levels_list[4], ncolors=cmap_list[4].N, clip=True)
    norm6=BoundaryNorm(levels_list[5], ncolors=cmap_list[5].N, clip=True)
    norm_list=[norm1,norm2,norm3,norm4,norm5,norm6]
    label_fontsize=8
    cbar_shrink=0.9
    axes=[]
    fig=plt.figure(figsize=(6,7))
    gs= gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1], wspace=0.1, hspace=hspace_val) ## hspace 0.14 (>>0.08) b/c units overlap w/ titles
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        ax.set_global()
        ax.set_facecolor(cmap_list[iaxis](0))
        ## cube dimension stripping as needed
        cube_local = iris.util.squeeze(cube_list[iaxis])
        dim_coords = list(cube_local.dim_coords)
        for coord in dim_coords:
            name = coord.standard_name or coord.name()
            if name not in ('latitude', 'longitude'):
                cube_local = cube_local.collapsed(coord, iris.analysis.MEAN)
                cube_local = iris.util.squeeze(cube_local)
        # Compute an extent for imshow so the array lines up with PlateCarree
        # 1) First try the caller-provided lat/lon (per-panel) if present and compatible
        lat_local = None
        lon_local = None
        try:
            lat_local, lon_local = coerce_latlon_to_data_shape(cube_local.data, lat_list, lon_list)
        except Exception:
            ## leave lat_local and lon_local as None
            pass
        # ---- If that succeeded, STOP — do not attempt any cube coord lookup ----
        if (lat_local is not None) and (lon_local is not None):
            # lat/lon ready to use
            pass
        else:
            # ---- 2) Fallback: resolve from cube ----
            lat_coordinate = coordinate_or_axis_check(cube_local, "latitude", "Y", ("lat", "grid_latitude", "rlat", "y", "projection_y_coordinate"))
            lon_coordinate = coordinate_or_axis_check(cube_local, "longitude", "X", ("lon", "grid_longitude", "rlon", "x", "projection_x_coordinate"))
            if (lat_coordinate is None) or (lon_coordinate is None):
                raise CoordinateNotFoundError("Could not resolve latitude/longitude for cube.\n\n"+"Caller-provided lat_list/lon_list also failed to match the grid.\n\n"+"Cube summary:\n" + cube_local.summary(shorten=False))
            lat_local = points_or_midpoints(lat_coordinate)
            lon_local = points_or_midpoints(lon_coordinate)
        #lat_local = cube_local.coord('latitude').points
        #lon_local = cube_local.coord('longitude').points
        extent = [float(lon_local.min()), float(lon_local.max()), float(lat_local.min()), float(lat_local.max())]
        if l_reverse_lat_lon_shift:
            cubea= reverse_lat_lon_shift(cube_local)
            CS = ax.imshow(cubea.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        else:
            CS = ax.imshow(cube_local.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        if l_sci_format_list[iaxis]: 
            CB = plt.colorbar(CS, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB = fig.colorbar(CS, ax=ax, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        ## Add station overlay
        obs_lat_indices= obs_subsets[iaxis]['ilat'].astype(int).tolist()
        obs_lon_indices= obs_subsets[iaxis]['ilon'].astype(int).tolist()
        plt.scatter(x=[lon_list[ilon] for ilon in obs_lon_indices], y=[lat_list[ilat] for ilat in obs_lat_indices], s=marker_size, c=obs_subsets[iaxis]['value'].astype(float).tolist(), cmap=cmap_list[iaxis], norm=norm_list[iaxis], marker='.', transform=ccrs.PlateCarree(), alpha=0.8, edgecolor='k',zorder=10, linewidths=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
        ## only show every 2nd tick label
        #for label in CB.ax.xaxis.get_ticklabels()[1::2]:
        #    label.set_visible(False)
        if l_float:
            rounded_tick_values= [f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()] ## float_dp_list is passed in - round each tick label to this many decimal places
        else:
            rounded_tick_values= CB.ax.get_xticks()
        CB.ax.set_xticklabels(rounded_tick_values)
        ax.coastlines(linewidth=0.2)
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45) ## rotate ticks by 45 degrees, so need to realign
            label.set_ha('right')
        CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_units_pad)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6], fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=top_pad,bottom=bottom_pad) ## increase top_pad, bottom_pad where more space needed
    pdf.savefig(fig,dpi=300)
    plt.close()


##########################################
## 3x2 plot
## w/ cubes for 6 distinct OBS DIFFERENCE MAPS
## WITH LEGEND FOR % OBS YEARS USED
## variation in figures may be from e.g.
## months, seasons, models, variables, etc...
##########################################

# 'l_reverse_latlon' is logical to invert the latitudes and longitudes of cube data for plotting (recommended if following L0_processing)
# l_sci_format is logical for scientific notation in colorbar



def plot_3x2_map_obs_diff(pdf,obs_ilat_list,obs_ilon_list,obs_diff_list,obs_marker_list,title_list,levels_list,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val,l_float):
    '''
    obs_ilat, obs_ilon, obs_idiff, are lists OF LISTS -- all the same length for each distinct index, but may very betweenindices to suit individual figure differences
    obs_marker_overlay and legend text not assumed to vary between figures, since list of proportions (0 to 100) - legend only included in first sub-figure
    marker_size used for observation points
    '''
    overlay_color='k'
    font_size=6
    marker_size=25
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['legend.fontsize'] = font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.05
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize'] = font_size*0.9
        mp.rcParams['axes.titlesize'] = font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.
        bottom_pad=0.05
        top_pad=0.95
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    ## Essential to fix matplotlib rendering issues with rotated axis labels
    plt.rcParams['text.usetex'] =False # disable tex rendering
    plt.rcParams['svg.fonttype'] = 'path' # render text as paths in vector graphics
    plt.rcParams['pdf.fonttype']= 42 # ensure compatibility with PDF rendering
    label_fontsize=8
    norm1=BoundaryNorm(levels_list[0], ncolors=cmap_list[0].N, clip=True)
    norm2=BoundaryNorm(levels_list[1], ncolors=cmap_list[1].N, clip=True)
    norm3=BoundaryNorm(levels_list[2], ncolors=cmap_list[2].N, clip=True)
    norm4=BoundaryNorm(levels_list[3], ncolors=cmap_list[3].N, clip=True)
    norm5=BoundaryNorm(levels_list[4], ncolors=cmap_list[4].N, clip=True)
    norm6=BoundaryNorm(levels_list[5], ncolors=cmap_list[5].N, clip=True)
    norm_list=[norm1,norm2,norm3,norm4,norm5,norm6]
    cbar_shrink=0.9
    axes=[]
    fig=plt.figure(figsize=(6,7))
    gs= gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1], wspace=0.1, hspace=hspace_val) #0.08) ## hspace 0.08 is larger than other 3x2 figures b/c bottom axis contains a title
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        for imarker in np.arange(len(obs_ilon_list[iaxis])): 
            plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size, c=obs_diff_list[iaxis][imarker], cmap=cmap_list[iaxis], norm=norm_list[iaxis], marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor='k',zorder=10, linewidths=0.05) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
            #if imarker!=0:
            if obs_marker_list[iaxis][imarker]=='o': ## same as standard, but different overlay_color to avoid blacking out difference
                plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size/4, c='none', marker=obs_marker_list[iaxis][imarker], transform=ccrs.PlateCarree(), alpha=0.7,zorder=11, linewidths=0.005,edgecolor=overlay_color) ## OVERLAY
            elif obs_marker_list[iaxis][imarker]!='x':
                plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size/4, c=overlay_color, marker=obs_marker_list[iaxis][imarker], transform=ccrs.PlateCarree(), alpha=0.7,zorder=11, linewidths=0.005) ## OVERLAY
            else:
                plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size/8, c=overlay_color, marker=obs_marker_list[iaxis][imarker], transform=ccrs.PlateCarree(), alpha=0.7,zorder=11, linewidths=0.005) ## OVERLAY for 'x' with reduced markersize
        plt.scatter([0,0],[-90,90],c='w',transform=ccrs.PlateCarree(),alpha=0.0)
        plt.scatter([360,180,181,179],[0,0,0,0],c='w',transform=ccrs.PlateCarree(),alpha=0.0)
        if iaxis==0:
            ## plot markers distinctly for each set and create legend items that correspond, using legend_text_list
            legend_handle_list=[]
            for imarker in np.arange(len(legend_text_list)):  ## first subplot only
                legend_handle_list.append(mlines.Line2D([],[],marker=legend_marker_list[imarker],linestyle='',label=legend_text_list[imarker],color='k',alpha=1.0))
            plt.legend(handles=legend_handle_list,loc='lower left',fontsize=6)  ## FIRST SUB-FIGURE ONLY
        ax.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
        sm = plt.cm.ScalarMappable(cmap=cmap_list[iaxis], norm=norm_list[iaxis]) ## ScalarMappable color set for colorbar (without depending on plotting routine, which is chunked)
        sm.set_array([])
        if l_sci_format_list[iaxis]:
            CB = plt.colorbar(sm, ticks=levels_list[iaxis], ax=ax, shrink=  cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB = plt.colorbar(sm, ticks=levels_list[iaxis], ax=ax, shrink=  cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        if iaxis>=4:
            CB.ax.set_xlabel('Model - observation '+cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        else:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        if l_float:
            rounded_tick_values= [f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()] ## float_dp_list is passed in - round each tick label to this many decimal places
        else:
            rounded_tick_values= CB.ax.get_xticks()
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45) ## rotate ticks by 45 degrees, so need to realign
            label.set_ha('right')
        CB.ax.set_xticklabels(rounded_tick_values)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6], fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=top_pad,bottom=bottom_pad) ## increase bottom_pad where more space needed
    pdf.savefig(fig,dpi=300)
    plt.close()



##########################################
## 3x2 plot for model differences
## w/ cubes for 6 distinct comparisons
## variation in figures may be from e.g.
## months, seasons, models, variables, etc...
##########################################


def plot_3x2_map_model_differences(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list, float_dp_list,hspace_val,l_float):
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.6
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['legend.fontsize'] = font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.06
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize'] = font_size*0.9
        mp.rcParams['axes.titlesize'] = font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.
        bottom_pad=0.05
        top_pad=0.95
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    ## Essential to fix matplotlib rendering issues with rotated axis labels
    plt.rcParams['text.usetex'] =False # disable tex rendering
    plt.rcParams['svg.fonttype'] = 'path' # render text as paths in vector graphics
    plt.rcParams['pdf.fonttype']= 42 # ensure compatibility with PDF rendering
    norm1=BoundaryNorm(levels_list[0], ncolors=cmap_list[0].N, clip=True)
    norm2=BoundaryNorm(levels_list[1], ncolors=cmap_list[1].N, clip=True)
    norm3=BoundaryNorm(levels_list[2], ncolors=cmap_list[2].N, clip=True)
    norm4=BoundaryNorm(levels_list[3], ncolors=cmap_list[3].N, clip=True)
    norm5=BoundaryNorm(levels_list[4], ncolors=cmap_list[4].N, clip=True)
    norm6=BoundaryNorm(levels_list[5], ncolors=cmap_list[5].N, clip=True)
    norm_list=[norm1,norm2,norm3,norm4,norm5,norm6]
    label_fontsize=8
    cbar_shrink=0.9
    axes=[]
    fig=plt.figure(figsize=(6,7))
    gs= gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1], wspace=0.1, hspace=hspace_val)
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        ax.set_global()
        ax.set_facecolor(cmap_list[iaxis](0))
        ## cube dimension stripping as needed
        cube_local = iris.util.squeeze(cube_list[iaxis])
        dim_coords = list(cube_local.dim_coords)
        for coord in dim_coords:
            name = coord.standard_name or coord.name()
            if name not in ('latitude', 'longitude'):
                cube_local = cube_local.collapsed(coord, iris.analysis.MEAN)
                cube_local = iris.util.squeeze(cube_local)
        # Compute an extent for imshow so the array lines up with PlateCarree
        lat_local = None
        lon_local = None
        try:
            lat_local, lon_local = coerce_latlon_to_data_shape(cube_local.data, lat_list, lon_list)
        except Exception:
            ## leave lat_local and lon_local as None
            pass
        # ---- If that succeeded, STOP — do not attempt any cube coord lookup ----
        if (lat_local is not None) and (lon_local is not None):
            # lat/lon ready to use
            pass
        else:
            # ---- 2) Fallback: resolve from cube ----
            lat_coordinate = coordinate_or_axis_check(cube_local, "latitude", "Y", ("lat", "grid_latitude", "rlat", "y", "projection_y_coordinate"))
            lon_coordinate = coordinate_or_axis_check(cube_local, "longitude", "X", ("lon", "grid_longitude", "rlon", "x", "projection_x_coordinate"))
            if (lat_coordinate is None) or (lon_coordinate is None):
                raise CoordinateNotFoundError("Could not resolve latitude/longitude for cube.\n\n"+"Caller-provided lat_list/lon_list also failed to match the grid.\n\n"+"Cube summary:\n" + cube_local.summary(shorten=False))
            lat_local = points_or_midpoints(lat_coordinate)
            lon_local = points_or_midpoints(lon_coordinate)
        extent = [float(lon_local.min()), float(lon_local.max()), float(lat_local.min()), float(lat_local.max())]
        if l_reverse_lat_lon_shift:
            cubea= reverse_lat_lon_shift(cube_local)
            CS = ax.imshow(cubea.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        else:
            CS = ax.imshow(cube_local.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        if l_sci_format_list[iaxis]: 
            CB = plt.colorbar(CS, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB = fig.colorbar(CS, ax=ax, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        if l_float:
            rounded_tick_values= [f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()] ## float_dp_list is passed in - round each tick label to this many decimal places
        else:
            rounded_tick_values= CB.ax.get_xticks()
        CB.ax.set_xticklabels(rounded_tick_values)
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45) ## rotate ticks by 45 degrees, so need to realign
            label.set_ha('right')
        ax.coastlines(linewidth=0.2)
        if iaxis>=4:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6], fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=0.96,bottom=bottom_pad) ## increase bottom_pad where more space needed
    pdf.savefig(fig,dpi=300)
    plt.close()


#######################################
#######################################
## 3x2 figues with blank final panels
#######################################
#######################################

def plot_3x2_map_obs_overlay_blanks(pdf,obs_subsets,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,l_float):
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.6
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['legend.fontsize'] = font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.05
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize'] = font_size*0.9
        mp.rcParams['axes.titlesize'] = font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.
        top_pad=0.96
        bottom_pad=0.05
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize'] = font_size*1
    ## Essential to fix matplotlib rendering issues with rotated axis labels
    plt.rcParams['text.usetex'] =False # disable tex rendering
    plt.rcParams['svg.fonttype'] = 'path' # render text as paths in vector graphics
    plt.rcParams['pdf.fonttype']= 42 # ensure compatibility with PDF rendering
    marker_size=25
    norm1=BoundaryNorm(levels_list[0], ncolors=cmap_list[0].N, clip=True)
    norm2=BoundaryNorm(levels_list[1], ncolors=cmap_list[1].N, clip=True)
    norm3=BoundaryNorm(levels_list[2], ncolors=cmap_list[2].N, clip=True)
    norm4=BoundaryNorm(levels_list[3], ncolors=cmap_list[3].N, clip=True)
    norm5=BoundaryNorm(levels_list[4], ncolors=cmap_list[4].N, clip=True)
    norm6=BoundaryNorm(levels_list[5], ncolors=cmap_list[5].N, clip=True)
    norm_list=[norm1,norm2,norm3,norm4,norm5,norm6]
    label_fontsize=8
    cbar_shrink=0.9
    axes=[]
    fig=plt.figure(figsize=(6,7))
    gs= gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1], wspace=0.1, hspace=hspace_val) ## hspace 0.14 (>>0.08) b/c units overlap w/ titles
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        # ---- blank last two panels ----
        if iaxis >= 4:
            ax.set_visible(False)
            continue
        ax.set_global()
        ax.set_facecolor(cmap_list[iaxis](0))
        ## cube dimension stripping as needed
        cube_local = iris.util.squeeze(cube_list[iaxis])
        dim_coords = list(cube_local.dim_coords)
        for coord in dim_coords:
            name = coord.standard_name or coord.name()
            if name not in ('latitude', 'longitude'):
                cube_local = cube_local.collapsed(coord, iris.analysis.MEAN)
                cube_local = iris.util.squeeze(cube_local)
        # Compute an extent for imshow so the array lines up with PlateCarree
        lat_local = None
        lon_local = None
        try:
            lat_local, lon_local = coerce_latlon_to_data_shape(cube_local.data, lat_list, lon_list)
        except Exception:
            ## leave lat_local and lon_local as None
            pass
        # ---- If that succeeded, STOP — do not attempt any cube coord lookup ----
        if (lat_local is not None) and (lon_local is not None):
            # lat/lon ready to use
            pass
        else:
            # ---- 2) Fallback: resolve from cube ----
            lat_coordinate = coordinate_or_axis_check(cube_local, "latitude", "Y", ("lat", "grid_latitude", "rlat", "y", "projection_y_coordinate"))
            lon_coordinate = coordinate_or_axis_check(cube_local, "longitude", "X", ("lon", "grid_longitude", "rlon", "x", "projection_x_coordinate"))
            if (lat_coordinate is None) or (lon_coordinate is None):
                raise CoordinateNotFoundError("Could not resolve latitude/longitude for cube.\n\n"+"Caller-provided lat_list/lon_list also failed to match the grid.\n\n"+"Cube summary:\n" + cube_local.summary(shorten=False))
            lat_local = points_or_midpoints(lat_coordinate)
            lon_local = points_or_midpoints(lon_coordinate)
        extent = [float(lon_local.min()), float(lon_local.max()), float(lat_local.min()), float(lat_local.max())]
        if l_reverse_lat_lon_shift:
            cubea= reverse_lat_lon_shift(cube_local)
            CS = ax.imshow(cubea.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        else:
            CS = ax.imshow(cube_local.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        if l_sci_format_list[iaxis]: 
            CB = plt.colorbar(CS, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB = fig.colorbar(CS, ax=ax, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        ## Add station overlay
        obs_lat_indices= obs_subsets[iaxis]['ilat'].astype(int).tolist()
        obs_lon_indices= obs_subsets[iaxis]['ilon'].astype(int).tolist()
        plt.scatter(x=[lon_list[ilon] for ilon in obs_lon_indices], y=[lat_list[ilat] for ilat in obs_lat_indices], s=marker_size, c=obs_subsets[iaxis]['value'].astype(float).tolist(), cmap=cmap_list[iaxis], norm=norm_list[iaxis], marker='.', transform=ccrs.PlateCarree(), alpha=0.8, edgecolor='k',zorder=10, linewidths=0.1) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
        ## only show every 2nd tick label
        #for label in CB.ax.xaxis.get_ticklabels()[1::2]:
        #    label.set_visible(False)
        if l_float:
            rounded_tick_values= [f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()] ## float_dp_list is passed in - round each tick label to this many decimal places
        else:
            rounded_tick_values= CB.ax.get_xticks()
        CB.ax.set_xticklabels(rounded_tick_values)
        ax.coastlines(linewidth=0.2)
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45) ## rotate ticks by 45 degrees, so need to realign
            label.set_ha('right')
        CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_units_pad)
        if iaxis>=2 and iaxis<=3:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6], fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=top_pad,bottom=bottom_pad) ## increase top_pad, bottom_pad where more space needed
    pdf.savefig(fig,dpi=300)
    plt.close()


##########################################
## 3x2 plot
## w/ cubes for 6 distinct OBS DIFFERENCE MAPS
## WITH LEGEND FOR % OBS YEARS USED
## variation in figures may be from e.g.
## months, seasons, models, variables, etc...
##########################################

# 'l_reverse_latlon' is logical to invert the latitudes and longitudes of cube data for plotting (recommended if following L0_processing)
# l_sci_format is logical for scientific notation in colorbar



def plot_3x2_map_obs_diff_blanks(pdf,obs_ilat_list,obs_ilon_list,obs_diff_list,obs_marker_list,title_list,levels_list,cbar_units_list,cmap_list,l_sci_format_list,legend_text_list,legend_marker_list,lat_list,lon_list,float_dp_list,hspace_val,l_float):
    '''
    obs_ilat, obs_ilon, obs_idiff, are lists OF LISTS -- all the same length for each distinct index, but may very betweenindices to suit individual figure differences
    obs_marker_overlay and legend text not assumed to vary between figures, since list of proportions (0 to 100) - legend only included in first sub-figure
    marker_size used for observation points
    '''
    overlay_color='k'
    font_size=6
    marker_size=25
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['legend.fontsize'] = font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.05
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize'] = font_size*0.9
        mp.rcParams['axes.titlesize'] = font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.
        bottom_pad=0.05
        top_pad=0.95
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    ## Essential to fix matplotlib rendering issues with rotated axis labels
    plt.rcParams['text.usetex'] =False # disable tex rendering
    plt.rcParams['svg.fonttype'] = 'path' # render text as paths in vector graphics
    plt.rcParams['pdf.fonttype']= 42 # ensure compatibility with PDF rendering
    label_fontsize=8
    norm1=BoundaryNorm(levels_list[0], ncolors=cmap_list[0].N, clip=True)
    norm2=BoundaryNorm(levels_list[1], ncolors=cmap_list[1].N, clip=True)
    norm3=BoundaryNorm(levels_list[2], ncolors=cmap_list[2].N, clip=True)
    norm4=BoundaryNorm(levels_list[3], ncolors=cmap_list[3].N, clip=True)
    norm5=BoundaryNorm(levels_list[4], ncolors=cmap_list[4].N, clip=True)
    norm6=BoundaryNorm(levels_list[5], ncolors=cmap_list[5].N, clip=True)
    norm_list=[norm1,norm2,norm3,norm4,norm5,norm6]
    cbar_shrink=0.9
    axes=[]
    fig=plt.figure(figsize=(6,7))
    gs= gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1], wspace=0.1, hspace=hspace_val) #0.08) ## hspace 0.08 is larger than other 3x2 figures b/c bottom axis contains a title
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        # ---- blank last two panels ----
        if iaxis >= 4:
            ax.set_visible(False)
            continue
        for imarker in np.arange(len(obs_ilon_list[iaxis])): 
            plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size, c=obs_diff_list[iaxis][imarker], cmap=cmap_list[iaxis], norm=norm_list[iaxis], marker='.', transform=ccrs.PlateCarree(), alpha=0.9, edgecolor='k',zorder=10, linewidths=0.05) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
            #if imarker!=0:
            if obs_marker_list[iaxis][imarker]=='o': ## same as standard, but different overlay_color to avoid blacking out difference
                plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size/4, c='none', marker=obs_marker_list[iaxis][imarker], transform=ccrs.PlateCarree(), alpha=0.7,zorder=11, linewidths=0.005,edgecolor=overlay_color) ## OVERLAY
            elif obs_marker_list[iaxis][imarker]!='x':
                plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size/4, c=overlay_color, marker=obs_marker_list[iaxis][imarker], transform=ccrs.PlateCarree(), alpha=0.7,zorder=11, linewidths=0.005) ## OVERLAY
            else:
                plt.scatter(x=lon_list[obs_ilon_list[iaxis][imarker]], y=lat_list[obs_ilat_list[iaxis][imarker]], s=marker_size/8, c=overlay_color, marker=obs_marker_list[iaxis][imarker], transform=ccrs.PlateCarree(), alpha=0.7,zorder=11, linewidths=0.005) ## OVERLAY for 'x' with reduced markersize
        plt.scatter([0,0],[-90,90],c='w',transform=ccrs.PlateCarree(),alpha=0.0)
        plt.scatter([360,180,181,179],[0,0,0,0],c='w',transform=ccrs.PlateCarree(),alpha=0.0)
        if iaxis==0:
            ## plot markers distinctly for each set and create legend items that correspond, using legend_text_list
            legend_handle_list=[]
            for imarker in np.arange(len(legend_text_list)):  ## first subplot only
                legend_handle_list.append(mlines.Line2D([],[],marker=legend_marker_list[imarker],linestyle='',label=legend_text_list[imarker],color='k',alpha=1.0))
            plt.legend(handles=legend_handle_list,loc='lower left',fontsize=6)  ## FIRST SUB-FIGURE ONLY
        ax.coastlines(linewidth=0.2)  # Adds default coastlines onto the data. Make sure the longitudes match your expectations. Sometimes the data is 180 degrees out from the coastlines
        sm = plt.cm.ScalarMappable(cmap=cmap_list[iaxis], norm=norm_list[iaxis]) ## ScalarMappable color set for colorbar (without depending on plotting routine, which is chunked)
        sm.set_array([])
        if l_sci_format_list[iaxis]:
            CB = plt.colorbar(sm, ticks=levels_list[iaxis], ax=ax, shrink=  cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB = plt.colorbar(sm, ticks=levels_list[iaxis], ax=ax, shrink=  cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        if iaxis>=2 and iaxis<=3:
            CB.ax.set_xlabel('Model - observation '+cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        else:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        if l_float:
            rounded_tick_values= [f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()] ## float_dp_list is passed in - round each tick label to this many decimal places
        else:
            rounded_tick_values= CB.ax.get_xticks()
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45) ## rotate ticks by 45 degrees, so need to realign
            label.set_ha('right')
        CB.ax.set_xticklabels(rounded_tick_values)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6], fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=top_pad,bottom=bottom_pad) ## increase bottom_pad where more space needed
    pdf.savefig(fig,dpi=300)
    plt.close()



##########################################
## 3x2 plot for model differences
## w/ cubes for 6 distinct comparisons
## variation in figures may be from e.g.
## months, seasons, models, variables, etc...
##########################################


def plot_3x2_map_model_differences_blanks_old(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list, lat_list, lon_list, float_dp_list,hspace_val,l_float):
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.6
    mp.rcParams['axes.linewidth'] = font_size*0.005
    mp.rcParams['legend.fontsize'] = font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize'] = font_size*0.8
        mp.rcParams['axes.titlesize'] = font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.06
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize'] = font_size*0.9
        mp.rcParams['axes.titlesize'] = font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.
        bottom_pad=0.05
        top_pad=0.95
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize'] = font_size*1.2
    ## Essential to fix matplotlib rendering issues with rotated axis labels
    plt.rcParams['text.usetex'] =False # disable tex rendering
    plt.rcParams['svg.fonttype'] = 'path' # render text as paths in vector graphics
    plt.rcParams['pdf.fonttype']= 42 # ensure compatibility with PDF rendering
    norm1=BoundaryNorm(levels_list[0], ncolors=cmap_list[0].N, clip=True)
    norm2=BoundaryNorm(levels_list[1], ncolors=cmap_list[1].N, clip=True)
    norm3=BoundaryNorm(levels_list[2], ncolors=cmap_list[2].N, clip=True)
    norm4=BoundaryNorm(levels_list[3], ncolors=cmap_list[3].N, clip=True)
    norm5=BoundaryNorm(levels_list[4], ncolors=cmap_list[4].N, clip=True)
    norm6=BoundaryNorm(levels_list[5], ncolors=cmap_list[5].N, clip=True)
    norm_list=[norm1,norm2,norm3,norm4,norm5,norm6]
    label_fontsize=8
    cbar_shrink=0.9
    axes=[]
    fig=plt.figure(figsize=(6,7))
    gs= gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1], wspace=0.1, hspace=hspace_val)
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        # ---- blank last two panels ----
        if iaxis >= 4:
            ax.set_visible(False)
            continue
        ax.set_global()
        ax.set_facecolor(cmap_list[iaxis](0))
        ## cube dimension stripping as needed
        cube_local = iris.util.squeeze(cube_list[iaxis])
        dim_coords = list(cube_local.dim_coords)
        for coord in dim_coords:
            name = coord.standard_name or coord.name()
            if name not in ('latitude', 'longitude'):
                cube_local = cube_local.collapsed(coord, iris.analysis.MEAN)
                cube_local = iris.util.squeeze(cube_local)
        # Compute an extent for imshow so the array lines up with PlateCarree
        lat_local = None
        lon_local = None
        try:
            lat_local, lon_local = coerce_latlon_to_data_shape(cube_local.data, lat_list, lon_list)
        except Exception:
            ## leave lat_local and lon_local as None
            pass
        # ---- If that succeeded, STOP — do not attempt any cube coord lookup ----
        if (lat_local is not None) and (lon_local is not None):
            # lat/lon ready to use
            pass
        else:
            # ---- 2) Fallback: resolve from cube ----
            lat_coordinate = coordinate_or_axis_check(cube_local, "latitude", "Y", ("lat", "grid_latitude", "rlat", "y", "projection_y_coordinate"))
            lon_coordinate = coordinate_or_axis_check(cube_local, "longitude", "X", ("lon", "grid_longitude", "rlon", "x", "projection_x_coordinate"))
            if (lat_coordinate is None) or (lon_coordinate is None):
                raise CoordinateNotFoundError("Could not resolve latitude/longitude for cube.\n\n"+"Caller-provided lat_list/lon_list also failed to match the grid.\n\n"+"Cube summary:\n" + cube_local.summary(shorten=False))
            lat_local = points_or_midpoints(lat_coordinate)
            lon_local = points_or_midpoints(lon_coordinate)
        extent = [float(lon_local.min()), float(lon_local.max()), float(lat_local.min()), float(lat_local.max())]
        if l_reverse_lat_lon_shift:
            cubea= reverse_lat_lon_shift(cube_local)
            CS = ax.imshow(cubea.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        else:
            CS = ax.imshow(cube_local.data, cmap=cmap_list[iaxis], norm=norm_list[iaxis], transform=ccrs.PlateCarree(), extent=extent)
        if l_sci_format_list[iaxis]: 
            CB = plt.colorbar(CS, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB = fig.colorbar(CS, ax=ax, ticks=levels_list[iaxis], shrink= cbar_shrink, orientation= 'horizontal', pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        if l_float:
            rounded_tick_values= [f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()] ## float_dp_list is passed in - round each tick label to this many decimal places
        else:
            rounded_tick_values= CB.ax.get_xticks()
        CB.ax.set_xticklabels(rounded_tick_values)
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45) ## rotate ticks by 45 degrees, so need to realign
            label.set_ha('right')
        ax.coastlines(linewidth=0.2)
        if iaxis>=2 and iaxis<=3:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6], fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=0.96,bottom=bottom_pad) ## increase bottom_pad where more space needed
    pdf.savefig(fig,dpi=300)
    plt.close()







def plot_3x2_map_model_differences_blanks(pdf,cube_list,title_list,levels_list,cbar_units_list,cmap_list,l_reverse_lat_lon_shift,l_sci_format_list,lat_list,lon_list,float_dp_list,hspace_val,l_float):
    font_size=6
    mp.rcParams['axes.labelsize']=font_size*0.6
    mp.rcParams['axes.linewidth']=font_size*0.005
    mp.rcParams['legend.fontsize']=font_size*0.8
    if hspace_val>0.25:
        mp.rcParams['xtick.labelsize']=font_size*0.8
        mp.rcParams['axes.titlesize']=font_size*1.1
        cbar_label_pad=0.03
        cbar_units_pad=3.0
        bottom_pad=0.05
        top_pad=0.93
        suptitle_position=0.995
    elif hspace_val>0.1:
        mp.rcParams['xtick.labelsize']=font_size*0.8
        mp.rcParams['axes.titlesize']=font_size*1.15
        cbar_label_pad=0.04
        cbar_units_pad=3.5
        bottom_pad=0.06
        top_pad=0.94
        suptitle_position=0.995
    else:
        mp.rcParams['xtick.labelsize']=font_size*0.9
        mp.rcParams['axes.titlesize']=font_size*1.2
        cbar_label_pad=0.05
        cbar_units_pad=4.0
        bottom_pad=0.05
        top_pad=0.95
        suptitle_position=0.995
    mp.rcParams['ytick.labelsize']=font_size*1.2
    plt.rcParams['text.usetex']=False
    plt.rcParams['svg.fonttype']='path'
    plt.rcParams['pdf.fonttype']=42
    norm_list=[BoundaryNorm(levels_list[k],ncolors=cmap_list[k].N,clip=True) for k in range(6)]
    label_fontsize=8
    cbar_shrink=0.9
    lat_arr=np.asarray(lat_list)
    lon_arr=np.asarray(lon_list)
    if lat_arr.ndim!=1 or lon_arr.ndim!=1:
        raise ValueError("lat_list and lon_list must be 1-D arrays.")
    extent=[float(np.nanmin(lon_arr)),float(np.nanmax(lon_arr)),float(np.nanmin(lat_arr)),float(np.nanmax(lat_arr))]
    fig=plt.figure(figsize=(6,7))
    gs=gridspec.GridSpec(3,2,width_ratios=[1,1],height_ratios=[1,1,1],wspace=0.1,hspace=hspace_val)
    for iaxis in range(6):
        ax=fig.add_subplot(gs[iaxis],projection=ccrs.Mollweide())
        # Blank last two panels
        if iaxis>=4:
            ax.set_visible(False)
            continue
        ax.set_global()
        ax.set_facecolor(cmap_list[iaxis](0))
        # 1) Get 2-D data by taking FIRST element along all leading axes
        cube_in=iris.util.squeeze(cube_list[iaxis])
        data2d=first_slice_to_2d(cube_in)
        # 2) Optional reverse/shift,longitudes AFTER we are 2-D
        if l_reverse_lat_lon_shift:
            data2d=latflip_lonshift_2d(data2d)
        # 3) Ensure orientation matches 1-D lat/lon; auto-transpose if needed
        Y,X=data2d.shape[-2],data2d.shape[-1]
        if lat_arr.size==Y and lon_arr.size==X:
            pass
        elif lat_arr.size==X and lon_arr.size==Y:
            data2d=data2d.T
            Y,X=data2d.shape[-2],data2d.shape[-1]
        else:
            raise ValueError(f"Grid mismatch for panel {iaxis}: data2d shape={data2d.shape}, len(lat_list)={lat_arr.size}, len(lon_list)={lon_arr.size}.")
        # 4) Plot
        CS=ax.imshow(data2d,cmap=cmap_list[iaxis],norm=norm_list[iaxis],transform=ccrs.PlateCarree(),extent=extent,interpolation='nearest',origin='upper')
        # 5) Colorbar
        if l_sci_format_list[iaxis]:
            CB=plt.colorbar(CS,ticks=levels_list[iaxis],shrink=cbar_shrink,orientation='horizontal',pad=cbar_label_pad,use_gridspec=True,format='%.1e')
        else:
            CB=fig.colorbar(CS,ax=ax,ticks=levels_list[iaxis],shrink=cbar_shrink,orientation='horizontal',pad=cbar_label_pad,use_gridspec=True,format='%.3g')
        # 6) fix decimals on ticks
        if l_float:
            rounded_tick_values=[f"{tick:.{float_dp_list[iaxis]}f}" for tick in CB.ax.get_xticks()]
        else:
            rounded_tick_values=CB.ax.get_xticks()
        CB.ax.set_xticklabels(rounded_tick_values)
        for label in CB.ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha('right')
        # 7) Coastlines,labels,titles
        ax.coastlines(linewidth=0.2)
        if 2<=iaxis<=3:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_label_pad)
        else:
            CB.ax.set_xlabel(cbar_units_list[iaxis],fontsize=label_fontsize,labelpad=cbar_units_pad)
        if l_sci_format_list[iaxis]:
            ax.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
        else:
            ax.ticklabel_format(axis='both')
        ax.set_title(title_list[iaxis],pad=2)
    fig.suptitle(title_list[6],fontsize=12,y=suptitle_position)
    plt.subplots_adjust(left=0.02,right=0.98,top=top_pad,bottom=bottom_pad)
    pdf.savefig(fig,dpi=300)
    plt.close()


############################
## Polar plotting functions
############################


def plot_polar(cube1, obs_lat, obs_lon, obs_var, filename, title1, levels_in, cbar_units, marker_size, southern_limit, l_show, l_save, l_sci_format, l_suppress_label):
    cmap_pos= plt.get_cmap('viridis') # The viridis colormap is recommended as being colorblind friendly.
    font_size=6
    mp.rcParams['axes.labelsize'] = font_size*0.9
    mp.rcParams['axes.linewidth'] = font_size*0.005 # 0.25 too big
    mp.rcParams['legend.fontsize'] = font_size*0.8
    mp.rcParams['xtick.labelsize'] = font_size*0.9
    mp.rcParams['axes.titlesize'] = font_size*1.2
    mp.rcParams['ytick.labelsize'] = font_size*0.2
    mp.rcParams['xtick.major.size'] = font_size*0.4
    norm_pos=BoundaryNorm(levels_in, ncolors=cmap_pos.N, clip=True)
    ## latitudes and longitudes needed to specify coordinate system for polar plots
    lat_lon_cube=deepcopy(cube1) # cube must have latitude and longitude specified
    ## Polar regridding scheme requires spatial areas, therefore the longitude and latitude coordinates must be bounded. 
    ## guess bounds then flatten - unless they exist already!
    lat_lon_cube.coord('latitude').guess_bounds()
    lat_lon_cube.coord('longitude').guess_bounds()
    lats = np.unique(lat_lon_cube.coord('latitude').bounds.flatten()) # see https://ncas-cms.github.io/cf-python/3.0.3/method/cf.Bounds.flatten.html -- numpy function
    lons = np.unique(lat_lon_cube.coord('longitude').bounds.flatten()) # which reduces dimensionality of cube bounds, so they are provided as array of unique values, rather than pairs w/ overlap
    # Plot features for label alignment
    va = 'center' # also bottom, top
    ha = 'center' # right, left
    degree_symbol=u'\u00B0'
    # for locations of (meridional/longitude) labels draw meridians and parallels
    dmeridian= 45.# spacing between meridians (N/S)
    dparallel= 10. ## spacing b/w parallels (E/W)
    num_meridian= 360./dmeridian +1.
    num_parallel= (90.-southern_limit)/dparallel +1. ## (90-60) is range of figure latitudes
    # meridian label location pairs
    lond = np.linspace(0, 360, int(num_meridian))
    latd = np.zeros(len(lond))+southern_limit
    # parallel label location pairs - select longitude: 335 for label positioning
    lond2 = 335*np.ones(len(lond))
    latd2 = np.linspace(southern_limit, 90, int(num_parallel))
    plt.figure(figsize=(11.69,8.27), dpi=300)
    # North Pole in the centre - (see https://scitools.org.uk/cartopy/docs/latest/crs/projections.html for other map projections)
    ax = plt.axes(projection=ccrs.NorthPolarStereo())
    ax.coastlines(linewidth=0.2)
    ## Specify orientation of meridian line text labels
    for (alon, alat) in zip(lond, latd):
        projx1, projy1 = ax.projection.transform_point(alon, alat, ccrs.PlateCarree())
        if alon>0 and alon<180:
            ha = 'left'
            va = 'center'
        if alon>180 and alon<360:
            ha = 'right'
            va = 'center'
        if np.abs(alon-180)<0.01:
            ha = 'center'
            va = 'bottom'
        if alon==0.:
            ha = 'center'
            va = 'top'
        if (alon<360.):
            txt =  '{0}'.format(str(int(alon)))+degree_symbol
            ax.text(projx1, projy1, txt, va=va, ha=ha, color='k',fontsize=12)
    ##specify orientation of parallel line text labels
    va, ha = 'center', 'center'
    for (alon, alat) in zip(lond2, latd2):
        projx1, projy1 = ax.projection.transform_point(alon, alat, ccrs.PlateCarree())
        txt =  '{0}'.format(str(int(alat)))+degree_symbol
        ax.text(projx1, projy1, txt, va=va, ha=ha, color='k',fontsize=12)
    ## Add meridian and parallel lines over specified ranges - match extent specified below
    gl = ax.gridlines(crs=ccrs.PlateCarree(), xlocs=np.linspace(-180, 180, int(num_meridian)), ylocs=np.linspace(int(southern_limit), 90, int(num_parallel)),linestyle="--", linewidth=1, color='k', alpha=0.5)
    # Limit plot to the Arctic, depending on what limits you put in
    ax.set_extent([-180,180,southern_limit,90], crs=ccrs.PlateCarree())
    polar_map = ax.pcolormesh(lons,lats,cube1.data,transform=ccrs.PlateCarree(),cmap=cmap_pos,norm=norm_pos)
    if l_sci_format:  ## shared colorbar
        CB= plt.colorbar(polar_map,ticks=levels_in,orientation='horizontal',shrink=0.55,pad=0.04,format='%.1e')
    else:
        CB= plt.colorbar(polar_map,ticks=levels_in,orientation='horizontal',shrink=0.55,pad=0.04)
    CB.ax.tick_params(labelsize=12)
    title=plt.title(title1,fontsize=14,pad=20)
    plt.scatter(x=obs_lon, y=obs_lat, s=marker_size, c=obs_var, cmap=cmap_pos, norm=norm_pos, marker='.', transform=ccrs.PlateCarree(), edgecolor='k', zorder=10,linewidth=0.5) ## same transform to match cube data coordinates. Lon before lat as x-coordinate
    CB.set_label(cbar_units, fontsize=10, labelpad=0.1)
    if l_suppress_label:
        for label in CB.ax.xaxis.get_ticklabels()[::2]:
            label.set_visible(False)
    if l_save:
        plt.savefig(filename+'.pdf',dpi=300,orientation='tight')
        plt.savefig(filename+'.png',dpi=300, bbox_inches="tight")
    if l_show:
        plt.show()
    plt.close()


