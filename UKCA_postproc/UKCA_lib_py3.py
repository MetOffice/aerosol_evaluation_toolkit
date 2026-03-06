# -*- coding: utf-8 -*-
"""

Code developed by Jesus Vergara Temprado and Kirsty Pringle

eejvt@leeds.ac.uk
K.Pringle@leeds.ac.uk

Aerosol modellers group
Institute for climate and atmospheric science (ICAS)
University of Leeds 2016


"""

import numpy as np
import iris
import sys
from glob import glob ## needed 
from scipy.io import netcdf
import datetime
import os
import scipy as sp
from IPython import embed
import re ## LR



def Obtain_name_from_list(str_list,string,end=0,just_one=0):
    names=[name for name in str_list if string in name]
    return names


def Obtain_name(folder,string,end=0,just_one=0):
    if folder[-1]!='/':
        folder=folder+'/'
    files_list=glob(folder+'*')
    names=Obtain_name_from_list(files_list,string)
    if end:
        names = [name for name in names if name.endswith(end)]
        #names=[name for name in names if end == name[:-len(end)]] ## redundant, possibly erroneous implementation
    if just_one and len(names)>1:
        raise NameError('more than one value of %s in %folder and just one needed'%(string,folder))
    if just_one and len(names)==1:
        raise NameError('not file founded with %s in %s'%(string,folder))
    if just_one:
        return names[0]#to return a single value instead of a list
    else:
        return names


## some poorly-defined stash items do not have long_name, etc. in testing. So, return unknown if needed.

## LR
def normalize(s: str) -> str:
    ## lowercose; replace all non-alphnumeric characters with single underscore and strip edges - for get_label adaptation
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")

## LR
#def get_label(mode_names,cube):
#    long_name = getattr(cube, 'long_name', None)
#    if long_name: 
#        label = [mode for mode in mode_names if "_"+mode.lower() in cube.long_name.lower()][0]
#        if label:
#            return label.lower()
#    return "unknown"

## Future-proofing functionality
def get_label(mode_names,cube):
    long_name = getattr(cube, 'long_name', None)
    if long_name: 
        label = normalize(long_name)
        ## check for exact match
        for mode in mode_names:
            mode_lower = normalize(mode)
            if re.search(rf"(?:^|_){re.escape(mode_lower)}(?:_|$)", label):
                return mode.lower()
        ## Check for common substring patterns
        for mode in mode_names:
            mode_lower = normalize(mode)
            if f"_{mode_lower}" in label or label.startswith(mode_lower) or label.endswith(mode_lower):
                return mode_lower
    return "unknown"

