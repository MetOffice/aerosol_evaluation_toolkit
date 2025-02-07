''' 
Set of lognormal functions for plotting aerosol size distributions
Lineage - AJones, RPrice, DPGrosvenor, KPringle and JVergara-Temprado
'''

import numpy as np
import scipy as sp
import iris

def lognormal_pdf(mean, sigma, arr):  ## as used here 'arr' is our 'diams' (diameter) values spanning range of lognormal values
    pdf = (np.exp(-(np.log(arr) - mean)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)))
    return pdf

def lognormal_volume_pdf(mean,sigma,arr): ## following AJ code /scratch/ajones/2019_APP.files/M3_DUST.files method in diameter_funcs.py/calc_dist_clsc function
    pdf_volume = (np.pi*(arr**3)/6)*(np.exp(-(np.log(arr) - mean)**2 / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi)))
    return pdf_volume

# from /home/users/lregayre/python/UKCA_postproc/UKCA_lib_py3.py
def lognormal_cumulative(N,r,rbar,sigma):
    total=(N/2)*(1+sp.special.erf(np.log(r/rbar)/np.sqrt(2)/np.log(sigma))) ## radii in m
    return total

def lognormal_cumulative_forcubes(N,r,rbar,sigma):
    total=(N/2)*(1+sp.special.erf(iris.analysis.maths.log(r/rbar)/np.sqrt(2)/np.log(sigma)))
    return total


