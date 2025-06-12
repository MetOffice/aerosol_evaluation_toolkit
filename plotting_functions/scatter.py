'''
Functions to create scatter plots of observed and model values
'''

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf ## for saving all figures into single pdf
from matplotlib.lines import Line2D ## for log-log

def scatter_obs_model(pdf, obs_values, model_values, l_log_scale, color_list, unique_color_list, region_name_list, ax_min, ax_max, obs_text, model_units, title):
    '''
    Create a scatterplot of observed vs model values - possibly on log scale
    with 1:1 line and additional guide lines
    Legend based on region names/colors
    ### variables
    pdf is an open pdf file - opened with matplotlib.backends.backend_pdf.PdfPages(filename_out)
    obs_values, model_values - lists of the same length
    unique_color_list, color_list, region_name_list - lists of the same length (non-repetitive / unique) - color_list for scatter, unique_color_list for legend
    '''
    fig = plt.figure(figsize=(10, 6))
    scatter = plt.scatter(obs_values, model_values, c=color_list, alpha=0.7, marker='o')
    if l_log_scale:
        plt.xscale('log')
        plt.yscale('log')
    plt.xlim(ax_min, ax_max)
    plt.ylim(ax_min, ax_max)
    # 1:1 line and surrounding interval with dashed lines
    if l_log_scale:
        x = np.logspace(np.log10(ax_min),np.log10(ax_max),100)
        plt.plot(x, x, 'k-') 
        plt.plot(x, 3*x, 'k--')
        plt.plot(x, x/3, 'k--')
    else:
        x = np.linspace(ax_min, ax_max, 100)
        plt.plot(x, x, 'k-') 
        plt.plot(x, 2*x, 'k--')
        plt.plot(x, x/2, 'k--')
    plt.xlabel('Observed '+obs_text, fontsize=12)
    plt.ylabel('Model Values '+model_units,fontsize=12)
    plt.title(title, fontsize=14)
    legend_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=unique_color_list[i], markersize=10, label=region) for i, region in enumerate(region_name_list)]
    plt.legend(handles=legend_handles,fontsize=12)
    plt.grid(True, which="both", ls="--")
    pdf.savefig(fig,dpi=300)

















