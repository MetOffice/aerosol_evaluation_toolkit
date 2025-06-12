'''
Set of functions to plot annual cycle for up to 20 observation locations
Either a) single model output (single, multiple or averaged years) vs observations (mean and standard deviation)
or b) multiple models vs observations (mean and standard deviation)
'''

import numpy as np
import iris
import matplotlib.backends.backend_pdf ## for saving all figures into single pdf
from matplotlib.lines import Line2D ## for log-log
import matplotlib.pyplot as plt

## Annual cycle figure for a) single model year, b) averaged model years, or c) multiple years 
## all for the same model

def annual_cycle_single_model(pdf,l_average_model_years_dictionary,model_years_dictionary,model,year_dictionaries, model_nested_dictionary, nobs, obs_data, obs_ilat_list, obs_ilon_list, obs_names_short, obs_lat, obs_lon, obs_std, latlon_string_list, l_log_y, y_min, y_max, y_ticks, y_ticklabels, y_axis_text):
    '''
    pdf must be open pdf - opened using matplotlib.backends.backend_pdf.PdfPages(filename_out)
    l_average_model_years_dictionary - a dictionary of suite_ids and l_average_model_years
    model_years_dictionary - dictionary with suite_ids and model_years (lists)
    model is the suite_id - probably from model nested dictionary
    year_dictionaries - the 2nd layer of nested dictionary (model_nested_dictionary) for specific model
    model_nested_dictionary - 3-layer dictionary of model, year, month/season and cube
    nobs - number of stations/sites (max 20) - unused axes are hidden
    obs_data - observed values
    obs_ilat_list - list of observation latitude indices N96
    obs_ilon_list - list of observation longitude indices N96
    obs_names_short - list of strings of station/platform
    obs_lat - list of actual latitudes
    obs_lon - list of actual longitudes
    obs_std - list of standard deviations of observed values
    latlon_string_list - list of strings of title-ready latitude longitude pairs (2nd line of subtitles)
    l_log_y - logical to determine if y-zis is log scale
    y_min, y_max, y_ticks, y_ticklabels, y_axis_text - features of figures
    '''
    cmap = ['#1F77B4', '#AEC7E8', '#FF7F0E', '#FFBB78', '#2CA02C', '#98DF8A', '#D62728', '#FF9896', '#9467BD', '#C5B0D5', '#8C564B', '#C49C94', '#E377C2', '#F7B6D2', '#7F7F7F', '#C7C7C7', '#BCBD22', '#DBDB8D', '#17BECF', '#9EDAE5']
    for year, month_season_dictionaries in year_dictionaries.items():
        imonth=0
        model_data_at_obs = np.zeros((nobs, 12))
        for month, cube in month_season_dictionaries.items():
            for iobs in range(nobs):
                model_data_at_obs[iobs, imonth] = model_nested_dictionary[model][year][month].data[obs_ilat_list[iobs],obs_ilon_list[iobs]]
            imonth+=1
        if l_average_model_years_dictionary[model]==True or year==model_years_dictionary[model][0]: ## either a) averaging, or b) no averaging but first year - figure needs to be defined, all content added
            fig, axs = plt.subplots(4,5,figsize=(15,8))
            plt.subplots_adjust(hspace=0.55, wspace=0.1)
            if l_average_model_years_dictionary[model]==True:
                fig.suptitle(model+' '+year)
            else:
                fig.suptitle(model+' '+model_years_dictionary[model][0]+'_'+model_years_dictionary[model][-1])
            for ax, iobs, title, obs_lat_val, obs_lon_val, std in zip(axs.flatten(), range(nobs), obs_names_short, obs_lat, obs_lon, obs_std):
                ax.errorbar(np.arange(12)+0.5, obs_data[iobs], yerr=std, color='w', markeredgecolor='k', marker='o', ms=8, markeredgewidth=1.5, elinewidth=1., linestyle="None", ecolor='k', zorder=3, label='Measurements', alpha=0.5)## obs value and error
                ax.scatter(np.arange(12)+0.5, model_data_at_obs[iobs,:],c=cmap[iobs],marker='x', linewidth=2., s=40) ## plot model data
                ax.set_title(title+'\n'+latlon_string_list[iobs], fontsize=10, pad=5)
                ax.xaxis.set_tick_params(labelsize=12)
                ax.yaxis.set_tick_params(labelsize=12)
                ax.set_xticks(np.arange(1,13)-0.5)
                ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
                if l_log_y:
                    ax.set_yscale('log')
                ax.set_ylim(y_min, y_max)
                ax.set_yticks(y_ticks)
                if iobs%5 == 0:
                    ax.set_yticklabels(y_ticklabels)
                else:
                    ax.set_yticklabels([])
                if iobs < 15:
                    ax.set_xticklabels([])
                ax.set_xlim(0,12)
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_linewidth(1)
                    spine.set_edgecolor('k')
                axs[1,0].text(-0.55, -0.1, y_axis_text, transform=axs[1,0].transAxes, fontsize=14, rotation=90, va='center', ha='center') 
                axs[3,2].set_xlabel('Month', fontsize=14, labelpad=20) 
        else: ## figure already exists and will overlay additional years for spread in model values relative to obs spread
            for ax, iobs, title, obs_lat_val, obs_lon_val, std in zip(axs.flatten(), range(nobs), obs_names_short, obs_lat, obs_lon, obs_std):
                ax.scatter(np.arange(12)+0.5, model_data_at_obs[iobs,:],c=cmap[iobs],marker='x', linewidth=2., s=40) ## plot model data
    for ax in axs[nobs:]:
        ax.axis('off')
    pdf.savefig(fig,dpi=300)




## Annual cycle figure for multiple models

def annual_cycle_multiple_models(pdf, supertitle, model_nested_dictionary, nobs, obs_data, obs_ilat_list, obs_ilon_list, obs_names_short, obs_lat, obs_lon, obs_std, latlon_string_list, l_log_y, y_min, y_max, y_ticks, y_ticklabels, y_axis_text, model_marker_dictionary):
    '''
    pdf must be open pdf - opened using matplotlib.backends.backend_pdf.PdfPages(filename_out)
    supertitle is the overarching title - likely combination of model suite_ids
    nobs - number of discrete stations/sites
    obs_names_short - list of strings of station/platform
    model_nested_dictionary - 3-layer nested dictionary of model, year, month_season with cubes
    obs_data - observed values
    obs_ilat_list - list of observation latitude indices N96
    obs_ilon_list - list of observation longitude indices N96
    obs_names_short - list of strings of station/platform
    obs_lat - list of actual latitudes
    obs_lon - list of actual longitudes
    obs_std - list of standard deviations of observed values
    latlon_string_list - list of strings of title-ready latitude longitude pairs (2nd line of subtitles)
    l_log_y - logical to determine if y-zis is log scale
    y_min, y_max, y_ticks, y_ticklabels, y_axis_text - features of figures
    '''
    cmap = ['#1F77B4', '#AEC7E8', '#FF7F0E', '#FFBB78', '#2CA02C', '#98DF8A', '#D62728', '#FF9896', '#9467BD', '#C5B0D5', '#8C564B', '#C49C94', '#E377C2', '#F7B6D2', '#7F7F7F', '#C7C7C7', '#BCBD22', '#DBDB8D', '#17BECF', '#9EDAE5']
    ## Single figure initilized outside the nexted dictionary loop
    fig, axs = plt.subplots(4,5,figsize=(15,8))
    plt.subplots_adjust(hspace=0.55, wspace=0.1)
    fig.suptitle(supertitle)
    for ax, iobs, title, obs_lat_val, obs_lon_val, std in zip(axs.flatten(), range(nobs), obs_names_short, obs_lat, obs_lon, obs_std):
        ax.errorbar(np.arange(12)+0.5, obs_data[iobs], yerr=std, color='w', markeredgecolor='k', marker='o', ms=8, markeredgewidth=1.5, elinewidth=1., linestyle="None", ecolor='k', zorder=3, label='Measurements', alpha=0.5)## obs value and error
        ax.set_title(title+'\n'+latlon_string_list[iobs], fontsize=10, pad=5)
        ax.xaxis.set_tick_params(labelsize=12)
        ax.yaxis.set_tick_params(labelsize=12)
        ax.set_xticks(np.arange(1,13)-0.5)
        ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'])
        if l_log_y==1:
            ax.set_yscale('log')
        ax.set_ylim(y_min, y_max)
        ax.set_yticks(y_ticks)
        if iobs%5 == 0:
            ax.set_yticklabels(y_ticklabels)
        else:
            ax.set_yticklabels([])
        if iobs < 15:
            ax.set_xticklabels([])
        ax.set_xlim(0,12)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1)
            spine.set_edgecolor('k')
        axs[1,0].text(-0.55, -0.1, y_axis_text, transform=axs[1,0].transAxes, fontsize=14, rotation=90, va='center', ha='center') 
        axs[3,2].set_xlabel('Month', fontsize=14, labelpad=20) 
    for model,year_dictionaries in model_nested_dictionary.items():
        marker_local = model_marker_dictionary[model]    
        for year, month_season_dictionaries in year_dictionaries.items():
            imonth=0
            model_data_at_obs = np.zeros((nobs, 12))
            for month, cube in month_season_dictionaries.items():
                for iobs in range(nobs):
                    model_data_at_obs[iobs, imonth] = model_nested_dictionary[model][year][month].data[obs_ilat_list[iobs],obs_ilon_list[iobs]]
                imonth+=1
            for ax, iobs, title, obs_lat_val, obs_lon_val, std in zip(axs.flatten(), range(nobs), obs_names_short, obs_lat, obs_lon, obs_std):
                ax.plot(np.arange(12)+0.5, model_data_at_obs[iobs,:], marker=marker_local, linestyle='None', markerfacecolor='none', markeredgecolor=cmap[iobs])
    # Add one legend entry per axis
    for ax, (model, marker) in zip(axs.flatten(), model_marker_dictionary.items()):
        handle = plt.Line2D([], [], marker=marker, linestyle='None', color='k', markerfacecolor='none', markersize=8, label=model)
        ax.legend(handles=[handle], loc='upper right', frameon=False, fontsize=8)
    pdf.savefig(fig,dpi=300)






































