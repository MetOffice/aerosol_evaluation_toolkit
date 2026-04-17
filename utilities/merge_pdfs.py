#!/use/bin/python

## Merges all aerosol evaluation toolkit figures into a single PDF file 'merged_figures.pdf'
## in the user defined plot_directory sub-folder

import os
import sys
from pathlib import Path
import subprocess ## this line and next for importing utilities into python directly
import importlib.util
import re


def ensure_package(package):
    if importlib.util.find_spec(package) is None:
        subprocess.check_call(["pip","install", "--user", package])
    else:
        print(package+' is already installed')


ensure_package("reportlab") ## essential for adding bespoke pages to indicate what figure set is being viewed
ensure_package("pypdf")

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from pypdf import PdfReader, PdfWriter


## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
## skip when testing code!
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))


## TEMPORARY FOR TESTING CODE
#sys.path.append('/data/users/leighton.regayre/aerosol_evaluation')
## END TEMPORARY


from aerosol_evaluation_toolkit.utilities.read_write_save import make_path
from aerosol_evaluation_toolkit.utilities.get_lat_lon import * ## latitude and longitude indices from actual lat/lon values read from observation files
from aerosol_evaluation_toolkit.plotting_functions.maps import *  ## maps of various configurations, scatterplots, etc.
from aerosol_evaluation_toolkit.utilities.read_namelist_mod import read_namelist ## Read namelist dictionary using path
from aerosol_evaluation_toolkit.utilities.os_functions import search_for_file_with_string ## search directory for filename containing specified string and return True/False
from aerosol_evaluation_toolkit.utilities.calculate_air_density import * # 'calc_air_density_cube', etc. - convert number mixing ratio to number concentration
from aerosol_evaluation_toolkit.utilities.calculate_mode_diameters import * ## species densities, 'calc_diameters_i_mode_setup_X', etc.
from aerosol_evaluation_toolkit.utilities.calculate_mode_number_concentration import * ## 'calc_N_conc_i_mode_setup_X' function to calculate number concentrations (cm-3) per mode
from aerosol_evaluation_toolkit.utilities.lognormal_functions import * ## for size distributions and N3, N50, etc.
from aerosol_evaluation_toolkit.utilities.calculate_N_conc_greater_than_X import * ## NSD, N3, N30, N50
from aerosol_evaluation_toolkit.utilities.calculate_dust_6bin_number_concentration import * ## number concentration (cm-3) of dust 
from aerosol_evaluation_toolkit.UKCA_postproc import UKCA_lib_py3 as ukl ## UKCA library function to locate filenames with long-version stash identifiers (in soft, symbolic links)
from aerosol_evaluation_toolkit.utilities.process_model_and_obs_data import * ## get_model_year_str, dictionary_initialization, obs_station_subsets, obs_station_data_compilation, average_obs_w_proportion, calculate_model_multiyear_mean, average_model_years, calculate_station_error_metrics_all_models, calculate_station_error_metrics_all_models_ignore_month_season, regrid_cube
from aerosol_evaluation_toolkit.plotting_functions.colorbar_automate import * ## get_cbar_limits, get, power_space, round_for_colorbar_limits, power_trigger functions, assign_power_divergent, assign_power_unidirectional, get_min_max_from_nested_dictionary, get_two_sets_min_mix_from_nested_dictionary, minimum_median_season_month_values_from_nested_dictionary, get_colorbar_ticks_months_only, get_colorbar_ticks (for seasons/months), round_to_2_sig_figs_or_2_non_zero


def main():
    # Read in the namelist dictionary - user based information - necessary to identfy output location
    work_dir = 'aerosol_evaluation_toolkit'  ## path relative to github_root_dir
    namelist_prefix_dir = 'namelists'
    namelist_str = 'namelist_aerosol_evaluation_toolkit_symbolic_link' ## the soft, symbolic link - will remain unchanged by the user (.py omitted)
    (namelist_outputs) = read_namelist(work_dir,namelist_prefix_dir,namelist_str) ## Function local to aerosol_evaluation_toolkit, reads user-defined specifications 
    github_root_path = namelist_outputs['github_root_path'][0] ## location of github repository, used as base to locate observational data (from repository)
    model_version = namelist_outputs['model_version']  ## list of free text elements describing suite(s)
    model_paths = namelist_outputs['model_paths'] ## list of paths to model directories where monthly mean data stored (location of soft, symbolic links)
    suite_ids = namelist_outputs['suite_ids'] ## list of model suite-id names
    nmodels = len(model_paths)
    model_years = namelist_outputs['model_years'] ## list of list(s) of model years to be processed for each model
    suite_ids = namelist_outputs['suite_ids'] ## list of model suite-id names
    root_plot_path = namelist_outputs['root_plot_path'][0] ## any path user has write access to - where sub-directories will be made and figures stored
    filename_out_user = namelist_outputs['merged_figure_filename'][0]
    for model_name_local,model_version_local in zip(suite_ids,model_version):
        try:
            model_file_names_combined
        except:
            model_file_names_combined = model_name_local+'_'+model_version_local
        else:
            model_file_names_combined += '_AND_'+model_name_local+'_'+model_version_local
    plot_dir = root_plot_path+'/evaluation_figures/'+model_file_names_combined+'/'
    ## define patterns to search for - will compile all files with these strings in filenames into merged.pdf file
    patterns = ["AOD", "N3_", "N30", "N50", "species_so4", "species_OC", "species_BC", "species_dust", "NSD", "species_no3", "species_nh4"]  # order matters
    filename_out = f"{plot_dir}/{filename_out_user}"
    if os.path.exists(filename_out):
        os.remove(filename_out)
    ## take a walk and find all files with names that match string patterns
    matched_files = []
    for pattern in patterns:
        for root, _, files in os.walk(plot_dir):
            for file in sorted(files):
                if pattern in file and file.endswith(".pdf"):
                    matched_files.append((pattern,os.path.join(root, file)))
    ## count length of each file
    current_pattern = None
    page_count_list = []
    page_count_total = 0
    for pattern, pdf in matched_files:
        page_count = count_pdf_pages(pdf)
        if pattern==current_pattern:
            page_count_total += page_count
        else: ## update totals list and restart counter
            page_count_list.append(page_count_total) ## includes first pass, so remove later
            page_count_total = page_count
            current_pattern = pattern
    page_count_list.append(page_count_total) ## final set
    page_count_list = page_count_list[1:]
    ## add files that match pattern to merged file, with title pages (created here)
    writer = PdfWriter()
    current_pattern = None
    pattern_index=0
    start_page = '1' ## includes title page in count (starting at 1 for gv)
    end_page = str(int(int(start_page)+page_count_list[pattern_index]))
    for pattern, pdf in matched_files:
        if pattern != current_pattern: ## add title page
            if current_pattern!=None: ## update start and end page indices
                pattern_index+=1
                start_page = str(int(int(end_page)+1))
                end_page = str(int(int(start_page)+page_count_list[pattern_index]))
            if pattern=='NSD':  
                pattern_text='Aerosol number\n size distribution'
            elif pattern=='species_so4':  
                pattern_text='Sulfate (SO_4))\n mass concentration'
            elif pattern=='species_no3':
                pattern_text='Nitrate (NO_3)\n mass concentration'
            elif pattern=='species_nh4':
                pattern_text='Ammonium (NH_4)\n mass concentration'
            elif pattern=='species_OC':  
                pattern_text='Organic Carbon (OC)\n mass concentration'
            elif pattern=='species_BC':  
                pattern_text='Black Carbon (BC)\n mass concentration'
            elif pattern=='species_dust':  
                pattern_text='Dust\n mass concentration'
            elif pattern=='N3_':  
                pattern_text='Aerosol >= 3 nm\n diameter (N_3)\n number concentration'
            elif pattern=='N30':  
                pattern_text='Aerosol >= 30 nm\n diameter (N_30)\n number concentration'
            elif pattern=='N50':  
                pattern_text='Aerosol >= 50 nm\n diameter (N_50)\n number concentration'
            elif pattern=='AOD':  
                pattern_text='Aerosol Optical\n Depth (AOD)'
            else:
                pattern_text = pattern
            title_page_filename = f"{plot_dir}/{pattern}_title_page.pdf"
            title_text = f"{pattern_text}\n \nPages {start_page} to {end_page}"
            create_title_page(title_text,title_page_filename)
            reader = PdfReader(title_page_filename)
            for page in reader.pages:
                writer.add_page(page)
            os.remove(title_page_filename)
            current_pattern = pattern
        reader = PdfReader(pdf)
        print(f"Adding: {pdf}")
        for page in reader.pages:
            writer.add_page(page)
    with open(filename_out, "wb") as f: # w==write and b==binary
        writer.write(f)




## Function to read page length of pdf

def count_pdf_pages(file_path):
    reader = PdfReader(file_path)
    return len(reader.pages)


## Function to create additional title pages indicating figure set to be viewed next

def create_title_page(text, filename):
    newpage = canvas.Canvas(filename, pagesize=A4)
    width, height = A4
    newpage.setFont("Helvetica-Bold", 48)
    lines = text.split('\n')
    line_height = 60 ## spacing between lines of text if needed
    y_value = height / 2.0 + (line_height * (len(lines) - 1) / 2) ## centred, calculate lines*height of lines and centre these as well
    for line in lines:
        newpage.drawCentredString(width / 2.0, y_value, line)
        y_value -= line_height
    newpage.save()



def text_subscripts_to_unicode(s):
    subscript_map = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    return re.sub(r"\$\s*([A-Za-z]+)_\{(\d+)\}\s*\$",lambda m: m.group(1) + m.group(2).translate(subscript_map),s)



if __name__ == "__main__": #If called from the command line as a script then run the "main" function
        main()

