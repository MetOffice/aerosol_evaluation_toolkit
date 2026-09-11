#!/use/bin/python

## Pre-check of file creation b/c some suites will not have used all aerosol-related STASH
## User will need to review output from this step, so should be run prior to DRIVER script

## run from command line with $1 for suite id
## e.g. > python pre_check_stash.py
## and will summarise details of any missing stash items (due to suite setup or extraction errors)
## uses namelist options for suite ids and model years
## Additional arguments $1, $2 and $3 are names of full, summarized and exceptions to stash error files (default .txt filenames exist)



import numpy as np
import sys
import os
import glob
import re
from collections import defaultdict
from collections import OrderedDict
from pathlib import Path

## add parent of 'aerosol_evaluation_toolkit' to sys.path for easy relative import
current_path = Path(__file__).resolve()
for parent in current_path.parents:
    if (parent / 'aerosol_evaluation_toolkit').is_dir(): ## directory is the parent of the 'aerosol_evaluation_toolkit' directory
        sys.path.append(str(parent))


## TEMPORARY FOR TESTING CODE
#sys.path.append('/data/users/leighton.regayre/aerosol_evaluation/')
#stash_error_file = "stash_error_full.txt"
#stash_error_summary_file = "stash_error_summary.txt"
#stash_exceptions_file = "stash_exceptions.txt"
# to use above, need to change 'from ..aerosol_evaluation_toolkit.' to 'from aerosol_evaluation_toolkit.'
## END TEMPORARY



from aerosol_evaluation_toolkit.utilities.read_namelist_mod import read_namelist ## Read namelist dictionary using path



def main():
    # Read in the namelist dictionary - user based information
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
    mode_setups = namelist_outputs['i_mode_setup'] ## indices matching i_mode_setup - used to remove model from figures if solinsol (i_mode_setup==11)
    month_list = ['jan','feb','mar','apr','may','jun','jul','aug','sep','oct','nov','dec']
    stash_error_path = namelist_outputs['pre_check_path']
    stash_error_path_file = stash_error_path+'/'+stash_error_file
    stash_error_summary_path_file = stash_error_path+'/'+stash_error_summary_file
    stash_exceptions_path_file = stash_error_path+'/'+stash_exceptions_file
    if os.path.exists(stash_error_path_file):
        os.remove(stash_error_path_file)
    if os.path.exists(stash_error_summary_path_file):
        os.remove(stash_error_summary_path_file)
    if os.path.exists(stash_exceptions_path_file):
        os.remove(stash_exceptions_path_file)
    ## CHECK AIR DENSITY for SO4 (needed for many scripts, so repeat b/c i_mode_setup dependent)
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of atmospheric state STASH needed for plot_species_SO4_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_SO4_vs_GASSP_EMEP_CASTNET_map.py"
        stash_list=["m01s00i004","m01s00i010","m01s00i408"]
        stash_long_name_list = ["potential_temperature", "air_pressure", "specific_humidity"]
        error_message = f"Potential temperature, air pressure and specific humidity all needed to convert MMR to concentration ***{function_name}*** so do not use for "
        for istash, stash in enumerate (stash_list):
            stash_long_name = stash_long_name_list[istash]
            error_local = stash_check(model_paths, model_years, month_list, suite_ids, stash, stash_long_name, function_name, error_message, stash_error_path_file)
    ## CHECK AIR DENSITY for OC and BC
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of atmospheric state STASH needed for plot_species_OC_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_OC_vs_GASSP_map.py and plot_species_BC_vs_GASSP_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup != '11': ###### all OC modes consistent elsewhere
                stash_list=["m01s00i004","m01s00i010","m01s00i408"]
                stash_long_name_list = ["potential_temperature", "air_pressure", "specific_humidity"]
                error_message = f"Potential temperature, air pressure and specific humidity all needed to convert MMR to concentration ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file) # note lists embedded here
            else: ## a model with i_mode_setup == 11
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{suite_ids[imodel]} has i_mode_setup==11 (sol/insol) so has no OC/BC which means atmospheric state STASH won't be needed for {suite_ids[imodel]} in ***{function_name}***")
                    exceptions_file.flush()
    ## CHECK AIR DENSITY for NO3 and NH4
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of atmospheric state STASH needed for plot_species_NO3_vs_GASSP_EMEP_CASTNET_map.py and plot_species_NH4_vs_GASSP_EMEP_CASTNET_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_NO3_vs_GASSP_EMEP_CASTNET_map.py and plot_species_NH4_vs_GASSP_EMEP_CASTNET_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup == '10' or mode_setup == '12': #### only mode setups to treat nitrate
                stash_list=["m01s00i004","m01s00i010","m01s00i408"]
                stash_long_name_list = ["potential_temperature", "air_pressure", "specific_humidity"]
                error_message = f"Potential temperature, air pressure and specific humidity all needed to convert MMR to concentration ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file) # note lists embedded here
            else: ## a model with i_mode_setup value not aligned to nitrate
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{suite_ids[imodel]} has i_mode_setup!=10/12 so has no nitrate scheme which means atmospheric state STASH won't be needed for {suite_ids[imodel]} in ***{function_name}***")
                    exceptions_file.flush()
    ## CHECK SO4 STASH
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of MMR STASH needed for plot_species_SO4_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_SO4_vs_GASSP_EMEP_CASTNET_map.py"
        stash_list=["m01s34i102","m01s34i104","m01s34i108","m01s34i114"]
        stash_long_name_list = ["sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation","sulfuric_acid_in_soluble_coarse"]
        error_message = f"All sulfuric acid mode concentrations are needed for ***{function_name}*** so do not use for "
        for istash, stash in enumerate (stash_list):
            stash_long_name = stash_long_name_list[istash]
            error_local = stash_check(model_paths, model_years, month_list, suite_ids, stash, stash_long_name, function_name, error_message, stash_error_path_file)
    ## CHECK OC STASH - some i_mode_setup dependence, so model_paths, model_years structure altered from above for multiple calls
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of MMR STASH needed for plot_species_OC_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_OC_vs_GASSP_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup != '11': ###### all OC modes consistent for other mode setup values
                stash_list=["m01s34i106","m01s34i110","m01s34i116","m01s34i121","m01s34i126"]
                stash_long_name_list = ["particulate_organic_matter_in_soluble_aitken", "particulate_organic_matter_in_soluble_accumulation", "particulate_organic_matter_in_soluble_coarse", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation"] # note nuc_sol last
                error_message = f"All OC mode concentrations are needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else: ## a model with i_mode_setup == 11
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{suite_ids[imodel]} has i_mode_setup==11 (sol/insol) so has no OC but ***{function_name}*** deals with this so can be run as normal - though if this is the only model, there is no benefit")
                    exceptions_file.flush()
    ## CHECK BC STASH - some i_mode_setup dependence
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of MMR STASH needed for plot_species_BC_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_BC_vs_GASSP_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup != '11': ###### all BC modes consistent for other mode setup values
                stash_list=["m01s34i105","m01s34i109","m01s34i115","m01s34i120"]
                stash_long_name_list = ["black_carbon_in_soluble_aitken", "black_carbon_in_soluble_accumulation", "black_carbon_in_soluble_coarse", "black_carbon_in_insoluble_aitken"]
                error_message = f"All BC mode concentrations are needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else: ## a model with i_mode_setup == 11
                stash_exceptions_path_file(f"{suite_ids[imodel]} has i_mode_setup==11 (sol/insol) so has no BC but ***{function_name}*** deals with this so can be run as normal - though if this is the only model, there is no benefit")
    ## CHECK NO3 STASH - some i_mode_setup dependence
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of MMR STASH needed for plot_species_NO3_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_NO3_vs_GASSP_EMEP_CASTNET_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup == '10' or mode_setup == '12': ###### mode setups with nitrate
                stash_list=["m01s34i136"] ## check nuc_sol as not always written out and contributes little mass
                stash_long_name_list = ["particulate_ammonium_nitrate_in_soluble_nucleation"]
                error_message = f"Nucleation soluble NO3 mode concentrations not strictly needed for ***{function_name}*** but consider interpretation! "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                stash_list=["m01s34i137","m01s34i138","m01s34i139","m01s34i250", "m01s34i251"]
                stash_long_name_list = ["particulate_ammonium_nitrate_in_soluble_aitken", "particulate_ammonium_nitrate_in_soluble_accumulation", "particulate_ammonium_nitrate_in_soluble_coarse", "particulate_inorganic_nitrate_in_soluble_accumulation", "particulate_inorganic_nitrate_in_soluble_coarse"]
                error_message = f"All larger NO3 and NaNO3 mode concentrations are needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else: ## a model with i_mode_setup != 10 or 12
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{suite_ids[imodel]} has i_mode_setup!=10 or 12 so has no nitrate scheme, so can be ignored")
                    exceptions_file.flush()
    ## CHECK NO3 STASH - some i_mode_setup dependence
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of MMR STASH needed for plot_species_NH4_vs_GASSP_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_species_NH4_vs_GASSP_EMEP_CASTNET_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup == '10' or mode_setup == '12': ###### mode setups with nitrate
                stash_list=["m01s34i132"] ## check nuc_sol as not always written out and contributes little mass
                stash_long_name_list = ["particulate_ammonium_in_soluble_nucleation"] ## NH4 - particulate ammonium: component of ammonium nitrate with positive ions (inorganic)
                error_message = f"Nucleation soluble NH4 mode concentrations not strictly needed for ***{function_name}*** but consider interpretation! "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                stash_list=["m01s34i133","m01s34i134","m01s34i135"]
                stash_long_name_list = ["particulate_ammonium_in_soluble_aitken", "particulate_ammonium_in_soluble_accumulation", "particulate_ammonium_in_soluble_coarse"]
                error_message = f"All NH4 larger mode concentrations are needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else: ## a model with i_mode_setup != 10 or 12
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{suite_ids[imodel]} has i_mode_setup!=10 or 12 so has no nitrate scheme, so can be ignored")
                    exceptions_file.flush()
    ## CHECK AOD STASH - some i_mode_setup dependence
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of MMR STASH needed for plot_AOD_vs_AERONET_map.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_AOD_vs_AERONET_map.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = mode_setups[imodel]
            if mode_setup != '8' and mode_setup != '11' and mode_setup!= '12': ###### mode setup 2 or 10 - identical modes, so same AOD requirements
                stash_list=["m01s02i285","m01s02i300","m01s02i301","m01s02i302", "m01s02i303"]
                stash_long_name_list = ["dust_AOD", "aitsol_AOD", "accsol_AOD", "corsol_AOD", "aitins_AOD"]
                error_message = f"AOD from dust and modes needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='8': ## dust is modal and use 7 modes (skipping nucsol AOD) - all ins modes (except sup)
                stash_list=["m01s02i300","m01s02i301","m01s02i302", "m01s02i303", "m01s02i304", "m01s02i305"]
                stash_long_name_list = ["aitsol_AOD", "accsol_AOD", "corsol_AOD", "aitins_AOD", "accins_AOD", "corins_AOD"]
                error_message = f"AOD from all modes needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='11': ## dust is modal but only 6 modes (skipping nucsol_AOD here) - insoluble are accumulation and coarse
                stash_list=["m01s02i300","m01s02i301","m01s02i302", "m01s02i304", "m01s02i305"]
                stash_long_name_list = ["aitsol_AOD", "accsol_AOD", "corsol_AOD", "accins_AOD", "coarins_AOD"]
                error_message = f"AOD from all modes needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else: ## mode_setup==12 so dust is modal and using 8 modes (again skipping nucsol_AOD here) - insoluble are accumulation, coarse and supercoarse
                stash_list=["m01s02i300","m01s02i301","m01s02i302", "m01s02i304", "m01s02i305", "m01s02i306"]
                stash_long_name_list = ["aitsol_AOD", "accsol_AOD", "corsol_AOD", "accins_AOD", "corins_AOD", "supins_AOD"]
                error_message = f"AOD from all modes needed for ***{function_name}*** so do not use for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
    ## check N_x related stash
    ## aerosol_size_distribution.py (BELOW) will be identical without the pre-check for specific number concentration  stash
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of number concentration STASH - not needed but will significantly speed up plot_N_x_vs_GASSP_map.py and increase accuracy \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_N_x_vs_GASSP_map.py"
        for imodel, model_path in enumerate(model_paths):
            stash_list=["m01s38i437","m01s38i700","m01s38i701"]
            stash_long_name_list = ["aerosol_number_concentration_diameter_larger_than_3nm","aerosol_number_concentration_diameter_larger_than_30nm","aerosol_number_concentration_diameter_larger_than_50nm"]
            error_message = f"Calculation of number concentrations in ***{function_name}*** (essential for basic aerosol evaluation) slows down the toolkit (still works) but in future consider writing STASH m01s38i437, 700 and 701 which will speed up the process and increase accuracy of model-to-obs comparisons for "
            error_count_new_N_conc_stash = 0
            for istash, stash in enumerate (stash_list):
                stash_long_name = stash_long_name_list[istash]
                error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                error_count_new_N_conc_stash += error_local
            ## check mode specific values - needed if above stash are not written 
            mode_setup = str(mode_setups[imodel]).strip()
            if error_count_new_N_conc_stash > 0.5: ## at least one of the required N3, N30 and N50 diagnostics is missing
                if mode_setup=='2':
                    stash_list=["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s00i431", "m01s00i432", "m01s00i433", "m01s00i434", "m01s00i435", "m01s00i436"]
                    stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "division_1_dry_aerosol_in_air", "division_2_dry_aerosol_in_air", "division_3_dry_aerosol_in_air", "division_4_dry_aerosol_in_air", "division_5_dry_aerosol_in_air", "division_6_dry_aerosol_in_air"]
                    error_message = f"If any of m01s38i437, 700 and 701 are missing (above warning) then ***{function_name}*** will be slow because it will have to calculate using mode number concentrations and species concentrations per mode (for diameter) and dust bins but missing stash for "
                    for istash, stash in enumerate (stash_list):
                        stash_long_name = stash_long_name_list[istash]
                        error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                elif mode_setup=='8': ## dust is modal and use 7 modes (skipping nucsol AOD) - all ins modes (except sup)
                    stash_list = ["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i122", "m01s34i124", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s34i123", "m01s34i125"]
                    stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "accins_nmr", "corins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "dust_in_insoluble_accumulation", "dust_in_insoluble_coarse"]
                    error_message = f"If any of m01s38i437, 700 and 701 are missing (above warning) then ***{function_name}*** will have to calculate using mode number concentrations and species concentrations per mode (for diameter) but missing stash for "
                    for istash, stash in enumerate (stash_list):
                        stash_long_name = stash_long_name_list[istash]
                        error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                elif mode_setup=='10':
                    stash_list=["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s34i137", "m01s34i138", "m01s34i139", "m01s00i431", "m01s00i432", "m01s00i433", "m01s00i434", "m01s00i435", "m01s00i436"]
                    stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "nitrate_in_soluble_aitken", "nitrate_in_soluble_accumulation", "nitrate_in_soluble_coarse", "division_1_dry_aerosol_in_air", "division_2_dry_aerosol_in_air", "division_3_dry_aerosol_in_air", "division_4_dry_aerosol_in_air", "division_5_dry_aerosol_in_air", "division_6_dry_aerosol_in_air"]
                    error_message = f"If any of m01s38i437, 700 and 701 are missing (above warning) then ***{function_name}*** will have to calculate using mode number concentrations and species concentrations per mode (for diameter) and dust bins but missing stash for "
                    for istash, stash in enumerate (stash_list):
                        stash_long_name = stash_long_name_list[istash]
                        error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                elif mode_setup=='11': ## dust is modal but only 6 modes (skipping nucsol_AOD here) - insoluble are accumulation and coarse
                    stash_list = ["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i122", "m01s34i124", "m01s34i102", "m01s34i104", "m01s34i108", "m01s34i114", "m01s34i123", "m01s34i125"]
                    stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "accins_nmr", "coarins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "dust_in_insoluble_accumulation", "dust_in_insoluble_coarse"]
                    error_message = f"If any of m01s38i437, 700 and 701 are missing (above warning) then ***{function_name}*** will be slow because it will have to calculate using mode number concentrations and species concentrations per mode (for diameter) but missing stash for "
                    for istash, stash in enumerate (stash_list):
                        stash_long_name = stash_long_name_list[istash]
                        error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                elif mode_setup=='12': # so dust is modal and using 8 modes (again skipping nucsol_AOD here) - insoluble are accumulation, coarse and supercoarse
                    stash_list = ["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i122", "m01s34i124", "m01s34i262", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s34i137", "m01s34i138", "m01s34i139", "m01s34i123", "m01s34i125", "m01s34i112", "m01s34i118", "m01s34i263"]
                    stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "accins_nmr", "corins_nmr", "supins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "nitrate_in_soluble_aitken", "nitrate_in_soluble_accumulation", "nitrate_in_soluble_coarse", "dust_in_insoluble_accumulation", "dust_in_insoluble_coarse", "dust_in_soluble_accumulation", "dust_in_soluble_coarse", "dust_in_insoluble_supercoarse"]
                    error_message = f"If any of m01s38i437, 700 and 701 are missing (above warning) then ***{function_name}*** will be slow because it will have to calculate using mode number concentrations and species concentrations per mode (for diameter) but missing stash for "
                    for istash, stash in enumerate (stash_list):
                        stash_long_name = stash_long_name_list[istash]
                        error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                else:
                    error_file.write(f"{mode_setup} not aligned with aerosol evaluation toolkit")
                    error_file.flush()  # <-- force write to disk now
                    with open(stash_exceptions_path_file, 'a') as exceptions_file:
                        exceptions_file.write(f"{mode_setup} not aligned with aerosol evaluation toolkit")
                        exceptions_file.flush()
    ## check aerosol_size_distribution.py related stash
    ## (very similar to above plot_N_x checks, without pre-check on specific number concentration stash)
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of species mode concentration STASH for aerosol_size_distribution.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "aerosol_size_distribution.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = str(mode_setups[imodel]).strip()
            if mode_setup=='2':
                stash_list=["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s00i431", "m01s00i432", "m01s00i433", "m01s00i434", "m01s00i435", "m01s00i436"]
                stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "division_1_dry_aerosol_in_air", "division_2_dry_aerosol_in_air", "division_3_dry_aerosol_in_air", "division_4_dry_aerosol_in_air", "division_5_dry_aerosol_in_air", "division_6_dry_aerosol_in_air"]
                error_message = f"Mode and bin concentrations and diameters needed for ***{function_name}*** "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='8': ## dust is modal and use 7 modes (skipping nucsol AOD) - all ins modes (except sup)
                stash_list = ["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i122", "m01s34i124", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s34i123", "m01s34i125"]
                stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "accins_nmr", "corins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "dust_in_insoluble_accumulation", "dust_in_insoluble_coarse"]
                error_message = f"Mode concentrations and diameters needed for ***{function_name}*** "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='10':
                stash_list=["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s34i137", "m01s34i138", "m01s34i139", "m01s00i431", "m01s00i432", "m01s00i433", "m01s00i434", "m01s00i435", "m01s00i436"]
                stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "nitrate_in_soluble_aitken", "nitrate_in_soluble_accumulation", "nitrate_in_soluble_coarse", "division_1_dry_aerosol_in_air", "division_2_dry_aerosol_in_air", "division_3_dry_aerosol_in_air", "division_4_dry_aerosol_in_air", "division_5_dry_aerosol_in_air", "division_6_dry_aerosol_in_air"]
                error_message = f"Mode and bin concentrations and diameters needed for ***{function_name}*** "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='11': ## dust is modal but only 6 modes (skipping nucsol_AOD here) - insoluble are accumulation and coarse
                stash_list = ["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i122", "m01s34i124", "m01s34i102", "m01s34i104", "m01s34i108", "m01s34i114", "m01s34i123", "m01s34i125"]
                stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "accins_nmr", "coarins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "dust_in_insoluble_accumulation", "dust_in_insoluble_coarse"]
                error_message = f"Mode concentrations and diameters needed for ***{function_name}*** "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='12': # so dust is modal and using 8 modes (again skipping nucsol_AOD here) - insoluble are accumulation, coarse and supercoarse
                stash_list = ["m01s34i101", "m01s34i103", "m01s34i107", "m01s34i113", "m01s34i119", "m01s34i122", "m01s34i124", "m01s34i262", "m01s34i102", "m01s34i104", "m01s34i105", "m01s34i106", "m01s34i108", "m01s34i109", "m01s34i110", "m01s34i111", "m01s34i114", "m01s34i115", "m01s34i116", "m01s34i117", "m01s34i120", "m01s34i121", "m01s34i126", "m01s34i137", "m01s34i138", "m01s34i139", "m01s34i123", "m01s34i125", "m01s34i112", "m01s34i118", "m01s34i263"]
                stash_long_name_list = ["nucsol_nmr", "aitsol_nmr", "accsol_nmr", "corsol_nmr", "aitins_nmr", "accins_nmr", "corins_nmr", "supins_nmr", "sulfuric_acid_in_soluble_nucleation", "sulfuric_acid_in_soluble_aitken", "black_carbon_in_soluble_aitken", "particulate_organic_matter_in_soluble_aitken", "sulfuric_acid_in_soluble_accumulation", "black_carbon_in_soluble_accumulation", "particulate_organic_matter_in_soluble_accumulation", "seasalt_in_soluble_accumulation", "sulfuric_acid_in_soluble_coarse", "black_carbon_in_soluble_coarse", "particulate_organic_matter_in_soluble_coarse", "seasalt_in_soluble_coarse", "black_carbon_in_insoluble_aitken", "particulate_organic_matter_in_insoluble_aitken", "particulate_organic_matter_in_soluble_nucleation", "nitrate_in_soluble_aitken", "nitrate_in_soluble_accumulation", "nitrate_in_soluble_coarse", "dust_in_insoluble_accumulation", "dust_in_insoluble_coarse", "dust_in_soluble_accumulation", "dust_in_soluble_coarse", "dust_in_insoluble_supercoarse"]
                error_message = f"Mode concentrations and diameters needed for ***{function_name}*** "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else:
                error_file.write(f"{mode_setup} not aligned with aerosol evaluation toolkit")
                error_file.flush()  # <-- force write to disk now
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{mode_setup} not aligned with aerosol evaluation toolkit")
                    exceptions_file.flush()
    ## check plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter.py related stash
    ## mode/bin distinction
    with open(stash_error_path_file, 'a') as error_file:
        error_file.write(f"\n ##################################################################################################### \n")
        error_file.write(f"\n Checking existence of total dust concentration STASH - not needed but will significantly speed up plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter.py \n")
        error_file.flush()  # <-- force write to disk now
        function_name = "plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter.py"
        for imodel, model_path in enumerate(model_paths):
            mode_setup = str(mode_setups[imodel]).strip()
            if mode_setup=='2' or mode_setup=='10': ## CLASSIC dust, so check for total, then check for bin concentrations if needed
                stash_list=["m01s17i257"] ## check for dust total stash
                stash_long_name_list = ["total_dust_concentration"]
                error_message = f"Calculation of CLASSIC dust concentration in ***{function_name}*** (essential for basic aerosol evaluation) slows down the toolkit (still works) but in future consider writing STASH m01s17i257 which will speed up "
                error_count_new_N_conc_stash = 0
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                    error_count_new_N_conc_stash += error_local
                ## check mode specific values - needed if above stash are not written 
                if error_count_new_N_conc_stash > 0.5: ## at least one of the required N3, N30 and N50 diagnostics is missing
                    ## Check air density for case where CLASSIC and total concentration STASH not available 
                    ## CHECK AIR DENSITY for DUST (needed for many scripts, so repeat b/c i_mode_setup dependent)
                    with open(stash_error_path_file, 'a') as error_file:
                        error_file.write(f"\n ##################################################################################################### \n")
                        error_file.write(f"\n Checking existence of atmospheric state STASH needed for plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter.py \n")
                        error_file.flush()  # <-- force write to disk now
                        function_name = "plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter.py"
                        stash_list=["m01s00i004","m01s00i010","m01s00i408"]
                        stash_long_name_list = ["potential_temperature", "air_pressure", "specific_humidity"]
                        error_message = f"Potential temperature, air pressure and specific humidity all needed to convert MMR to concentration ***{function_name}*** so do not use for "
                        for istash, stash in enumerate (stash_list):
                            stash_long_name = stash_long_name_list[istash]
                            error_local = stash_check(model_paths, model_years, month_list, suite_ids, stash, stash_long_name, function_name, error_message, stash_error_path_file)
                    stash_list = ["m01s00i431", "m01s00i432", "m01s00i433", "m01s00i434", "m01s00i435", "m01s00i436"]
                    stash_long_name_list = ["mass_fraction_of_dust_ukmo_division_1_dry_aerosol_in_air", "mass_fraction_of_dust_ukmo_division_2_dry_aerosol_in_air", "mass_fraction_of_dust_ukmo_division_3_dry_aerosol_in_air", "mass_fraction_of_dust_ukmo_division_4_dry_aerosol_in_air", "mass_fraction_of_dust_ukmo_division_5_dry_aerosol_in_air", "mass_fraction_of_dust_ukmo_division_6_dry_aerosol_in_air"]
                    error_message = f"When CLASSIC dust total concentration m01s17i257 is missing (above warning) then ***{function_name}*** will be slow because it will have to calculate using bin number concentrations, but missing stash for "
                    for istash, stash in enumerate (stash_list):
                        stash_long_name = stash_long_name_list[istash]
                        error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='8': # modal, but limited - 2 versions of stash available (diagnostic - uses prog on each t/step; kg m-3) and prognostic (less accurate; MMR)
                stash_list = ["m01s34i112", "m01s34i118", "m01s34i123", "m01s34i125"]
                stash_long_name_list = ["mass_concentration_dust_acc_sol", "mass_concentration_dust_cor_sol", "mass_concentration_dust_acc_ins", "mass_concentration_dust_cor_ins"]
                error_message = f"Modal dust concentrations needed for ***{function_name}***, iff corresponding section 38 diagnostics not available (CHECK e.g. 38500-503) but missing stash for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
                stash_list = ["m01s38i500", "m01s38i501", "m01s38i502", "m01s38i503"]
                stash_long_name_list = ["mass_concentration_dust_acc_sol", "mass_concentration_dust_cor_sol", "mass_concentration_dust_acc_ins", "mass_concentration_dust_cor_ins"]
                error_message = f"Modal dust concentrations needed for ***{function_name}***, but missing stash for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='11': # modal, sol/insol so all dust insol
                stash_list = ["m01s38i502", "m01s38i503"]
                stash_long_name_list = ["mass_concentration_dust_acc_ins", "mass_concentration_dust_cor_ins"]
                error_message = f"Modal dust concentrations needed for ***{function_name}***, but missing stash for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            elif mode_setup=='12': # modal, - all dust modes
                stash_list = ["m01s38i500", "m01s38i501", "m01s38i502", "m01s38i503", "m01s38i696"] ## no conversion from MMR to concentration required!
                stash_long_name_list = ["mass_concentration_dust_acc_sol", "mass_concentration_dust_cor_sol", "mass_concentration_dust_acc_ins", "mass_concentration_dust_cor_ins", "mass_concentration_dust_sup_ins"]
                error_message = f"Modal dust concentrations needed for ***{function_name}***, but missing stash for "
                for istash, stash in enumerate (stash_list):
                    stash_long_name = stash_long_name_list[istash]
                    error_local = stash_check([model_paths[imodel]], [model_years[imodel]], month_list, [suite_ids[imodel]], stash, stash_long_name, function_name, error_message, stash_error_path_file)
            else:
                error_file.write(f"{mode_setup} not aligned with aerosol evaluation toolkit")
                error_file.flush()  # <-- force write to disk now
                with open(stash_exceptions_path_file, 'a') as exceptions_file:
                    exceptions_file.write(f"{mode_setup} not aligned with aerosol evaluation toolkit")
                    exceptions_file.flush()
    summarize_missing_stash(stash_error_path_file, stash_error_summary_path_file)





def stash_check(model_paths, model_years, month_list, suite_ids, stash, stash_long_name, function_name, error_message, error_file):
    ## model_paths will be list, even if 1 element
    ## model_years will be list of lists - same length as model_paths
    with open(error_file, 'a') as f:
        for imodel,model_path in enumerate(model_paths):
            for iyear,model_year in enumerate(model_years[imodel]):
                for imonth,month in enumerate(month_list):
                    filepath_model_month = model_path +'/'+model_year+'/'+model_year+month+'/'
                    local_files = glob.glob(f"{filepath_model_month}*{stash}*")
                    if not(local_files):
                        f.write(f"\n STASH WARNING: File {filepath_model_month}/*{stash}* not detected for {suite_ids[imodel]} {model_year} {month} \n")
                        ## check on mode setup availability of stash before printing warnings
                        f.write(f"{error_message} {suite_ids[imodel]}")
                        error_flag=1
                    else:
                        error_flag=0
    return(error_flag)




def summarize_missing_stash_archive(filename_in, filename_out):
    """
    Parse logfile with STASH WARNING entries and block separators marked with '#####'.
    Group entries by (suite_id, stash_item) and preserve block structure.
    Write a structured summary to filename_out.
    """
    with open(filename_out, 'a') as file_out:
        file_out.write(f"Summary of missing stash and affected scipts:\n\n")
    # Group by suite_id and stash_item
    summary = defaultdict(lambda: {'dates': set(), 'explanation': None})
    # Pattern to match suite ID, stash item, and year/month info
    pattern = re.compile(r"STASH WARNING.*?(\bu-[a-z]{2}\d{3}\b).*?(\*m\d{2}s\d{2}i\d{3}\*).*?((?:\d{4}(?:[a-z]{3})?[\s]*)+)", re.IGNORECASE)
    with open(filename_in, 'r') as file:
        lines = file.readlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        match = pattern.search(line)
        if match:
            suite_id = match.group(1)
            stash_item = match.group(2).strip('*')
            time_info = re.findall(r'\b\d{4}(?:[a-z]{3})?\b', match.group(3))
            key = (suite_id, stash_item)
            summary[key]['dates'].update(time_info)
            # Capture explanation if available
            if summary[key]['explanation'] is None and i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if next_line and "STASH WARNING" not in next_line:
                    summary[key]['explanation'] = next_line
            i += 2  # Skip explanation line
        else:
            i += 1
    # Write the summary
    with open(filename_out, 'a') as f:
        last_suite_id = None
        for (suite_id, stash_item), data in sorted(summary.items()):
            if last_suite_id and suite_id != last_suite_id:
                f.write("\n")  # Add a blank line between different suite IDs
            condensed_times = ', '.join(sorted(data['dates']))
            f.write(f"{suite_id} | {stash_item} | {condensed_times}\n")
            if data['explanation']:
                f.write(f"{data['explanation']}\n\n")
            last_suite_id = suite_id






def summarize_missing_stash(filename_in, filename_out):
    """
    Parse logfile with STASH WARNING entries and block separators marked with '#####'.
    Group entries by (suite_id, stash_item), keep all function names and dates.
    Write a structured summary to filename_out.
    """
    recompile_function = re.compile(r"\*{3}([^*]+)\*{3}")
    pattern = re.compile(r"STASH WARNING.*?(\bu-[a-z]{2}\d{3}\b).*?(\*m\d{2}s\d{2}i\d{3}\*).*?((?:\d{4}(?:[a-z]{3})?[\s]*)+)",re.IGNORECASE)
    # Map (suite, stash) -> {'dates': set(), 'funcs': set(), 'explanations': set()}
    summary = defaultdict(lambda: {'dates': set(), 'funcs': set(), 'explanations': set()})
    with open(filename_in, 'r') as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = pattern.search(line)
        if m:
            suite_id = m.group(1)
            stash_item = m.group(2).strip('*')
            times = re.findall(r'\b\d{4}(?:[a-z]{3})?\b', m.group(3))
            explanation = None
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and "STASH WARNING" not in nxt:
                    explanation = nxt
            func_name = None
            if explanation:
                fm = recompile_function.search(explanation)
                if fm:
                    func_name = fm.group(1).strip()
            key = (suite_id, stash_item)
            summary[key]['dates'].update(times)
            if func_name:
                summary[key]['funcs'].add(func_name)
            if explanation:
                summary[key]['explanations'].add(explanation)
            i += 2 if explanation is not None else 1
        else:
            i += 1
    # ---- write out ----
    with open(filename_out, 'a') as out:
        out.write("Summary of missing stash and affected scripts:\n\n")
        last_suite = None
        for (suite_id, stash_item), data in sorted(summary.items()):
            if last_suite and suite_id != last_suite:
                out.write("\n")
            condensed_times = ', '.join(sorted(data['dates']))
            out.write(f"{suite_id} | {stash_item} | {condensed_times}\n")
            if data['funcs']:
                out.write("Affected functions: " + ", ".join(sorted(data['funcs'])) + "\n")
            # Optionally echo the original explanation lines (deduped)
            for expl in sorted(data['explanations']):
                out.write(f"{expl}\n")
            out.write("\n")
            last_suite = suite_id




if __name__ == "__main__": #If called from the command line as a script then run the "main" function
    if len(sys.argv) < 3:
        print("Usage should be: python pre_check_stash.py 'stash_error_full.txt' 'stash_error_summary.txt' 'stash_exceptions.txt' so running with default file names")
        stash_error_file = "stash_error_full.txt"
        stash_error_summary_file = "stash_error_summary.txt"
        stash_exceptions_file = "stash_exceptions"
        print("Output of this script will placed in user-defined path: namelist item pre_check_path")
        main()
    else:
        stash_error_file = sys.argv[1]
        stash_error_summary_file = sys.argv[2]
        stash_exceptions_file = sys.argv[3]
        print("Output of this script will placed in user-defined path: namelist item pre_check_path")
        main()


