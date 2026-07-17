#!/bin/bash
set -euo pipefail ## avoid submitting partial workflow

## Driver script - reads user-specified fields from namelist (pointed at by soft symbolic link relative to github_root_path)
## to run on command line and submit all tasks as an array for expedient figure production
## merge_pdfs.py submited after other tasks complete, handled by slurm scheduler
## /.DRIVER_aerosol_evaluation_toolkit_azure_spice_array.sh 
## $0 is script name (DRIVER_aerosol_evaluation_toolkit_azure_spice_array.sh)

## __init__.py files in each directory maintain the package organization

cd $( dirname -- "$0"; ) # changes to the directory of where the script is located rather than where it was called from. So, can be called from anywhere and relative paths work

## Make soft, symbolic link to namelist file target (which user will have copied from github_root_path/namelists/namelist_aerosol_evaluation_toolkit_EXAMPLE.py)
## python3 imposed limits on moving above working directory within code base, hence use of soft, symbolic links

FILE=namelist_aerosol_evaluation_toolkit_symbolic_link.py
sbatch_filename=aerosol_evaluation_toolkit_example
cd namelists

if [ -f "$FILE" ]; then
    rm -rf $FILE ## remove existing symbolic link
    ln -s ../../namelists/namelist_aerosol_evaluation_toolkit_target.py  namelist_aerosol_evaluation_toolkit_symbolic_link.py ## link to 'target' symbolic file, 2 levels above namelist (immediately above github_root_path)
else
    ln -s ../../namelists/namelist_aerosol_evaluation_toolkit_target.py  namelist_aerosol_evaluation_toolkit_symbolic_link.py
fi


## Exit namelist folder and exit github_root_path

cd ../../  # Need to be external to github_root_path so relative path imports work as intended


#Submit to the slurm queue using sbatch. First cat the details below (up to EOF1) into a new file 
work_dir=queue_logs_aerosol_evaluation/ # put logs from SLURM queue into a specific folder - user can rename but should be external to github_root_path
mkdir -p ${work_dir}
echo sbatch job .o and .e files will appear in ${work_dir} directory.
if [[ $HOSTNAME = *"cazldf"* ]]; then
    echo 'Running on Azure Spice machine' ${HOSTNAME}
fi

#See here for Spice Slurm documentation :- http://fcm1/projects/metomi/wiki/SPICE/UserGuide
## note - removed from below script #SBATCH --qos=normal and replaced with #SBATCH --partition=cpu-long
## removed #SBATCH --export=NONE to now inherit spice threading defaults
#The folowing line causes everything after it, up to EOF1, to be put into the specified file, in its exact form
# use 'EOF1' in 2nd part to prevent expanding $variables inside the EOF until submitted to slurm (i.e. not when compiling ./DRIVER_aerosol_evaluation_toolkit_azure_spice_array.sh)
## but expansion necessary in first part
{
 cat <<EOF1 ## expansion necessary
#!/bin/bash
#SBATCH --job-name=${sbatch_filename}
#SBATCH --qos=normal
#SBATCH --time=5:59:00
#SBATCH --mem=350000
#SBATCH --output=${work_dir}/${sbatch_filename}_%A_%a.o
#SBATCH --error=${work_dir}/${sbatch_filename}_%A_%a.e


EOF1

 cat <<'EOF1' ## expansion prohibited until compiling driver
#set -o noglob #Prevents expansion of wildcards in PYARGS (e.g. *.nc which expands to include all .nc files in the calling directory). N.B. - this has to be below the sbatch commands, or the sbatch commands do not work.

##/default-current evironment load and additional modules from environment file - note only updates env if creation fails (||)
module purge
module load scitools/default-current

export MPLBACKEND=agg 

## assign task IDs automatically
TASK_ID=${SLURM_ARRAY_TASK_ID:?This job must be submitted with --array}

## N.B. OC and BC scripts will exit if all models use i_mode_setup==11   
## -m runs script as a module, even though __init__.py indicates it is part of package
## note - aerosol_size_distribution is the slowest code. In place 4 to maximise job flow rate and circumvent slurm throttling (sliding window)
  
case ${SLURM_ARRAY_TASK_ID} in
 4) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution ;;
 0) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_N_x_vs_GASSP_map ;;
 1) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_AOD_vs_AERONET_map ;;
 2) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_SO4_vs_GASSP_EMEP_CASTNET_map ;;
 3) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_OC_vs_GASSP_map ;;
 5) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_BC_vs_GASSP_map ;;
 6) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_NO3_vs_GASSP_EMEP_CASTNET_map ;;
 7) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_NH4_vs_GASSP_EMEP_CASTNET_map ;;
 8) python -m aerosol_evaluation_toolkit.evaluation_functions.plot_dust_conc_vs_Miami_map_seasonal_cycle_and_scatter ;;
 9) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_pseudo_jul ;;
 10) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_pseudo_jan ;;
 11) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_RHAMBLE_may ;;
 12) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_RHAMBLE_jun ;;
 13) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_AOE2001_jul ;;
 14) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_AOE2001_aug ;;
 15) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_AOE1996_jul ;;
 16) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_ACCACIA_jul ;;
 17) python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution_ships_ACCACIA_aug ;;


esac

EOF1
} > "${work_dir}/${sbatch_filename}.sbatch"

# merge file
cat > ${work_dir}/${sbatch_filename}_merge.sbatch <<EOF2  ## expansion necessary - no array so safe. Dependencies prior to running as handled by scheduler
#!/bin/bash
#SBATCH --job-name=${sbatch_filename}_merge
#SBATCH --qos=normal
#SBATCH --time=0:10:00
#SBATCH --mem=10000
#SBATCH --output=${work_dir}/${sbatch_filename}_merge.o
#SBATCH --error=${work_dir}/${sbatch_filename}_merge.e
#SBATCH --export=NONE
 
module purge
module load scitools/default-current

python -m aerosol_evaluation_toolkit.utilities.merge_pdfs

EOF2


echo ${work_dir}/${sbatch_filename}.sbatch
jid=$(sbatch --parsable --array=0-17%3 "${work_dir}/${sbatch_filename}.sbatch")
jid=${jid%%;*} ## in case slurm returns "jobid;cluster"

sbatch --dependency=afterany:$jid ${work_dir}/${sbatch_filename}_merge.sbatch


echo "all tasks submitted as job array - merge_pdfs.py will run after all tasks are complete (successful or otherwise)"
echo "See ${work_dir} for slurm script and output"


