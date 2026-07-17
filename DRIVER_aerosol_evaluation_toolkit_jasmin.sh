#!/bin/bash
set -euo pipefail ## avoid submitting partial workflow

## Driver script - reads user-specified fields from namelist (pointed at by soft symbolic link relative to github_root_path)
## to run on command line - ASSUMES USER IS LOGGED ONTO LOTUS2 SUBMISSION MACHINE
## /.DRIVER_aerosol_evaluation_toolkit_jasmin.sh $1
## $0 is script name (DRIVER_aerosol_evaluation_toolkit_jasmin.sh)


## __init__.py files in each directory maintain the package organization

cd $( dirname -- "$0"; ) # changes to the directory of where the script is located rather than where it was called from. So, can be called from anywhere and relative paths work

## Make soft, symbolic link to namelist file target (which user will have copied from github_root_path/namelists/namelist_aerosol_evaluation_toolkit_EXAMPLE.py)
## python3 imposed limits on moving above working directory within code base, hence use of soft, symbolic links

FILE=namelist_aerosol_evaluation_toolkit_symbolic_link.py
sbatch_filename=aerosol_evaluation_toolkit_example_UKESM_single_year_2005
cd namelists

if [ -f "$FILE" ]; then
    rm -rf $FILE ## remove existing symbolic link
    ln -s ../../namelists/namelist_aerosol_evaluation_toolkit_target.py  namelist_aerosol_evaluation_toolkit_symbolic_link.py ## link to 'target' symbolic file, 2 levels above namelist (immediately above github_root_path)
else
    ln -s ../../namelists/namelist_aerosol_evaluation_toolkit_target.py  namelist_aerosol_evaluation_toolkit_symbolic_link.py
fi


## Exit namelist folder and exit github_root_path

cd ../../  # Need to be external to github_root_path so relative path imports work as intended. 


#Submit to the slurm queue using sbatch. First cat the details below (up to EOF1) into a new file 
work_dir=queue_logs_aerosol_evaluation/ # put logs from SLURM queue into a specific folder - user can rename but should be external to github_root_path
mkdir -p $work_dir
echo sbatch job .o and .e files will appear in $work_dir directory.
#The folowing line causes everything after it, up to EOF1, to be put into the specified file, in its exact form
{
 cat <<EOF1  ##!/bin/bash on first line
#!/bin/bash
#SBATCH --job-name=${sbatch_filename}
#SBATCH --time=5:00:00
#SBATCH --mem=1000000M
#SBATCH --account=ukca
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --output=${work_dir}/${sbatch_filename}_%A_%a.o
#SBATCH --error=${work_dir}/${sbatch_filename}_%A_%a.e

EOF1

 cat <<'EOF1' ## expansion prohibited until compiling driver

#set -o noglob #Prevents expansion of wildcards in PYARGS (e.g. *.nc which expands to include all .nc files in the calling directory). N.B. - this has to be below the sbatch commands, or the sbatch commands do not work.

module purge
module load jasmin-sci
module load jaspy

export MPLBACKEND=agg #Needed for plotting to work on the queue machines (see https://help.jasmin.ac.uk/article/4733-matplotlib). Could instead put matplotlib.use('agg') after import matplotlib in the Python code

## assign task IDs automatically
TASK_ID=${SLURM_ARRAY_TASK_ID:?This job must be submitted with --array}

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
#SBATCH --account=ukca
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --time=0:10:00
#SBATCH --mem=10000
#SBATCH --output=${work_dir}/${sbatch_filename}_merge.o
#SBATCH --error=${work_dir}/${sbatch_filename}_merge.e
#SBATCH --export=NONE
 
module purge
module load jasmin-sci
module load jaspy

python -m aerosol_evaluation_toolkit.utilities.merge_pdfs

EOF2


echo ${work_dir}/${sbatch_filename}.sbatch
jid=$(sbatch --parsable --array=0-17%3 "${work_dir}/${sbatch_filename}.sbatch")
jid=${jid%%;*} ## in case slurm returns "jobid;cluster"

sbatch --dependency=afterany:$jid ${work_dir}/${sbatch_filename}_merge.sbatch


echo "all tasks submitted as job array - merge_pdfs.py will run after all tasks are complete (successful or otherwise)"
echo "See ${work_dir} for slurm script and output"





