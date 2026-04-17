#!/bin/bash

## Driver script - reads user-specified fields from namelist (pointed at by soft symbolic link relative to github_root_path)
## to run on command line
## /.DRIVER_aerosol_evaluation_toolkit_jasmin.sh $1
## $0 is script name (DRIVER_aerosol_evaluation_toolkit_jasmin.sh)

## __init__.py files in each directory maintain the package organization

cd $( dirname -- "$0"; ) # changes to the directory of where the script is located rather than where it was called from. So, can be called from anywhere and relative paths work

## Make soft, symbolic link to namelist file target (which user will have copied from github_root_path/namelists/namelist_aerosol_evaluation_toolkit_EXAMPLE.py)
## python3 imposed limits on moving above working directory within code base, hence use of soft, symbolic links

FILE=namelist_aerosol_evaluation_toolkit_symbolic_link.py
sbatch_filename_1=aerosol_evaluation_toolkit_example_azure_all_code_1
sbatch_filename_2=aerosol_evaluation_toolkit_example_azure_all_code_2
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
mkdir -p $work_dir
echo sbatch job .o and .e files will appear in $work_dir directory.
if [[ $HOSTNAME = *"cazldf"* ]]; then
    echo 'Running on Azure Spice machine' $HOSTNAME
fi

#See here for Spice Slurm documentation :- http://fcm1/projects/metomi/wiki/SPICE/UserGuide
## note - removed from below script #SBATCH --qos=normal and replaced with #SBATCH --partition=cpu-long
#The folowing line causes everything after it, up to EOF1, to be put into the specified file, in its exact form
cat > $work_dir/$sbatch_filename_1.sbatch << EOF1  ## name of script to be altrered here and below
#!/bin/bash
#SBATCH --job-name=$sbatch_filename_1
#SBATCH --qos=normal
#SBATCH --time=5:59:00
#SBATCH --mem=350000
#SBATCH --output=$work_dir/%x_1.o
#SBATCH --error=$work_dir/%x_1.e
#SBATCH --export=NONE

#set -o noglob #Prevents expansion of wildcards in PYARGS (e.g. *.nc which expands to include all .nc files in the calling directory). N.B. - this has to be below the sbatch commands, or the sbatch commands do not work.

##/default-current evironment load and additional modules from environment file - note only updates env if creation fails (||)
module load scitools/default-current

## N.B. OC and BC scripts will exit if all models use i_mode_setup==11     

python -m aerosol_evaluation_toolkit.evaluation_functions.plot_N_x_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_AOD_vs_AERONET_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_SO4_vs_GASSP_EMEP_CASTNET_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_OC_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_BC_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_NO3_vs_GASSP_EMEP_CASTNET_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_NH4_vs_GASSP_EMEP_CASTNET_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_dust_conc_vs_Miami_map_seasonal_cycle_and_scatter $2

EOF1

sbatch $work_dir/$sbatch_filename_1.sbatch 

echo N.B. Can use "squeue -u <USER>" to monitor the job. scancel to stop the job using the associated job_id
echo N.B. aerosol_size_distribution script requires high-mem usage so must be run via slurm
echo N.B. OC and BC scripts will fail if i_mode_setup==11

    cat > $work_dir/$sbatch_filename_2.sbatch << EOF1  ## name of script to be altrered here and below
#!/bin/bash
#SBATCH --job-name=$sbatch_filename_2
#SBATCH --partition=
#SBATCH --time=5:59:00
#SBATCH --mem=390000
#SBATCH --output=$work_dir/%x_2.o
#SBATCH --error=$work_dir/%x_2.e
#SBATCH --export=NONE

#set -o noglob #Prevents expansion of wildcards in PYARGS (e.g. *.nc which expands to include all .nc files in the calling directory). N.B. - this has to be below the sbatch commands, or the sbatch commands do not work.

##/default-current evironment load and additional modules from environment file - note only updates env if creation fails (||)
module load scitools/default-current

## N.B. OC and BC scripts will exit if all models use i_mode_setup==11     


python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution $2 ## -m runs script as a module, even though __init__.py indicates it is part of package

python -m aerosol_evaluation_toolkit.utilities.merge_pdfs $2


EOF1

sbatch $work_dir/$sbatch_filename_2.sbatch 

echo N.B. Can use "squeue -u <USER>" to monitor the job. scancel to stop the job using the associated job_id
echo N.B. aerosol_size_distribution script requires high-mem usage so must be run via slurm
echo N.B. OC and BC scripts will fail if i_mode_setup==11



