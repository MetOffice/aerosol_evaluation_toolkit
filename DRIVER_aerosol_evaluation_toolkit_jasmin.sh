#!/bin/bash

## Driver script - reads user-specified fields from namelist (pointed at by soft symbolic link relative to github_root_path)
## to run on command line - ASSUMES USER IS LOGGED ONTO LOTUS2 SUBMISSION MACHINE
## /.DRIVER_aerosol_evaluation_toolkit_jasmin.sh $1
## $0 is script name (DRIVER_aerosol_evaluation_toolkit_jasmin.sh)
## where $1==0==(create and submit a slurm batch script)
## $1==1==(run from command line - used in testing)

## __init__.py files in each directory maintain the package organization

cd $( dirname -- "$0"; ) # changes to the directory of where the script is located rather than where it was called from. So, can be called from anywhere and relative paths work

## Make soft, symbolic link to namelist file target (which user will have copied from github_root_path/namelists/namelist_aerosol_evaluation_toolkit_EXAMPLE.py)
## python3 imposed limits on moving above working directory within code base, hence use of soft, symbolic links

FILE=namelist_aerosol_evaluation_toolkit_symbolic_link.py
sbatch_filename=aerosol_evaluation_toolkit_example_test
cd namelists

if [ -f "$FILE" ]; then
    rm -rf $FILE ## remove existing symbolic link
    ln -s ../../namelists/namelist_aerosol_evaluation_toolkit_target.py  namelist_aerosol_evaluation_toolkit_symbolic_link.py ## link to 'target' symbolic file, 2 levels above namelist (immediately above github_root_path)
else
    ln -s ../../namelists/namelist_aerosol_evaluation_toolkit_target.py  namelist_aerosol_evaluation_toolkit_symbolic_link.py
fi


## Exit namelist folder and exit github_root_path

cd ../../  # Need to be external to github_root_path so relative path imports work as intended. 

## choose command line (testing) or slurm batch (recommended)
## $1, $2, etc. are the 1st and 2nd, etc. arguments passed to function from command line

if [[ $1 -eq 0 ]]; then ## command line (testing)
    #Submit to the slurm queue using sbatch. First cat the details below (up to EOF1) into a new file 
    work_dir=namelists/ # put logs from SLURM queue into the same directory as the user-specified namelist - can change but should be external to github_root_path
    mkdir -p $work_dir/aerosol_evaluation_toolkit_queue_logs
    echo sbatch job .o and .e files will appear in $work_dir/aerosol_evaluation_toolkit_queue_logs/ directory.
    #The folowing line causes everything after it, up to EOF1, to be put into the specified file, in its exact form
    cat > $work_dir/$sbatch_filename.sbatch << EOF1  ##!/bin/bash on first line
#!/bin/bash
#SBATCH --job-name=$sbatch_filename
#SBATCH --time=10:00:00
#SBATCH --mem=1000000M
#SBATCH --account=ukca
#SBATCH --partition=standard
#SBATCH --qos=standard
#SBATCH --output=$work_dir/aerosol_evaluation_toolkit_queue_logs/%x.o
#SBATCH --error=$work_dir/aerosol_evaluation_toolkit_queue_logs/%x.e

#set -o noglob #Prevents expansion of wildcards in PYARGS (e.g. *.nc which expands to include all .nc files in the calling directory). N.B. - this has to be below the sbatch commands, or the sbatch commands do not work.

module load jasmin-sci
module load jaspy

export MPLBACKEND=agg #Needed for plotting to work on the queue machines (see https://help.jasmin.ac.uk/article/4733-matplotlib). Could instead put matplotlib.use('agg') after import matplotlib in the Python code

python -m aerosol_evaluation_toolkit.evaluation_functions.plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter $2
python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution $2 ## -m runs script as a module, even though __init__.py indicates it is part of package
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_N_x_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_AOD_vs_AERONET_map $2    
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_SO4_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_OC_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_BC_vs_GASSP_map $2
python -m aerosol_evaluation_toolkit.utilities.merge_pdfs $2

EOF1

sbatch $work_dir/$sbatch_filename.sbatch 

echo N.B. Can use "squeue -u <USER>" to monitor the job. scancel to stop the job using the associated job_id

elif [[ $1 -eq 1 ]]; then ## slurm batch script (recommended)
    #Run the Python script directly on the interactive terminal
    python -m aerosol_evaluation_toolkit.evaluation_functions.plot_dust_conc_vs_Miami_and_Herbert_map_annual_cycle_scatter $2
    python -m aerosol_evaluation_toolkit.evaluation_functions.aerosol_size_distribution $2 ## additional functions follow or commented out. Currently no need for $2
    python -m aerosol_evaluation_toolkit.evaluation_functions.plot_N_x_vs_GASSP_map $2
    python -m aerosol_evaluation_toolkit.evaluation_functions.plot_AOD_vs_AERONET_map $2    
    python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_SO4_vs_GASSP_map $2
    python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_OC_vs_GASSP_map $2
    python -m aerosol_evaluation_toolkit.evaluation_functions.plot_species_BC_vs_GASSP_map $2
    python -m aerosol_evaluation_toolkit.utilities.merge_pdfs $2

else
	echo ERROR - Queue option $1 Not supported.
fi



