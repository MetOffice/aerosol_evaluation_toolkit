# Prepare data for aerosol evaluation toolkit
Instructions for running scripts to extract pp diagnostics and creating soft symbolic links for consistent use in aerosol evaluation

Paths used in this script will be entered into the aerosol evaluation toolkit **'namelist'** file by the user.
Users must have write priviledges to the directory where model data will be extracted.
This directory will be external to the aerosol evaluation toolkit git repository (git_root_path).


Steps include:
1. Create a directory where you will extract model data
2. Copy github_root_path/UM_read_and_link
3. [optional] Edit atomic_access_multi.sh stash item request file (though easier to run with command line options)
4. Extract pp diagnostics using atomic_access_multi.sh
5. link all files for evaluation toolkit use


## 1/ CREATE DIRECTORY TO EXTRACT MODEL DATA
The location of user model data extraction must be external to the aerosol evaluation toolkit, and will be accessed relative to the aerosol evaluation toolkit
*'namelist'* file (1 level above github_root_path). The aerosol evaluation toolkit *'namelist'* file specifies model_paths
which refer to directories created in this step. Namelist file also specifies suite-ids. Directories created for model data should be name according to suite id

*e.g. mkdir github_root_path/../<user_path_to_model_data>/suite-id*



## 2/COPY UM_read_and_link
Files in the github_root_path/UM_read_and_link must be copied to the user's suite-id folder for each model to be evaluated
These files will be edited and run to extract model output in the required form

*e.g.*
*cp -rf github_root_path/UM_read_and_link/atomic_access_func.sh github_root_path/../<user_path_to_model_data>/suite-id/.*
*cp -rf github_root_path/UM_read_and_link/atomic_access_multi.sh github_root_path/../<user_path_to_model_data>/suite-id/.*
*cp -rf github_root_path/UM_read_and_link/link_model_output_files_for_aerosol_evaluation.sh github_root_path/../<user_path_to_model_data>/suite-id/.*


## 3/ EDIT STASH REQUEST FILE [OPTIONAL]
The atomic_access_multi.sh script runs the atomic_access_func.sh, looping over stash items - creates and updates a query file atomic_query.qry

The script is set up to extract all stash items needed by the aerosol evaluation toolkit.
Users may not have written some stash items (*such as 38700, 38701 for revised CCN at 30 and 50 nm*)
which have alternative calculation methods in the toolkit if needed.
The file *pre_check_stash.py* can be run to identify missing stash items that may cause some toolkit scripts to fail, with suggested adjustments

The file can be run from the command line using exactly 6 options (see step 4) but user may want to set up the script with hard-coded options

If so, the user needs to edit the script so each of these options is set in advance, including *'runs'*, *'mass_dir'*, *'stream'*, *'T1'*, *'T2'* and *'save_dir'*
where *'save_dir'* points to *github_root_path/../<user_path_to_model_data>/*

Note: the user-specified 'runs' variable will be used to create a folder in the above save_dir
and a sub-folder 'atomic_output' will be created within the 'runs' folder at:
*github_root_path/../<user_path_to_model_data>/$runs/atomic_output/*


Years and months covered by the data *'T1'* and *'T2'* should be specified. The toolkit requires all 12 months of model data and assumes monthly mean output


## 4/ RUN atomic_access_multi.sh
atomic_access_multi.sh must be run on the command line with access to mass via moo commands (e.g. Jasmin mass client or Azure_Spice)

*e.g. within the directory github_root_path/../<user_path_to_model_data>/suite-id/*
*./atomic_access_multi.sh*
if all options are hard-coded, or
*./atomic_access_multi.sh suite_id mass_dir stream T1 T2 savedir*
if using command line options

Specific example
*./atomic_access_multi.sh u-ds757 crum apm.pp 2002/01/01 2010/12/31 /data/users/leighton.regayre/aerosol_evaluation/model_output/*

where suite-id is the standard format for suite names
mass_dir refers to the location of this suite's data on mass
stream is the specific data stream required
T1 is start time {year/month/dat}
T2 is end time as above
savedir is the output path where .pp files are to be stored



## 5/ LINK FILES
for consistent use within toolkit. Stash items are extracted into folders labelled by stash id. 
*github_root_path/../<user_path_to_model_data>/suite-id/atomic_output/STASH/<partial-suite-id>a.pm<year><month>.pp*

No options are required to run this script if copied as described in step 2.
In step 2 the script was copied to
*github_root_path/../<user_path_to_model_data>/suite-id/link_model_output_files_for_aerosol_evaluation.sh*


The aerosol evaluation toolkit expects files to be stored as
*github_root_path/../<user_path_to_model_data>/suite-id/<year>/<year><month>/<full_stash>_<suite-id>a.pm<year><month>.pp*

accessed using UKCA library *'ukl'* that locates filename with long-form stash identifiers.

So, users will run the script to create soft, symbolic links to all files.
Links will contain the long-form stash identifiers needed by the toolkit

Run from the command line from within the suite-id folder (above atomic_output)
*./link_model_output_files_for_aerosol_evaluation.sh*


## END
At this stage, all model output will have been extracted, with paths as expected by aerosol evaluation toolkit
