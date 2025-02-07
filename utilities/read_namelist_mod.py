import importlib
import sys

## python 3 has strict rules about importing from parent directories - subverted here using symbolic links
## 
## Function reads namelist values to avoid hardcoding features into python evaluation_function scripts or aerosol_evaluation_toolkit DRIVER script
##
## All namelist values are read as a directory and imported in

def read_namelist(work_directory,namelist_prefix_directory,namelist_prefix_str):
    namelist_directory = work_directory+'.'+ namelist_prefix_directory
    sys.path.insert(1, namelist_directory) ## adds target directory to the system path for direct access to parent folders with import
    namelist_file = namelist_directory+'.'+namelist_prefix_str ## soft, symbolic link, keeping github content generally applicable
    namelist_modified = importlib.import_module(namelist_file) ## imports the function 'run_namelist' within the 'namelist_file' -- equivalent to 'import namelist_file as namelist_modified'
    namelist_outputs=namelist_modified.run_namelist() ## runs the function run_namelist
    return(namelist_outputs)

