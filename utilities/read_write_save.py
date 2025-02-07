## Set of functions for read/write and path creation within python environment


import os # for path creation



def make_path(possible_new_dir):
    '''
    Creating directory if doesn't exist
    '''
    try:
       os.makedirs(possible_new_dir)
    except :
       # directory already exists
       pass




def make_symbolic(source,destination):
    '''
    Make symbolic link pointing from destination to source file, unless already exists
    '''
    if os.path.isfile(source):
        if os.path.isfile(destination):
            print('Symbolic link already exists, linking '+destination+' to '+source)
        else:
            os.symlink(source,destination)





def find_all_nc_files_in_dir(root_folder):
    '''
    Search subfolders of provided directory for all .nc files and return list of full paths to files
    '''
    nc_files = []
    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if file.endswith('.nc'):
                nc_files.append(os.path.join(root, file))
    return nc_files

