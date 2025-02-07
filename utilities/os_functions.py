## Functions that make use of the os library


import os


def search_for_file_with_string(directory, search_string):
    '''
    Search within directory for a specified string, return T/F
    '''
    # Walk through the directory
    for root, dirs, files in os.walk(directory):
        # Check each file in the directory
        for file in files:
            # If the search string is in the file name, return True
            if search_string in file:
                return True
    # If no file is found with the search string, return False
    return False
