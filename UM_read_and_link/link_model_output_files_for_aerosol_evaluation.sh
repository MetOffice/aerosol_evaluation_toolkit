#!/bin/bash

# Bash script to take the output from MASS_related/atomic_access_multi.sh and
# create soft, symbolic links of the form needed by aerosol evaluation toolkit

#Bash function to convert the stash number from the form of 04, 34021 etc. to e.g., m01s34i021

# Usage - run this script directly from command line - no optional arguments needed


convert_stash () {

	str=$1


	if [[ ${#str} -eq 2 ]]; then

		sec=00
		item=00`echo $str | cut -c 2`

	elif [[ ${#str} -eq 3 ]]; then

		sec=0`echo $str | cut -c 1`
		item=0`echo $str | cut -c 2-3`


	elif [[ ${#str} -eq 4 ]]; then

		sec=0`echo $str | cut -c 1`
		item=`echo $str | cut -c 2-4`

	elif [[ ${#str} -eq 5 ]]; then

		sec=`echo $str | cut -c 1-2`
		item=`echo $str | cut -c 3-5`

	fi

	stash=m01s${sec}i${item}
	echo $stash
        
}


for stash in atomic_output/*; do
    if [ "$(ls -A $stash/*.pp 2>/dev/null)" ]; then ## if statement to avoid linking to non-existent .pp files;
        for file in $stash/*.pp; do
            echo $file
            file_name=${file##*/}; #find the part of the filename after the indicated string
            stash_num_old=`echo $file|cut -d'/' -f2` #-d'X' indicates 'X' as a delimter (single char only, though) and -fN selects the Nth field.
            echo $stash_num_old
            #convert to the longer form using the bash function
            stash_num=$( convert_stash $stash_num_old )
            echo new stash_num = $stash_num
            file_name_end=${file##*.pm}; #find the part of the filename after the indicated string (.pm)
            year=`echo $file_name_end | cut -c1-4` 
            month=`echo $file_name_end | cut -c5-7`
            mkdir -p $year
            mkdir -p $year/$year$month
            ln -s ${PWD}/$file ${year}/${year}${month}/${stash_num}_'u-'${file_name}
        done	
    else
        echo "no files in "$stash
    fi
done
