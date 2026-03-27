#!/bin/bash

# Usage - run this script directly from command line using optional arguments or after editing variables in header
#
# e.g. ./atomic_access_multi.sh suite_id mass_dir stream T1 T2 savedir
# e.g. ./atomic_access_multi.sh u-ds757 crum apm.pp 2002/01/01 2010/12/31 /data/users/leighton.regayre/aerosol_evaluation/model_output/
#
## where suite-id is the standard format for suite names
## mass_dir refers to the location of this suite's data on mass
## stream is the specific data stream required
## T1 is start time {year/month/dat}
## T2 is end time as above
## savedir is the output path where .pp files are to be stored


# Check if exactly 6 options provided
if [ $# -eq 6 ]; then
    runs="$1"
    mass_dir="$2"
    stream="$3"
    T1="{$4}"
    T2="{$5}"
    savedir="$6"
else
    runs="u-ds757"; mass_dir="crum"; stream="apm.pp"; T1="{2002/01/01}"; T2="{2010/12/31}"; savedir="/data/users/leighton.regayre/aerosol_evaluation/model_output/"
fi


printf "runs=%s\nmass_dir=%s\nstream=%s\nT1=%s\nT2=%s\nsavedir=%s\n" "$runs" "$mass_dir" "$stream" "$T1" "$T2" "$savedir"



echo 'Retrieving for runs :-'

# Loop over the runs to retieve for
for run in $runs; do
	echo $i

	#A function for running the script
	run_script() {
		./atomic_access_func.sh $run $mass_dir $stream $savedir $stash "${T1}" "${T2}"
		#Quotation marks required if the variable string might contain spaces.
	}

#	stash='m01s00i004' # N.B., this type of specification doesn't work


#--------- Start of MASS requests for aerosol_size_distribution -------------------------------

        tag='oddust_diag'
        stash='2285'
        run_script

        tag='odaitsol'
        stash='2300'
        run_script

        tag='odaccsol'
        stash='2301'
        run_script

        tag='odcorsol'
        stash='2302'
        run_script

        tag='odaitins'
        stash='2303'
        run_script

## dust aod for other i_mode_setup values where dust is modal

        stash='2304'
        run_script

        stash='2305'
        run_script

        stash='2306' # aod for supercoarse dust if modal
        run_script

#        continue ## if 'continue' is commented out, this script will continue post this point. 'continue' acts as a break - user should ignore
        
#'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_Aitken': 'm01s34i104', 'black_carbon_in_soluble_Aitken': 'm01s34i105','particulate_organic_matter_in_soluble_Aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_Aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_Aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126' } -- added nitrate MMRs -- 34132 to 139, 250,251


	stash='34102' # 
	run_script

	stash='34104' # 
	run_script

	stash='34105' # 
	run_script

	stash='34106' # 
	run_script

	stash='34108' # 
	run_script

	stash='34109' # 
	run_script

	stash='34110' # 
	run_script

	stash='34111' # 
	run_script

	stash='34114' # 
	run_script

	stash='34115' # 
	run_script

	stash='34116' # 
	run_script

	stash='34117' # 
	run_script

	stash='34120' # 
	run_script

	stash='34121' # 
	run_script

	stash='34126' # 
	run_script

## NITRATE - What the model actually prognoses 
## From nitrate scheme documentation and stash tables:
## The model prognoses three separate aerosol components:
## NH₄ (ammonium)
## NO₃ (nitrate associated with ammonium → ammonium nitrate)
## NaNO₃ (coarse nitrate formed on sea‑salt / dust)
## beware! 
## Shorthand 'NO3' sometimes used in science discussions, etc for 'total aerosol', although it is not correct nomenclature (NO3 is total nitrate chemically, but not as represented in stash)

    stash='34132' # NH4 (ammonium nitrate) nuc sol MMR
    run_script

    stash='34133' # NH4 (ammonium nitrate) ait sol MMR
    run_script

    stash='34134' # NH4 (ammonium nitrate) acc sol MMR
    run_script

    stash='34135' # NH4 (ammonium nitrate) coa sol MMR
    run_script

    stash='34136' # NO3 nuc sol MMR
    run_script

    stash='34137' # NO3 ait sol MMR
    run_script

    stash='34138' # NO3 acc sol MMR
    run_script

    stash='34139' # NO3 coa sol MMR
    run_script

    stash='34250' # NANO3 acc sol MMR
    run_script

    stash='34251' # NANO3 coa sol MMR
    run_script




#	continue

# nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins, acc_ins, coa_ins, sup_ins - Number mixing ratios

	stash='34101' # 
	run_script

	stash='34103' # 
	run_script

	stash='34107' # 
	run_script

	stash='34113' # 
	run_script

	stash='34119' # 
	run_script

    stash='34122' # modal dust -> accumulation total number conc.
    run_script

    stash='34124' # modal dust -> coarse total number conc. 
    run_script

    stash='34262' # modal dust -> supercoarsetotal number conc. -- actually 34261 in test suite but the 262 value is correct FOR UKESM2 - MANUALLY CORRECT for testing
    run_script

#	continue


## CLASSIC dust bin TOTAL concentration
    stash='17257' ## mu g m-3
    run_script

##  CLASSIC dust bin MMRs
        
	stash='0431' # bin 1
	run_script

	stash='0432' # bin 2
	run_script

	stash='0433' # bin 3
	run_script

	stash='0434' #bin 4
	run_script

	stash='0435' # bin 5
	run_script

	stash='0436' # bin 6
	run_script

## DUST MMR MODES (kg kg-1)

	stash='34112' # acc_sol - also 51112, etc. on pressure levels 
	run_script

	stash='34118' # cor_sol 
	run_script

	stash='34123' # acc_ins
	run_script

	stash='34125' # cor_ins
	run_script

	stash='34263' # sup_ins -- ACTUALLY 34261 IN TEST SUITE BUT 263 IS CORRECT FOR UKESM2 - MANUALLY CORRECT
	run_script



## DUST mass concentration (kg m-3) MODES (chemical timesteps only?)
    stash='38500' # acc_sol
    run_script

    stash='38501' # cor_sol
    run_script

    stash='38502' # acc_ins
    run_script

    stash='38503' # cor_ins
    run_script

    stash='38696' # sup_ins
    run_script

    stash='38697' ## sup_cor number concentration
    run_script


## CLASSIC dust surface deposition flux (total for 6 bins, dry and wet)

    stash='3440' # kg m-2 s-1
    run_script

## CLASSIC dust deposition from all levels and bins, wet and dry (if 3440 not available) - all kg m-2 s-1
## start w/ dry

    stash='3441' # from level 1, bin 1
    run_script

    stash='3442' # from level 1, bin 2
    run_script

    stash='3443' # from level 1, bin 3
    run_script

    stash='3444' # from level 1, bin 4
    run_script

    stash='3445' # from level 1, bin 5
    run_script

    stash='3446' # from level 1, bin 6
    run_script

    stash='3451' # from level 2, bin 1
    run_script

    stash='3452' # from level 2, bin 2
    run_script

    stash='3453' # from level 2, bin 3
    run_script

    stash='3454' # from level 2, bin 4
    run_script

    stash='3455' # from level 2, bin 5
    run_script

    stash='3456' # from level 2, bin 6
    run_script

# LS Precip'n dust CLASSIC (kg m-2 s-1)

    stash='4231' # bin 1
    run_script

    stash='4232' # bin 2
    run_script

    stash='4233' # bin 3
    run_script

    stash='4234' # bin 4
    run_script

    stash='4235' # bin 5
    run_script

    stash='4236' # bin 6
    run_script

# Convective Precip'n dust CLASSIC (kg m-2 s-1)

    stash='5281' # bin 1
    run_script

    stash='5282' # bin 2
    run_script

    stash='5283' # bin 3
    run_script

    stash='5284' # bin 4
    run_script

    stash='5285' # bin 5
    run_script

    stash='5286' # bin 6
    run_script





## DUST DRY DEP MODES (moles s-1)
    stash='38233' ## acc_sol
    run_script

    stash='38234' ## cor_sol
    run_script

    stash='38235' ## acc_ins
    run_script

    stash='38236' ## cor_ins
    run_script

    stash='38676' ## sup_ins
    run_script

## DUST MODAL wet deposition (mol s-1)

    stash='38257' ## acc_sol
    run_script

    stash='38258' ## cor_sol
    run_script

    stash='38259' ## acc_ins
    run_script

    stash='38260' ## cor_ins
    run_script

    stash='38677' ## sup_ins
    run_script



## DUST MODAL impaction scavenging (mol s-1)

    stash='38280' ## acc_sol
    run_script

    stash='38281' ## cor_sol
    run_script

    stash='38282' ## acc_ins
    run_script

    stash='38283' ## cor_ins
    run_script

    stash='38678' ## sup_ins
    run_script



## DUST total load (kg m-2) - entire column so not needed
#    stash='38536'
#    run_script




## atmospheric conditions

    tag='th'
	stash='04' # potential temperature on theta levels
	run_script

    tag='P'
	stash='0408' # pressure on theta levels
	run_script

    tag='qv'
	stash='010' # specific humidity (water vapour mass mixing ratio) on theta levels
	run_script


# CCN number concentrations (more accurate than values calculated from monthly mean number size distributions)

        tag='CCN_3'
        stash='38437' ## cn (n3)
        run_script

        tag='CCN_30'
        stash='38700' ## ccn 50 nm with aitken
        run_script

        tag='CCN_50'
        stash='38701' ## ccn 30 nm with aitken
        run_script

        continue       ## nothing processed beyond here currently

	#
	##tag='LWP'
	##stash='4401' #LWP (2D)
	##run_script

	#exit

	#
	tag='rho'
	stash='0253' #air density (3D)
	run_script

	#tag='Cloud_CFs'
	#stash='(9203,9204,9205,9217)' #Low, medium and high cloud amount (fraction)
	#run_script

	#tag='aerosol_mass_20140831'
	#stash='(00083,00084,33001,33003,33005)' #Various aerosol mass fields - activated in liq, rain
						#Interstitial soluble - Aitken, Accum and Coarse
	#run_script


    stash='1298' #cloud top CDNC * weight
	run_script

	stash='1299' #cloud top CDNC weight
	run_script



	tag='SW_up_TOA'
	stash='1208'
	run_script

	tag='SW_up_TOA_corrected'
	stash='1205'
	run_script

	tag='LW_up_TOA'
	stash='2205'
	run_script

	tag='SW_down_TOA'
	stash=1207
	run_script

	tag='SW_up_TOA_clearsky'
	stash='1209'
	run_script

	tag='SW_down_surf_clearsky'
	stash='1210'
	run_script

	tag='SW_up_surf_clearsky'
	stash='1211'
	run_script

	tag='LW_up_TOA_clearsky'
	stash='2206'
	run_script

	tag='LW_down_surf'
	stash='2207'
	run_script

	tag='LW_down_surf_clearsky'
	stash='2208'
	run_script


	##
	#tag='UVW_components_3D'
	#stash='(0002,0003,0150)'
	#run_script

	##
	tag='qR'
	stash='0272' #qR - mixing ratio of RWC (3D)
	run_script

	##
	tag='qL'
	stash='0254' #qL - mixing ratio of LWC (3D)
	run_script

	##
	tag='Nd'
	stash='0075' #Cloud number after timestep(3D)
	run_script

	##
	tag='NR'
	stash='0076' #Rain number after timestep(3D)
	run_script

	#tag='WetBulb_GeoHeight'
	#stash='(16205,16202)' #on pressure levels
	#run_script


	#
	#tag='th_qv_P'
	#stash='(04,010,0408)' #theta, qv, pressure on theta levels
	#run_script

	#tag='W'
	#stash='0150' #Updraft speed
	#run_script



	echo 'Done atomic output for run ' $i

done #End of loop over runs


