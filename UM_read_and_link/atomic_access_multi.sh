#! /bin/bash

# Usage - run this script directly from command line

runs='u-df009'; mass_dir='crum'; stream='apm.pp' # New CCN STASH item test suite


echo runs=$runs

# -- For savedir just put the stem directory since will then write to expt_ID/etc/etc.
savedir='/gws/nopw/j04/acure/lregayre/aerosol_evaluation/model_output/'

#T1="{1989/01/01 00:00:00}"
#T2="{1989/12/31 23:59:59}" #Strange year choices for coupled runs

T1="{2008/01/01}"
T2="{2008/12/31}"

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

#        continue ## if 'continue' is commented out, this script will continue post this point. 'continue' acts as a break - user should ignore
        
#'sulfuric_acid_in_soluble_nucleation': 'm01s34i102','sulfuric_acid_in_soluble_Aitken': 'm01s34i104', 'black_carbon_in_soluble_Aitken': 'm01s34i105','particulate_organic_matter_in_soluble_Aitken': 'm01s34i106','sulfuric_acid_in_soluble_accumulation': 'm01s34i108','black_carbon_in_soluble_accumulation': 'm01s34i109', 'particulate_organic_matter_in_soluble_accumulation': 'm01s34i110', 'seasalt_in_soluble_accumulation': 'm01s34i111', 'sulfuric_acid_in_soluble_coarse': 'm01s34i114', 'black_carbon_in_soluble_coarse': 'm01s34i115', 'particulate_organic_matter_in_soluble_coarse': 'm01s34i116', 'seasalt_in_soluble_coarse': 'm01s34i117', 'black_carbon_in_insoluble_Aitken': 'm01s34i120', 'particulate_organic_matter_in_insoluble_Aitken': 'm01s34i121', 'particulate_organic_matter_in_soluble_nucleation': 'm01s34i126' }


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

#	continue

# nuc_sol, ait_sol, acc_sol, cor_sol, ait_ins Number mixing ratios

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

#	continue

##  CLASSIC dust bin MMRs
        
	stash='0431' # 
	run_script

	stash='0432' # 
	run_script

	stash='0433' # 
	run_script

	stash='0434' # 
	run_script

	stash='0435' # 
	run_script

	stash='0436' # 
	run_script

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

#       mode MMRs

	tag='aitken_mass'
	stash='33001' #
	run_script

	tag='aitken_num'
	stash='33002' #
	run_script

	tag='accum_mass'
	stash='33003' #
	run_script

	tag='accum_num'
	stash='33004' #
	run_script

	tag='coarse_mass'
	stash='33005' #
	run_script

	tag='coarse_num'
	stash='33006' #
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
