#! /bin/bash

run=$1 #run='xkqk'
mass_dir=$2 #crum, devfc, etc.
stream=$3 #apm.pp, etc
savedir=$4
stash=$5
T1=$6
T2=$7


echo 'input vars'
echo $1 $2 $3 $4 $5 $6



# Some STASH codes for reference:-

#  04   = Theta after timestep (K)
#  010  = Specific humidity after timestep (kg/kg)
#  075  = Cloud number after timestep (#/kg?)
#  076  = Rain number
#  078  = Ice number
#  079  = Snow number
#  081  = Grapuel number
#  0408 = pressure on theta levels

#  083  = Activated soluble aerosol in liquid after timestep (?)
#  084  = Activated soluble aerosol in rain after timestep (?)
#  085  = Activated soluble IN aerosol in ice after timestep (?)
#  086  = Activated soluble aerosol in ice after timestep (?)
#  087  = Activated soluble IN aerosol in liquid after timestep (?)

#  0253 = Density*R*R (R is the radius of the Earth!)
#  0254 = Cloud liquid MR after timestep (kg/kg)
#  0272 = Rain MR after timestep (kg/kg)

#  0266 = Bulk cloud fraction (3D)
#  0267 = Liquid cloud fraction (3D)
#  0268 = Frozen cloud fraction (3D)
#  0272 = Rain after timestep (3D, kg/kg?)

#  0075 = Nd after timestep (3D)
#  0076 = Rain number after timestep (3D)
#  1208 = SW up TOA
#  1298 = cloud top Nd * weight
#  1299 = weight for 1298
#  1205 = SW up TOA corrected
#  2205 = LW up TOA
#  1207 = SW down TOA
#  1209 = SW up TOA clearsky
#  1210 = SW down surf clearsky
#  1211 = SW up surf clearsky
#  2206 = LW up TOA clearsky
#  2207 = LW down surf
#  2208 = LW down surf clearsky

#  02285 = oddust_diag
#  02300 = odaitsol
#  02301 = odaccsol
#  02302 = odcorsol
#  02303 = odaitins

#  2201 = Net downward LW
#  9202 = Very low cloud amount
#  9203 = Low cloud amount
#  9204 = Medium cloud amount
#  9205 = High cloud amount
# 16222 = Pressure at sea level (presumably can calc. all P from this and the eta levels?)
#  33001 = Aitken mode sol MR (kg/kg?)
#  33002 = Aitken mode sol number (#/kg?)
#  33003 = Accumulation mode sol number (#/kg?)
#  33004 = Accumulation mode sol number (#/kg?)
#  33005 = Coarse mode sol number (#/kg?)
#  33006 = Coarse mode sol number (#/kg?)

#  34120 = BC aitins (MMR)

# dust
#  0431 = dust bin 1 (MMR)
#  0432 = dust bin 2 (MMR)
#  0433 = dust bin 3 (MMR)
#  0434 = dust bin 4 (MMR)
#  0435 = dust bin 5 (MMR)
#  0436 = dust bin 6 (MMR)
#  17257= dust total (mu g m-3) 
#  38500= dust mass conc acc_sol (stash says kg m-3, so need to convert to ug m-3)
#  38501= dust mass conc cor_sol 
#  38502= dust mass conc acc_ins 
#  38503= dust mass conc cor_ins 
#  38696= dust mass conc sup_ins 
#  3440 = classic(? & modal) dust total dry dep flux (kg m-2 s-1) - NWP?
#  38233= dust dry dep acc_sol (moles s-1)
#  38234= dust dry dep cor_sol (moles s-1)
#  38235= dust dry dep acc_ins (moles s-1)
#  38236= dust dry dep cor_ins (moles s-1)
#  38676= dust dry dep sup_ins (moles s-1)
#  38576= dust total load (kg m-2)

#  17257= dust bin TOTAL concentration (mu g m-3) - may be NWP specific
#  34112= dust MMR acc_sol (kg kg-1)
#  34118= dust MMR cor_sol (kg kg-1)
#  34123= dust MMR acc_ins (kg kg-1)
#  34115= dust MMR cor_ins (kg kg-1)
#  34263= dust MMR sup_ins (kg kg-1)
#  3441= dust dry dep from L1 bin 1 (kg m-2 s-1)
#  3442= dust dry dep from L1 bin 2 (kg m-2 s-1)
#  3443= dust dry dep from L1 bin 3 (kg m-2 s-1)
#  3444= dust dry dep from L1 bin 4 (kg m-2 s-1)
#  3445= dust dry dep from L1 bin 5 (kg m-2 s-1)
#  3446= dust dry dep from L1 bin 6 (kg m-2 s-1)
#  34451= dust dey dep from L2 bin 1 (kg m-2 s-1)
#  34452= dust dey dep from L2 bin 2 (kg m-2 s-1)
#  34453= dust dey dep from L2 bin 3 (kg m-2 s-1)
#  34454= dust dey dep from L2 bin 4 (kg m-2 s-1)
#  34455= dust dey dep from L2 bin 5 (kg m-2 s-1)
#  34456= dust dey dep from L2 bin 6 (kg m-2 s-1)
#  4231= dust bin 1 large scale Precipitation (kg m-2 s-1)
#  4232= dust bin 2 large scale Precipitation (kg m-2 s-1)
#  4233= dust bin 3 large scale Precipitation (kg m-2 s-1)
#  4234= dust bin 4 large scale Precipitation (kg m-2 s-1)
#  4235= dust bin 5 large scale Precipitation (kg m-2 s-1)
#  4236= dust bin 6 large scale Precipitation (kg m-2 s-1)
#  5281= dust bin 1 convective precipitation (kg m-2 s-1)
#  5282= dust bin 2 convective precipitation (kg m-2 s-1)
#  5283= dust bin 3 convective precipitation (kg m-2 s-1)
#  5284= dust bin 4 convective precipitation (kg m-2 s-1)
#  5285= dust bin 5 convective precipitation (kg m-2 s-1)
#  5286= dust bin 6 convective precipitation (kg m-2 s-1)
#  38257= dust acc_sol wet dep (mol s-1)
#  38258= dust cor_sol wet dep (mol s-1)
#  38259= dust acc_ins wet dep (mol s-1)
#  38260= dust cor_ins wet dep (mol s-1)
#  38677= dust sup_ins wet dep (mol s-1)
#  38280= dust acc_sol impaction scavenging (mol s-1)
#  38281= dust cor_sol impaction scavenging (mol s-1)
#  38282= dust acc_ins impaction scavenging (mol s-1)
#  38283= dust cor_ins impaction scavenging (mol s-1)
#  38678= dust sup_ins impaction scavenging (mol s-1)


#  34102 = so4 nucsol
#  34104 = so4 aitsol
#  34105 = BC aitsol
#  34106 = OC aitsol
#  34108 = SO4 accsol
#  34109 = BC accsol
#  34110 = OC accsol
#  34111 = seasalt accsol
#  34114 = SO4 corsol
#  34115 = BC corsol
#  34116 = OC corsol
#  34117 = seasal corsol
#  34120 = BC aitins
#  34121 = OC aitins
#  34126 = OC nucins

#  34101 = nucsol
#  34103 = aitsol
#  34107 = accsol
#  34113 = corsol
#  34119 = aitins

#The folowing line causes everything after it up to EOF1 to be put into the
# atomic_query.qry file
cat > atomic_query.qry << EOF1

begin

T1>=$T1 
T1<=$T2

stash=$stash

end
EOF1


#Make the output dir if it does not already exist (-p option will prevent failure if it does)
mkdir -p $savedir/$run/atomic_output/$stash

echo 'Files will be ouput to: ' $savedir/$run/atomic_output/$stash

moo select -I atomic_query.qry moose:/$mass_dir/$run/$stream $savedir/$run/atomic_output/$stash/ ## -I option to fill-gaps-and-overwrite-smaller-files option b/c Azure spice has difficulty transferring robustly


