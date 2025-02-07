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
#  0431 = dust bin 1 (MMR)
#  0432 = dust bin 2 (MMR)
#  0433 = dust bin 3 (MMR)
#  0434 = dust bin 4 (MMR)
#  0435 = dust bin 5 (MMR)
#  0436 = dust bin 6 (MMR)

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

moo select atomic_query.qry moose:/$mass_dir/$run/$stream $savedir/$run/atomic_output/$stash/


