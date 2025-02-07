GASSP station and ship data, which have been processed to be comparable to monthly mean model data are stored here.
Originally only station data for 2008 was provided, which is consistent with number size distribution (NSD) plotting code in this folder.

Currently, all GASSP data spanning 2000 to 2014 are provided as netcdf files.

Station-based NSD files contain arrays of concentrations over time (12 months, Jan to Dec) and size bins (unique for each station). There are no latitude, nor longitude dimensions to these arrays. Instead the metadata (Station_Lat and Station_Lon) give the station location. Concentrations in these files are the median (50th percentile) of observed values within the specified month. Each file also contains variables for the 16th and 84th percentiles, covering approximately the middle 2/3 of the data (the 'likely' range in IPCC language), in each size bin. Another variable 'dp_mid' provides the mid-point diameter of each size bin.

Ship-based NSD data have a distinct data structure. These files contain multiple variables of the same length for a) concentration, latitude index (N96), longitude index (N96), bin index (unique for each ship), 16th and 84th percentile concentrations. Files are separated by month, since the variables each have a substantial number of data points due to number of size bins and not all months have data. Again, 'dp_mid' indicates the mid-point diameter of each bin (in bin index order) and are unique for each set of ship-based observations.
