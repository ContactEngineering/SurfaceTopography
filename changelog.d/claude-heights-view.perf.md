`to_netcdf` and `to_zarr_pyramid` evaluate rescaling and detrending steps block by block:
writing a detrended map no longer holds a second copy of its heights
