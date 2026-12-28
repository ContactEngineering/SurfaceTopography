`to_netcdf` and `to_zarr_pyramid` convert and write the heights block by block instead of through copies of the whole array (3 to 4 times its size); the files are unchanged
