Reading HDF5 files counts links towards the limit as their groups are read, so deep files with wide groups no longer hold millions of names in memory
