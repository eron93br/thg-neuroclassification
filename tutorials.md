# Tutorials

## Parcellation 

The `parcellation.py` script processes fMRI `.nii` files to extract BOLD time series. It performs the following steps:

1. **Input Data**: Accepts a preprocessed fMRI `.nii` file and a parcellation atlas.
2. **Region Mapping**: Maps each voxel in the fMRI data to a region defined by the atlas.
3. **Signal Extraction**: Computes the average BOLD signal for all voxels within each region.
4. **Output**: Produces a time series file where each row corresponds to a region and each column represents a time point.

This operation is essential for reducing high-dimensional fMRI data into region-specific signals for further analysis.
