# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import os
import pandas as pd
from nilearn.maskers import NiftiLabelsMasker
from nilearn import image
from tqdm import tqdm

# Settings
# TODO: adjust here the folder that you .nii.gz files are located
folder_path = "COBRE_fMRI"
# TODO: adjust here the output folder that you want to locate the .csv files related to the time series
output_folder = "COBRE_parcellation_time_series"
atlas_path = "assets/AAL_resampled.nii" # Ensure this is in MNI space
os.makedirs(output_folder, exist_ok=True)

# 1. Initialize the Masker (Handles resampling and averaging automatically)
# interpolation='nearest' ensures atlas labels stay as integers
masker = NiftiLabelsMasker(labels_img=atlas_path, resampling_target="data", 
                           standardize=False, detrend=False)

fmri_list = [f for f in os.listdir(folder_path) if f.endswith(".nii")]

for fmri_file in tqdm(fmri_list):
    file_path = os.path.join(folder_path, fmri_file)
    
    # 2. Extract time series (fit_transform handles the math you did manually)
    time_series = masker.fit_transform(file_path)
    
    # 3. Get labels (excluding background 0)
    labels = masker.labels_
    roi_names = [f"ROI_{l}" for l in labels if l != 0]

    # 4. Save
    df = pd.DataFrame(time_series, columns=roi_names)
    output_file = os.path.join(output_folder, f"ts_{fmri_file.replace('.nii', '.csv')}")
    df.to_csv(output_file, index=False)
