# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import os
import numpy as np
import pandas as pd

from tensors import tprod, t_expand, sym_order
from ttensor import ttensor, teig
from ttensor import tensor2sym


def get_csv_files(folder_path, format):
    return [f for f in os.listdir(folder_path) if f.endswith(format) and os.path.isfile(os.path.join(folder_path, f))]

def extract_number(filename):
    number_str = filename.replace('fmri_', '').replace('.nii', '')
    return int(number_str.lstrip('0'))

# This procedure is based on two kind of inputs, the Adjacency tensors previous calculated and the 
# information related to the subjects of the dataset. This implementation will differ for different
# fMRI datasets. Below is a possible implementation for COBRE dataset, followed by ADHD-200.

if __name__ == "__main__":
    ffiles = get_csv_files(folder_path='COBRE_fMRI', format='.nii') # TODO: adjust based on your path!
    fmri_files = [extract_number(f) for f in ffiles]
    fmri_files = [x for x in fmri_files if x != 40075]
    df_labels = pd.read_csv('assets/fMRI_labels.csv')
    N = 90
    dataset =  'COBRE'

    print(f'Creatin Hypergraph Spectral Features for {dataset} dataset with $N={N}$ ROIs')
    # Label 0 - HC
    r0 = []
    m_c0 = []
    # Label 1 - SZ
    r1 = []
    m_c1 = []

    for fmri in fmri_files:
        y = int(df_labels[df_labels['ID'] == fmri]['Subject Type'].values[0])
        A = np.load(f'fMRI_tensors90/adjacency_tensors_fmri_00{fmri}.nii.npz')
        A = A["A"]
        As = tensor2sym(A)  
        N1, N2, N3 = As.shape
        # Adjacency Tensor
        As = ttensor(data=As)  
        As_fft = As.fft

        # HC Class (class 0)
        if(y==0):
            # Get the magnitude of the adjacency tensor in the Fourier domain
            As_fft_abs = np.abs(As_fft) 
            r0.append(As_fft_abs)
            k_mean_tubal_scalars = np.zeros(N3)
            for k in range(N3):
                # For each frontal slice of As_fft_abs, compute the mean of elements above the diagonal (since the matrix is symmetric)
                k_mean_tubal_scalars[k] = np.mean(As_fft_abs[:, :, k][np.triu_indices(N1, k=1)])
            # array
            m_c0.append(k_mean_tubal_scalars[:N1])
        # Patient Class (class 1)
        else:
            # Get the magnitude of the adjacency tensor in the Fourier domain
            As_fft_abs = np.abs(As_fft) 
            r1.append(As_fft_abs)
            k_mean_tubal_scalars = np.zeros(N3)
            for k in range(N3):
                # For each frontal slice of As_fft_abs, compute the mean of elements above the diagonal (since the matrix is symmetric)
                k_mean_tubal_scalars[k] = np.mean(As_fft_abs[:, :, k][np.triu_indices(N1, k=1)])
            # array
            m_c1.append(k_mean_tubal_scalars[:N1])

    # Save the features based on hypergraph spectral features computed
    np.savez(f'{dataset}_oi_{N}_mts0', data=m_c0)
    np.savez(f'{dataset}_oi_{N}_mts1', data=m_c1)


# For ADHD-200 use the routine, below or see Computing_Hypergraph_Spectral_Features_(Mean_tubal_scalars_profiles ADHD-200).ipynb
# in notebooks folder of this project.

# # ADHD-200 routine
# def pad_ids(id_list, length=7):
#     return [str(x).zfill(length) for x in id_list]

# csv_path = '/Volumes/SSD500/ADHD200 Preproc Athena/ADHD200_AAL_TCs_filtfix/NYU/NYU_phenotypic.csv'
# adhd200 = pd.read_csv(csv_path)
# print(f'Initially we have {len(adhd200)} fMRI files in the ADHD200 dataset')

# hc_labels = pad_ids(adhd200.loc[adhd200["DX"] == 0, "ScanDir ID"].astype(str).tolist())
# ad_labels = pad_ids(adhd200.loc[adhd200["DX"] != 0 , "ScanDir ID"].astype(str).tolist())

# # Remove broken fMRI files
# hc_to_remove = {'0010055'}
# ad_to_remove = {'0010016', '0010098', '0010105', '0010027', '0010127'}

# # clean operation
# hc_labels.remove('0010055')
# ad_labels = [x for x in ad_labels if x not in ad_to_remove]

# print(f'We have {len(hc_labels)} HCs in the dataset')
# print(f'We have {len(ad_labels)} ADs in the dataset')

# import itertools

# ii_metrics = ['A_ii', 'A_tc']
# atlas_op = [90, 116]

# pairs = list(itertools.product(ii_metrics, atlas_op))

# for metric, atlas in itertools.product(ii_metrics, atlas_op):
#     print(f'Generating features for the combination: {metric} and {atlas}')
#     # -------  Label 0 - HC
#     r0 = []
#     m_c0 = []

#     # ------- HC Routine -------
#     for fmri in hc_labels:
#         A = np.load(f'adhd200_tensors_n{atlas}/adh_adjacency_tensors_aal{atlas}_{fmri}.npz')
#         As = tensor2sym(A[metric])
#         N1, N2, N3 = As.shape
#         # Adjacency Tensor
#         As = ttensor(data=As)
#         As_fft = As.fft
#         # Get the magnitude of the adjacency tensor in the Fourier domain
#         As_fft_abs = np.abs(As_fft)
#         r0.append(As_fft_abs)
#         k_mean_tubal_scalars = np.zeros(N3)
#         for k in range(N3):
#             # For each frontal slice of As_fft_abs, compute the mean of elements above the diagonal (since the matrix is symmetric)
#             k_mean_tubal_scalars[k] = np.mean(As_fft_abs[:, :, k][np.triu_indices(N1, k=1)])
#         # array
#         m_c0.append(k_mean_tubal_scalars[:atlas])

#     # ------- Label 1 - AD
#     r1 = []
#     m_c1 = []

#     # ------- AD Routine -------
#     for fmri in ad_labels:
#         A = np.load(f'adhd200_tensors_n{atlas}/adh_adjacency_tensors_aal{atlas}_{fmri}.npz')
#         As = tensor2sym(A[metric])
#         N1, N2, N3 = As.shape
#         # Adjacency Tensor
#         As = ttensor(data=As)
#         As_fft = As.fft
#         # Get the magnitude of the adjacency tensor in the Fourier domain
#         As_fft_abs = np.abs(As_fft)
#         r1.append(As_fft_abs)
#         k_mean_tubal_scalars = np.zeros(N3)
#         for k in range(N3):
#             # For each frontal slice of As_fft_abs, compute the mean of elements above the diagonal (since the matrix is symmetric)
#             k_mean_tubal_scalars[k] = np.mean(As_fft_abs[:, :, k][np.triu_indices(N1, k=1)])
#         # array
#         m_c1.append(k_mean_tubal_scalars[:atlas])

#     # Save the results in .npz files
#     # adhd200_tc_90_mts1.npz
#     np.savez(f'journal-results/adhd_{metric[-2:]}_{atlas}_mts0.npz', data=m_c0)
#     np.savez(f'journal-results/adhd_{metric[-2:]}_{atlas}_mts1.npz', data=m_c1)