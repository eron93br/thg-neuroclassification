# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import os
import pandas as pd
import numpy as np
from thoi.measures.gaussian_copula import nplets_measures
from itertools import combinations, permutations
from ast import literal_eval
from tqdm import tqdm

class BrainHyperGraph:
    def __init__(self, csv_file):
        self.csv_file = csv_file
        self.X = pd.read_csv(csv_file).to_numpy() # matriz T x N
        self.T = self.X.shape[0]  # Number of time points
        self.M = 3
        self.N = self.X.shape[1]  # Number of ROIs
        self.A = None 
        self._create_hois()

    def _generate_triplets(self, indices):
        return [list(triplet) for triplet in combinations(indices, 3)]
    
    def _create_hois(self):
        indices = list(range(self.N))
        triplets = [list(triplet) for triplet in self._generate_triplets(indices)]        
        metrics_tensor = nplets_measures(self.X, triplets) # tensor!
        metrics_list = ["Oinfo"] #["tc", "dtc", "Oinfo", "Sinfo"]
        output_df = pd.DataFrame(columns=metrics_list)

        rows = [
            {
                #"tc": metrics_tensor[i, 0, 0].item(),
                #"dtc": metrics_tensor[i, 0, 1].item(),
                "Oinfo": metrics_tensor[i, 0, 0].item(),
                #"Sinfo": metrics_tensor[i, 0, 3].item(),
                "nplets": triplets[i]
            }
            for i in range(len(triplets))
        ]
        
        output_df = pd.DataFrame(rows)

        # Convert list of lists to list of tuples
        tlabels = [tuple(lst) for lst in output_df['nplets']]
        joined = [str(tup) for tup in tlabels]  # Convert tuples to string representations
        triangles_labels = [literal_eval(s) for s in joined]  # Safely evaluate the string back to tuples
        
        # Extract metrics
        hoi_oi = output_df['Oinfo']
        #hoi_dtc = output_df['dtc']
        #hoi_tc = output_df['tc']
        #hoi_s = output_df['Sinfo']

        # Define zero tensors
        Zero_tensor = np.zeros([self.N] * self.M)
        A_tensor_oi = Zero_tensor.copy()
        #A_tensor_tc = Zero_tensor.copy()
        #A_tensor_dtc = Zero_tensor.copy()
        #A_tensor_s = Zero_tensor.copy()

        # Populate tensors
        for i, ind in enumerate(triangles_labels):
            permut = list(permutations(ind))
            for p in permut:
                A_tensor_oi[p] = hoi_oi[i]
                #A_tensor_tc[p] = hoi_tc[i]
                #A_tensor_dtc[p] = hoi_dtc[i]
                #A_tensor_s[p] = hoi_s[i]

        self.A = {
            "Aoi": A_tensor_oi,
            #"Atc": A_tensor_tc,
            #"Adtc": A_tensor_dtc,
            #"As": A_tensor_s
        }

    def get_tensor(self, metric):
        return self.A[metric]

def get_csv_files(folder_path):
    csv_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.endswith('.csv') and os.path.isfile(os.path.join(folder_path, f))
    ]
    return csv_files

def clean_filename(filename):
    basename = os.path.basename(filename)
    # Remove .npz extension if present
    if basename.endswith('.npz'):
        basename = basename[:-4]
    # Remove .csv extension if present
    elif basename.endswith('.csv'):
        basename = basename[:-4]
    
    # Remove 'adjacency_tensors_' prefix if present
    if basename.startswith('adjacency_tensors_'):
        basename = basename[len('adjacency_tensors_'):]
    
    # Remove 'normalized_ts_' prefix if present
    if basename.startswith('normalized_ts_'):
        basename = basename[len('normalized_ts_'):]
    
    return basename

if __name__ == "__main__":
    folder = 'parcellation_N_90_normalized'  # TODO: adjust the input folder correspondent to the .csv files input
    csv_list = get_csv_files(folder)

    # TODO: adjust the output_folder
    output_folder = 'fMRI_tensors90'
    os.makedirs(output_folder, exist_ok=True)  # Create folder if it doesn't exist

    for csv_file in tqdm(csv_list, desc="Creating Adjacency tensors from hyperedge weights.."):
        print(csv_file)
        A = BrainHyperGraph(csv_file).get_tensor('Aoi') 
        output_filename = f'adjacency_tensors_{clean_filename(csv_file)}.npz'
        output_path = os.path.join(output_folder, output_filename)
        np.savez(output_path, A=A)
