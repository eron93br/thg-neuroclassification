# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import os
import pandas as pd
import numpy as np
from itertools import permutations
from ast import literal_eval
from tqdm import tqdm

def build_adjacency_tensors(file, N):
    M = 3
    df = pd.read_csv(file)

    tlabels = [tuple(lst) for lst in df['nplets']]
    joined = [''.join(tup) for tup in tlabels]
    triangles_labels = [tuple(literal_eval(s)) for s in joined]

    # metrics avaliable on Thoi library, adjust here if you want a different metric!
    hoi = df['Oinfo']
    # hoi = df['Oinfo']
    # hoi =  df['dtc']
    # hoi = df['tc']
    # hoi = df['Sinfo']
    
    # Set initial tensors with zero values
    Zero_tensor = np.zeros(np.full(M, N))
    A_tensor = Zero_tensor.copy()

    # Place the tensor values 
    for i, ind in enumerate(triangles_labels):
        permut = list(permutations(ind))
        for p in permut:
            A_tensor[p] = hoi[i]

    return A_tensor

def get_csv_files(folder_path):
    csv_files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if f.endswith('.csv') and os.path.isfile(os.path.join(folder_path, f))
    ]
    return csv_files

def clean_filename(filename):
    basename = os.path.basename(filename)
    result = basename[:-4] if basename.endswith('.csv') else basename    
    return result

if __name__ == "__main__":
    folder = 'hois_results'  # TODO: adjust the input folder correspondent to the .csv files input
    csv_list = get_csv_files(folder)

    # TODO: adjust the output_folder
    output_folder = 'fMRI_tensors2'
    os.makedirs(output_folder, exist_ok=True)  # Create folder if it doesn't exist

    for csv_file in tqdm(csv_list, desc="Creating Adjacency tensors from hyperedge weights.."):
        A = build_adjacency_tensors(csv_file)

        output_filename = f'adjacency_tensors_{clean_filename(csv_file)}.npz'
        output_path = os.path.join(output_folder, output_filename)

        np.savez(output_path, A=A)
