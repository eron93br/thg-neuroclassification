# Part of the codes related to the paper entitled "Tensor-Based Hypergraph Learning for Schizophrenia and ADHD Classification"
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

# TODO: Define the folder containing the .csv files
folder_path = 'COBRE_parcellation_time_series'

# Initialize a StandardScaler for z-score normalization
scaler = StandardScaler()

# Iterate through all files in the folder
for file_name in os.listdir(folder_path):
    if file_name.endswith('.csv'):
        file_path = os.path.join(folder_path, file_name)
        
        # Load the CSV file into a DataFrame
        df = pd.read_csv(file_path)
        
        # Apply z-score normalization to each column separately
        normalized_data = scaler.fit_transform(df)
        normalized_df = pd.DataFrame(normalized_data, columns=df.columns)
        
        # Save the normalized DataFrame back to a new CSV file
        # Create the destination folder if it does not exist
        output_folder_path = folder_path + '_normalized'
        os.makedirs(output_folder_path, exist_ok=True)
        
        # Define the output file path
        output_file_path = os.path.join(output_folder_path, f'normalized_{file_name}')
        
        # Save the normalized DataFrame to the output file
        normalized_df.to_csv(output_file_path, index=False)

print("Normalization complete for all .csv files.")
