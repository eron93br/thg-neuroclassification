# thg-neuroclassification

Python code implementation related to the article **_Tensor-Based Hypergraph Learning for
Schizophrenia and ADHD Classification_**. 

**Authors: Eronides F. da Silva Neto, Breno C. Bispo and Juliano B. Lima.**

## Environment Setup

To ensure reproducibility, it is recommended to use a virtual environment (e.g., venv or conda). Install the necessary dependencies using the provided `requirements.txt` file:

```
pip install -r requirements.txt
```

## Execution Workflow

The pipeline is organized into modular stages. **Please review all `TODO` annotations within the source code**, as these markers indicate where you must adjust filepaths, filenames, and parameters to match your specific fMRI dataset and local environment.

You may execute the full pipeline in the order listed below or run specific modules as needed.

### 1. Parcellation from raw fMRI data
- Choose your fMRI dataset, set the input folder with the `.nii.gz.` files.
- Run `python parcellation.py`.  Note that generates the parcellated time series in the output folder defined. 
    
### 2. Time Series Normalization
- Based on the previous step defined time series, performs temporal normalization.
- Run `python postprocessing.py`. The output will be the normalize time series in the output folder defined. 
    
### 3. Hypergraph Construction using OI metric.
- Constructs high-order functional brain networks by calculating adjacency tensors based on the extracted fMRI time series. This stage utilizes the O-information (OI) metric.
- Run `python compute_adj_tensors.py`. One more time, please adjust the correspondent folders filepaths and filenames.

### 4. Computation of the $\mathcal{M}$ matrices (feature extraction)
- Constructs high-order functional brain networks using the O-information (OI) metric to capture multi-node interactions.


## Acknowledgments

This work was supported in part by CNPq under grant no. 140151/ 2022–2, 442238/2023–1, 312935/2023–4 and 405903/2023–5, CAPES under grant no. 88881.311848/2018–01, 88887.899136/2023–00, and FACEPE under grant no. APQ-1226–3.04/22.
