# Tensor-Based Hypergraph Learning SZ and ADHD classification

## Table of contents

- [Introduction](#introduction)
- [Environment Setup](#environment-setup)
- [Framework Execution Workflow](#framework-execution-workflow)
- [Citting us](#citting-us)

<a name="introduction"> </a>
## Introduction 

Python code implementation related to the article **_Tensor-Based Hypergraph Learning for
Schizophrenia and ADHD Classification_**. 

This repository provides the complete implementation of the methods presented in our paper, enabling researchers to reproduce our results and apply our tensor-based hypergraph learning framework to their own neuroimaging datasets for schizophrenia and ADHD classification tasks.

**Authors: Eronides F. da Silva Neto, Breno C. Bispo and Juliano B. Lima.**

<a name="environment-setup"> </a>
## Environment Setup

To ensure reproducibility, it is recommended to use a virtual environment (e.g., venv or conda). Install the necessary dependencies using the provided `requirements.txt` file:

```
pip install -r requirements.txt
```

<a name="framework-execution-workflow"> </a>
## Framework Execution Workflow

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
- NOTE: This process take some time based on the size of your fMRI dataset! COBRE ≈ 8 minutes, ADHD-200 (NYU) ≈ 11 minutes.

### 4. Computation of the $\mathcal{M}$ matrices (feature extraction)
- Constructs high-order functional brain networks using the O-information (OI) metric to capture multi-node interactions.
- Run `feature_extraction.py`. Note that this step needs the phenotypic associated with your dataset. The files correspondents to fMRI files from COBRE/ADHD-200 are available in assets folder (`fMRI_labels.csv` and `NYU_phenotypic.csv`).
- `Computing_Hypergraph_Spectral_Features_(Mean_tubal_scalars_profiles ADHD-200).ipynb` notebook, located in `notebooks` folder presents a brief routine to compute for ADHD-200. 

### 5. Evaluation of Machine Learning Models
- Run `python evaluate.py` to evaluate the selected ML models based on our hypergraph learning framework using 5-fold cross-validation. Please edit the code to set the dataset that you are using (COBRE/ADHD-200). This evaluation code is based on LASSO parameter $\textit{C}=1$.

### 6. Explainability and Interpretability Analysis

- `Computing_Hypergraph_Spectral_Features_(Mean_tubal_scalars_profiles ADHD-200).ipynb`
    - Notebok with feature extraction applied to ADHD-200 dataset. 
- `Discriminative_ROIs_for_Patient_Characterization_based_on_brain_subnets.ipynb`
    - Notebok with functional connectivity derived from mean hypergraph spectral modes.
- `Explainable_Analysis_based_on_HG_Learning_Framework.ipynb`
    - Explainable SHAP analysis for best models evaluated within the framework. 
- `Brain_Functional_Connectivity_based_on_Average_HG_Modes.ipynb`
    - Brain connectome plot with top ROIs related to FC of COBRE and ADHD-200 dataset. 

<a name="citting-us"> </a>
## Citing us

TBD 

## Acknowledgments

This work was supported in part by CNPq under grant no. 140151/ 2022–2, 442238/2023–1, 312935/2023–4 and 405903/2023–5, CAPES under grant no. 88881.311848/2018–01, 88887.899136/2023–00, and FACEPE under grant no. APQ-1226–3.04/22.
