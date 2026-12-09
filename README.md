# Diabetes Classification Using LSTM

**CAP 5610 — Machine Learning | University of Central Florida**

**Author:** Xavier Ijewere  
**Semester:** Fall 2026

## 1. Project Overview

This project implements a Long Short-Term Memory (LSTM) neural network to classify individuals into three diabetes-related categories using the CDC BRFSS 2015 Diabetes Health Indicators dataset.

The main objective is to investigate how well an LSTM can classify diabetes status from health indicators and how different hyperparameters and class-weighting strategies affect performance, particularly for the underrepresented Prediabetes class.

This LSTM implementation was developed as part of a group project comparing four deep learning architectures: MLP, CNN, LSTM, and FT-Transformer.

## 2. Dataset

**Dataset:** CDC Diabetes Health Indicators (BRFSS 2015)

**Source:** https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

**Required file:** `diabetes_012_health_indicators_BRFSS2015.csv`

The dataset contains 253,680 observations, 21 input features, and three target classes:

| Class | Description | Samples |
|---|---|---:|
| 0 | No Diabetes | 213,703 |
| 1 | Prediabetes | 4,631 |
| 2 | Diabetes | 35,346 |

Prediabetes represents approximately 1.83% of the dataset, creating a significant class imbalance.

**Note:** The dataset is not included in this repository and must be downloaded separately.

## 3. Tools and Libraries

The project was developed in Google Colab using Python.

Main libraries:

- TensorFlow / Keras
- NumPy
- pandas
- scikit-learn
- Matplotlib

## 4. Data Preprocessing

The dataset was divided using a stratified 70/15/15 training, validation, and testing split with `random_state=42`.

| Partition | Samples |
|---|---:|
| Training (70%) | 177,576 |
| Validation (15%) | 38,052 |
| Testing (15%) | 38,052 |

`StandardScaler` was fitted exclusively on the training features and then applied to the validation and test sets to prevent data leakage.

The input features were reshaped from `(samples, 21)` to `(samples, 21, 1)` to match the input format required by the LSTM.

Because the dataset contains tabular health indicators rather than time-series observations, the sequence is artificial and does not represent changes over time.

## 5. LSTM Architecture

The selected model uses the following architecture:

| Layer | Configuration |
|---|---|
| Input | (21, 1) |
| LSTM | 64 units |
| Dropout | 0.3 |
| Dense | 32 neurons, ReLU |
| Output | 3 neurons, Softmax |

**Training configuration:**

- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Sparse categorical cross-entropy
- Batch size: 128
- Maximum epochs: 15
- Early stopping: Patience of 3, monitoring validation loss
- Model selection: Validation macro-F1

## 6. Hyperparameter Experiments

### Architecture Tuning

Three configurations were initially tested using balanced class weights:

| LSTM Units | Dropout | Learning Rate | Validation Macro-F1 |
|---|---:|---:|---:|
| 32 | 0.2 | 0.001 | 0.4052 |
| 64 | 0.3 | 0.001 | 0.4112 |
| 128 | 0.5 | 0.0005 | 0.4002 |

The 64-unit configuration achieved the highest validation macro-F1 among the tested architectures and was selected for further experiments.

### Class-Weighting Experiments

Five class-weighting strengths were compared to investigate the effect of class imbalance.

The adjusted class weights were calculated using:

`adjusted_weight = balanced_weight ** alpha`

| Alpha | Validation Accuracy | Validation Macro-F1 | Prediabetes Recall |
|---|---:|---:|---:|
| 0.00 | 84.81% | 0.3648 | 0% |
| 0.50 | 82.95% | 0.4461 | 0% |
| 0.65 | 80.78% | 0.4427 | 0% |
| 0.80 | 77.07% | 0.4357 | 0% |
| 1.00 | 60.32% | 0.4112 | 33.57% |

The soft-weighted configuration (`alpha = 0.5`) achieved the highest validation macro-F1 and was selected as the final configuration.

## 7. Results and Findings

The selected LSTM achieved:

| Metric | Validation Result |
|---|---:|
| Accuracy | 82.95% |
| Macro-F1 | 0.4461 |
| No Diabetes F1 | 0.9032 |
| Prediabetes F1 | 0.0000 |
| Diabetes F1 | 0.4352 |

The results demonstrate an important trade-off:

- Without class weighting, the model achieved high accuracy but failed to identify Prediabetes.
- Fully balanced weights improved Prediabetes recall to 33.57%, but substantially reduced accuracy and introduced many false positives.
- Softer weights improved macro-F1 and overall accuracy but still failed to detect Prediabetes.

An earlier fully balanced LSTM achieved 60.26% test accuracy and 0.4093 test macro-F1. These results belong to a different configuration and should not be interpreted as the selected soft-weighted model's test performance.

**The selected model's reported results are validation results. An independent final test evaluation of that configuration is not presented.**

## 8. How to Run the Notebook

1. Download the dataset from the Kaggle link provided above.
2. Extract `diabetes_012_health_indicators_BRFSS2015.csv`.
3. Open `LSTM.ipynb` in Google Colab using the notebook file in this repository.
4. Upload the dataset to the Colab runtime or update the dataset path in the notebook.
5. Ensure the required Python libraries are installed.
6. Run the notebook cells in order, starting with data loading and preprocessing.
7. Review the training outputs, classification reports, and confusion matrices.

The experiments train models from scratch. Pretrained model weights are not required.

**Note:** If the Colab runtime is restarted, files uploaded directly to the runtime must be uploaded again.

## 9. Limitations and Future Work

The main limitation is the severe class imbalance, especially the small number of Prediabetes observations.

Although the selected LSTM achieved relatively strong accuracy and macro-F1, it failed to detect Prediabetes cases. Consequently, it should not be considered suitable for clinical diagnosis.

Additionally, the LSTM processes tabular features as an artificial sequence rather than naturally ordered time-series data.

Potential improvements include:

- Alternative imbalance-handling and sampling techniques
- Additional class-weight and decision-threshold tuning
- Alternative feature representations
- Repeated experiments with different random seeds
- Evaluation on independent datasets

## 10. References

Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

Diabetes Health Indicators Dataset: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset

---

**Project:** CAP 5610 — Machine Learning, Fall 2026  
**Institution:** University of Central Florida  
**LSTM Implementation:** Xavier Ijewere
