# Quantum-Enhanced Modeling and AI-Driven Narrative Reporting for Mariculture

Official companion repository for the paper:  
**"Quantum-Enhanced Modeling and AI-Driven Narrative Reporting for Mariculture"**  
*International Journal on Digital Libraries (IJDL)*, 2026.

---

## Overview

This repository provides the code, models, and evaluation pipelines for early-warning multi-pathogen disease classification in marine aquaculture under constrained data conditions.

The benchmark evaluates both **classical machine learning baselines** and **three hybrid quantum-classical architectures** (implemented in **PennyLane** and **PyTorch**) across a 4-fold multi-label stratified evaluation protocol. The models predict concurrent co-infections caused by three major marine pathogens (*Vibrio*, *Photobacterium*, and *Tenacibaculum*) using tabular inputs combining continuous environmental telemetry, biometric measurements, cyclical temporal encodings, and clinical Operational Welfare Indicators (OWIs).

---

## Repository Structure

```text
.
├── README.md                  # Project overview and reproduction instructions
├── qmodel_i.py                # Model I: Amplitude Embedding Hybrid QNN (CustomHybridQNN)
├── qmodel_ii.py               # Model II: Data Re-uploading QNN (DataReuploadingQNN)
├── qmodel_iii.py              # Model III: Quantum-Enhanced Feature MLP (QFeaturesMLP)
├── EXPERIMENTS.ipynb          # End-to-end training and cross-validation pipeline
├── METRICS.ipynb              # Performance evaluation, metrics, and visualization notebook
├── RESULTS_stratified.pkl     # Raw cross-validation output records (binary pickle format)
├── confmat_train.png          # Multi-label confusion matrices on training splits
├── confmat_test.png           # Multi-label confusion matrices on test splits
└── feature_importance.png     # Permutation feature importance distributions across models
```

### File Descriptions

* **`qmodel_i.py` (`CustomHybridQNN`)**:  
  Hybrid architecture combining a classical input projection layer (R^12 -> R^8) with **Amplitude Embedding** on n=3 qubits (2^3 = 8 amplitudes). The circuit consists of L=5 variational layers (parameterized R_Z, R_Y, R_X single-qubit rotations followed by a cyclic CNOT entanglement ring) and soft quantum weight dropout, measuring Pauli-Z expectation values to compute multi-label logits.
* **`qmodel_ii.py` (`DataReuploadingQNN`)**:  
  Multi-layer **Data Re-uploading** quantum classifier on n=3 qubits. Encodes 12 features across L=16 layers via cyclical R_X(x * pi) gates interleaved with trainable 3-axis rotation gates (R_Z, R_Y, R_X) and cyclic CNOT entanglers. Expectation values are mapped to class predictions using a compact linear head.
* **`qmodel_iii.py` (`QFeaturesMLP`)**:  
  **Quanvolutional-inspired quantum feature extractor**. Constructs k=10 random 3-qubit circuits (L=20 parametric gates each) to map the 12 input features into a non-linear 30-dimensional quantum expectation space, which is subsequently classified by a downstream classical `MLPClassifier`.
* **`EXPERIMENTS.ipynb`**:  
  Main training notebook. Runs a 4-fold `MultilabelStratifiedKFold` cross-validation split, min-max feature scaling, model fitting, and permutation feature importance computation across all classical and quantum models.
* **`METRICS.ipynb`**:  
  Computes Precision, Recall, and Weighted F1-scores across splits, formats results tables, and exports confusion matrix and feature importance plots.
* **`RESULTS_stratified.pkl`**:  
  Cross-validation execution records (splits, true labels, predicted logits/classes, fold indices, and permutation importance values).

---

## Input Features & Target Classes

Data are loaded from **`REAL_DATA.csv`** (not provided). The data will be made available upon reasonable request. Please contact the corresponding authors of the paper for more information.

### Input Features (12 Variables)
1. **Continuous Environmental & Biometrics (2)**:
   * `temp`: Water temperature (degrees C, MinMax-scaled)
   * `weight`: Individual fish weight (grams, MinMax-scaled)
2. **Cyclical Temporal Encoding (2)**:
   * `date_sin`: sin(2 * pi * month / 12)
   * `date_cos`: cos(2 * pi * month / 12)
3. **Discrete Operational Welfare Indicators (8 binary flags)**:
   * `emaciated`, `damaged_fins`, `missing_skin_skin_lesions`, `ulcers`, `exophothalmos`, `hemorrhages`, `swollen_abdomen`, `abnormal_coloration`

### Multi-Label Target Pathogens (3 Classes)
* `_vibrio` (*Vibrio spp.*)
* `_photobact` (*Photobacterium damselae*)
* `_tenacibac` (*Tenacibaculum maritimum*)

Samples can present no pathogen, a single pathogen, or complex co-infections (double or triple concurrent infections).

---

## Environment & Dependencies

### Prerequisites
* Python 3.10+
* Recommended: Virtual environment (`venv` or `conda`)

### Core Dependencies
* `torch`
* `pennylane`
* `scikit-learn`
* `iterative-stratification` (`iterstrat`)
* `pandas`, `numpy`, `matplotlib`, `tqdm`

---

## Usage & Reproduction

### 1. Running the Benchmark Pipeline
To execute the multi-label stratified cross-validation across all classical and quantum models:
```bash
jupyter notebook EXPERIMENTS.ipynb
```
The notebook:
1. Loads the preprocessed dataset (`REAL_DATA.csv`).
2. Applies 4-fold multi-label power-set stratification (`MultilabelStratifiedKFold`).
3. Trains and evaluates:
   * **Multi-Output Logistic Regression**
   * **Multi-Output Support Vector Classifier (SVC)**
   * **Classical MLP (Large)** (`hidden_layer_sizes=(100,)`)
   * **Classical MLP (Small)** (`hidden_layer_sizes=(15, 15)`)
   * **Quantum-Enhanced MLP (Large & Small)** (`QFeaturesMLP`)
   * **Amplitude Embedding QNN** (`CustomHybridQNN`)
   * **Data Re-uploading QNN** (`DataReuploadingQNN`)
4. Calculates permutation feature importances and saves raw outputs to `RESULTS_stratified.pkl`.

### 2. Computing Metrics & Generating Plots
To analyze the generated cross-validation results and reproduce paper tables/figures:
```bash
jupyter notebook METRICS.ipynb
```
This notebook aggregates fold metrics (Precision, Recall, Weighted F1), displays confusion matrices for train/test partitions, and outputs summary plots (`confmat_test.png`, `feature_importance.png`).

---

## Summary of Evaluated Architectures

| Architecture | Paradigm | Classical Params | Quantum Wires (n) | Quantum Gates (L) |
| :--- | :---: | :---: | :---: | :---: |
| **Multi-Output Logistic Regression** | Classical | 39 | — | — |
| **Multi-Output SVC** | Classical | Non-parametric | — | — |
| **Classical MLP (Small)** | Classical | 483 | — | — |
| **Classical MLP (Large)** | Classical | 1,603 | — | — |
| **Amplitude Embedding QNN** (`CustomHybridQNN`) | Hybrid (PyTorch + PennyLane) | 686 | 3 | 60 |
| **Data Re-uploading QNN** (`DataReuploadingQNN`) | Variational Quantum | 12 | 3 | 96 |
| **Quantum-Enhanced MLP (Small)** (`QFeaturesMLP`) | Feature Extraction + MLP | 753 | 3 | 200 |
| **Quantum-Enhanced MLP (Large)** (`QFeaturesMLP`) | Feature Extraction + MLP | 3,403 | 3 | 200 |

---

## Citation

```bibtex
@article{marinet_ijdl_2026,
  title   = {Quantum-Enhanced Modeling and AI-Driven Narrative Reporting for Mariculture},
  journal = {International Journal on Digital Libraries},
  year    = {2026},
  note    = {Under Review}
}
```

---

## License

This project is licensed under the MIT License.
