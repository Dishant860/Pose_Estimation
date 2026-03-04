# 🛸 CR3BP Periodic Orbit Classification and Mapping using Neural Networks

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Orbit%20Mapper-red)](https://pytorch.org/)
[![Keras](https://img.shields.io/badge/Keras-Orbit%20Classifier-brightgreen)](https://keras.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

A machine learning pipeline for classifying and mapping periodic orbits in the **Circular Restricted Three-Body Problem (CR3BP)**. This project uses two sequential Neural Networks — an **Orbit Classifier (MLP)** and a **Periodic Orbit Mapper (MLP)** — alongside a **Hamiltonian Neural Network (HNN)** to propagate periodic orbits based on initial conditions.

---

## 📌 Project Overview

In the CR3BP, spacecraft trajectories can be either **periodic** (stable, repeating orbits) or **non-periodic** (chaotic/irregular). This project builds an end-to-end pipeline that:

1. **Classifies** whether a given orbit's initial conditions correspond to a Periodic or Non-Periodic orbit.
2. **Maps** Non-Periodic orbits to the nearest initial conditions of the next possible Periodic orbit.
3. **Propagates** Periodic orbits using a Hamiltonian Neural Network (HNN) based on initial conditions *(HNN module — coming soon)*.
4. **Validates** the Mapper output by propagating predicted initial conditions *(Validation module — coming soon)*.

---

## 🗂️ Project Structure

```
FINAL_POSE_ESTIMATION_CODE_FILE/
│
├── dataset/
│   ├── base_dataset/                               # Raw JPL orbit JSON files
│   │   ├── jpl_DRO_orbits.json
│   │   ├── jpl_halo_L1_orbits.json
│   │   ├── jpl_halo_L2_orbits.json
│   │   ├── jpl_halo_L3_orbits.json
│   │   ├── jpl_halo_S_L1_orbits.json
│   │   ├── jpl_halo_S_L2_orbits.json
│   │   ├── jpl_halo_S_L3_orbits.json
│   │   ├── jpl_lyapunov_L1_orbits.json
│   │   ├── jpl_lyapunov_L2_orbits.json
│   │   ├── jpl_lyapunov_L3_orbits.json
│   │   └── random_initial_conditions_10t.csv       # Non-Periodic orbit initial conditions
│   │
│   ├── pre_processing_files/                       # Preprocessing Notebooks
│   │   ├── CR3BPtrajGenerator.ipynb                # Trajectory generation for Non-Periodic orbits
│   │   └── JSON_to_CSV_Converter.ipynb             # Converts JPL JSON files to CSV format
│   │
│   └── processed_dataset/                          # Final merged CSV datasets
│       ├── merged_dataset_periodic_only_half1.csv
│       ├── merged_dataset_periodic_only_half2.csv
│       ├── merged_dataset_test.csv                 # Test split (used by main notebooks)
│       └── merged_dataset_train.csv                # Train split (used by training notebooks)
│
├── Model_Training_Files/                           # Training Notebooks for both models
│   ├── Orbital_Classifier_TrainingFile.ipynb       # Training notebook — Orbit Classifier
│   └── periodic_orbit_mapper_TrainingFile.ipynb    # Training notebook — Orbit Mapper
│
├── models_MLP_orbit_classifier/                    # Saved Orbit Classifier model artifacts
│   ├── model_metadata.pkl
│   ├── orbital_classifier_mlp.h5                   # Trained Keras model weights
│   └── orbital_scaler.pkl                          # Feature scaler (StandardScaler)
│
├── models_MLP_orbit_mapper/                        # Saved Orbit Mapper model artifacts
│   ├── best_model.pth                              # Best trained PyTorch model checkpoint
│   ├── metadata.json                               # Model metadata and configuration
│   ├── scaler_input.pkl                            # Input feature scaler
│   ├── scaler_output.pkl                           # Output feature scaler
│   └── training_history.png                        # Training loss/metrics plot
│
├── outputs/                                        # All prediction output CSVs land here
│   ├── merged_dataset_test_all_predictions.csv
│   ├── merged_dataset_test_non_periodic_orbits_orbit_finder....csv
│   ├── merged_dataset_test_non_periodic_orbits_predicted_p....csv
│   ├── merged_dataset_test_non_periodic_orbits.csv
│   └── merged_dataset_test_periodic_orbits.csv
│
├── venv/                                           # Python virtual environment (do not modify)
├── Orbital_Classifier.ipynb                        # ⭐ MAIN: Run Orbit Classifier
├── periodic_orbit_mapper.ipynb                     # ⭐ MAIN: Run Periodic Orbit Mapper
├── ReadMe.txt                                      # Original readme
└── requirements.txt                                # Python dependencies
```

---

## 🔄 Project Workflow

> Refer to the pipeline diagram image for a full visual overview.

```
Raw Dataset (JPL JSON + Random ICs)
        │
        ▼
  Data Pre-Processing
  (JSON → CSV, Trajectory Generation, Merging, Train/Test Split)
        │
        ▼
  Merged Dataset  ──  Features: x, y, z, Vx, Vy, Vz, Jacobi Constant
        │
        ▼
┌──────────────────────────────────┐
│    First Neural Network          │
│  (MLP — Orbit Classifier)        │
└──────────┬───────────────────────┘
           │  Classify
    ┌──────┴──────┐
    ▼             ▼
Periodic     Non-Periodic
Orbits         Orbits
  │               │
  ▼               ▼
HNN          Second Neural Network
Propagates   (MLP — Periodic Orbit Mapper)
Orbit              │
(coming            ▼
 soon)    Predict Nearest Periodic Orbit
          Initial Conditions
                   │
                   ▼
           Validation of Output
           (coming soon)
```

### Detailed Step-by-Step Flow

#### Step 1 — Data Pre-Processing
- Raw JSON orbit files from JPL **(5 types of Periodic orbits: DRO, Halo L1/L2/L3, Southern Halo L1/L2/L3, Lyapunov L1/L2/L3)** are converted to CSV using `JSON_to_CSV_Converter.ipynb`.
- Non-Periodic orbit trajectories are generated using `CR3BPtrajGenerator.ipynb` from `random_initial_conditions_10t.csv`.
- Both datasets are merged into a unified dataset.
- The merged dataset is split into two halves for training and testing:
  - `merged_dataset_train.csv` → Used to train both models.
  - `merged_dataset_test.csv` → Used to evaluate/test both models.
  - `merged_dataset_periodic_only_half1.csv` / `half2.csv` → Periodic-only splits.

#### Step 2 — Orbit Classifier (First Neural Network)
- **Model:** MLP (Multi-Layer Perceptron) — Keras/TensorFlow
- **Input:** `x, y, z, Vx, Vy, Vz, Jacobi Constant`
- **Output:** Binary classification → `Periodic` or `Non-Periodic`
- **Training file:** `Model_Training_Files/Orbital_Classifier_TrainingFile.ipynb`
- **Saved model:** `models_MLP_orbit_classifier/orbital_classifier_mlp.h5`
- **Main run file:** `Orbital_Classifier.ipynb`

#### Step 3 — Periodic Orbit Mapper (Second Neural Network)
- **Input:** Non-Periodic orbit initial conditions — taken from the Classifier output.
- **Goal:** Predict the **nearest initial conditions of the next closest Periodic orbit** for each Non-Periodic input.
- **Model:** MLP — PyTorch
- **Training file:** `Model_Training_Files/periodic_orbit_mapper_TrainingFile.ipynb`
- **Saved model:** `models_MLP_orbit_mapper/best_model.pth`
- **Main run file:** `periodic_orbit_mapper.ipynb`

#### Step 4 — Hamiltonian Neural Network (HNN) *(Coming Soon)*
- Takes the **Periodic orbits** identified by the Classifier.
- Propagates them forward in time using Hamiltonian mechanics conservation laws.
- Ensures energy-conserving, physics-consistent orbit propagation based on initial conditions.

#### Step 5 — Validation *(Coming Soon)*
- The predicted initial conditions from the Orbit Mapper are propagated using a dedicated validation notebook.
- Validates whether the predicted ICs result in periodic-like trajectories in the CR3BP dynamical system.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook or JupyterLab
- pip (package manager)

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd FINAL_POSE_ESTIMATION_CODE_FILE
```

### 2. Set Up the Virtual Environment

A `venv/` folder is already included in the project. You can activate it directly, or create a fresh one:

**Activate the existing venv:**
```bash
# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

**Or create a new virtual environment:**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set the Correct Python & Jupyter Kernel

After activating your virtual environment, register it as a Jupyter kernel so all notebooks use the correct Python environment:

```bash
pip install ipykernel
python -m ipykernel install --user --name=venv --display-name "Python (FINAL_POSE_ESTIMATION)"
```

Then in **every notebook**, go to:
```
Kernel → Change Kernel → Select "Python (FINAL_POSE_ESTIMATION)"
```

> ⚠️ Always make sure the kernel is set to your virtual environment before running any notebook. Using the wrong kernel (e.g. system Python) will cause missing module errors.

### 5. Verify Input / Output Paths

All notebooks use **relative paths** based on the project root folder `FINAL_POSE_ESTIMATION_CODE_FILE/`. Make sure you open Jupyter from the project root:

```bash
# Navigate to project root first, then launch Jupyter
cd FINAL_POSE_ESTIMATION_CODE_FILE
jupyter notebook
```

**Expected path layout used inside notebooks:**

| Notebook | Input Path | Output Path |
|---|---|---|
| `Orbital_Classifier.ipynb` | `dataset/processed_dataset/merged_dataset_test.csv` | `outputs/` |
| `periodic_orbit_mapper.ipynb` | `outputs/merged_dataset_test_non_periodic_orbits.csv` | `outputs/` |
| `Orbital_Classifier_TrainingFile.ipynb` | `dataset/processed_dataset/merged_dataset_train.csv` | `models_MLP_orbit_classifier/` |
| `periodic_orbit_mapper_TrainingFile.ipynb` | `dataset/processed_dataset/merged_dataset_train.csv` | `models_MLP_orbit_mapper/` |
| `CR3BPtrajGenerator.ipynb` | `dataset/base_dataset/random_initial_conditions_10t.csv` | `dataset/processed_dataset/` |
| `JSON_to_CSV_Converter.ipynb` | `dataset/base_dataset/*.json` | `dataset/processed_dataset/` |

> ⚠️ If you move or rename any folder, update the paths inside the affected notebooks accordingly.

---

## ▶️ How to Run the Project

### ✅ Option A — Use Pre-Trained Models *(Recommended for New Users)*

You can directly use the pre-trained models on the test file without retraining anything.

**Step 1: Run the Orbit Classifier**

```
Open: Orbital_Classifier.ipynb
Set Kernel: Python (FINAL_POSE_ESTIMATION)
Run All Cells
```

- Loads pre-trained model from `models_MLP_orbit_classifier/orbital_classifier_mlp.h5`
- Input: `dataset/processed_dataset/merged_dataset_test.csv`
- Outputs to `outputs/`:
  - `merged_dataset_test_periodic_orbits.csv`
  - `merged_dataset_test_non_periodic_orbits.csv`
  - `merged_dataset_test_all_predictions.csv`

**Step 2: Run the Periodic Orbit Mapper**

```
Open: periodic_orbit_mapper.ipynb
Set Kernel: Python (FINAL_POSE_ESTIMATION)
Run All Cells
```

- Loads pre-trained model from `models_MLP_orbit_mapper/best_model.pth`
- Input: `outputs/merged_dataset_test_non_periodic_orbits.csv` *(generated in Step 1)*
- Outputs predicted Periodic orbit initial conditions to `outputs/`

---

### 🔧 Option B — Train Your Own Models

If you want to train fresh models on the dataset instead of using the pre-trained ones:

**Train the Orbit Classifier:**
```
Open: Model_Training_Files/Orbital_Classifier_TrainingFile.ipynb
Set Kernel: Python (FINAL_POSE_ESTIMATION)
Run All Cells
```
- Input: `dataset/processed_dataset/merged_dataset_train.csv`
- Saves new model to: `models_MLP_orbit_classifier/`

**Train the Periodic Orbit Mapper:**
```
Open: Model_Training_Files/periodic_orbit_mapper_TrainingFile.ipynb
Set Kernel: Python (FINAL_POSE_ESTIMATION)
Run All Cells
```
- Input: `dataset/processed_dataset/merged_dataset_train.csv`
- Saves new model to: `models_MLP_orbit_mapper/`

After training, run the main notebooks from **Option A** using your newly trained models to get the classifier and mapper outputs.

> ⚠️ Training will overwrite the existing saved models. Back up the `models_MLP_orbit_classifier/` and `models_MLP_orbit_mapper/` folders before training if you want to preserve the original pre-trained weights.

---

## 📊 Dataset Description

| Feature | Description |
|---|---|
| `x, y, z` | Position coordinates in the CR3BP rotating frame |
| `Vx, Vy, Vz` | Velocity components |
| `Jacobi Constant` | Energy-like conserved quantity in CR3BP |
| `Label` | `1` = Periodic, `0` = Non-Periodic |

### Orbit Families in Dataset

| Orbit Family | Lagrange Point |
|---|---|
| DRO (Distant Retrograde Orbit) | — |
| Halo Orbits | L1, L2, L3 |
| Southern Halo Orbits | L1, L2, L3 |
| Lyapunov Orbits | L1, L2, L3 |
| Random Non-Periodic ICs | — |

---

## 🧠 Model Details

### Orbit Classifier (MLP — Keras)

| Parameter | Value |
|---|---|
| Framework | Keras / TensorFlow |
| Architecture | Multi-Layer Perceptron (MLP) |
| Input Features | 7 (x, y, z, Vx, Vy, Vz, Jacobi C) |
| Output | Binary (Periodic / Non-Periodic) |
| Saved Format | `.h5` |
| Scaler | `orbital_scaler.pkl` |

### Periodic Orbit Mapper (MLP — PyTorch)

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Architecture | Multi-Layer Perceptron (MLP) |
| Input | Non-Periodic orbit initial conditions |
| Output | Nearest Periodic orbit initial conditions |
| Saved Format | `.pth` (best checkpoint) |
| Scaler (Input) | `scaler_input.pkl` |
| Scaler (Output) | `scaler_output.pkl` |

---

## 📁 Output Files

All output files are saved in the `outputs/` folder after running the main notebooks:

| File | Description |
|---|---|
| `merged_dataset_test_all_predictions.csv` | Full test set with Classifier predictions |
| `merged_dataset_test_periodic_orbits.csv` | Orbits classified as Periodic by the Classifier |
| `merged_dataset_test_non_periodic_orbits.csv` | Orbits classified as Non-Periodic (fed into Mapper) |
| `merged_dataset_test_non_periodic_orbits_predicted_p....csv` | Mapper-predicted Periodic ICs for Non-Periodic inputs |
| `merged_dataset_test_non_periodic_orbits_orbit_finder....csv` | Orbit finder intermediate results |

---

## 🔮 Upcoming Modules

- [ ] **Hamiltonian Neural Network (HNN):** Physics-informed propagation of Periodic orbits using energy-conserving Hamiltonian dynamics.
- [ ] **Validation Notebook:** End-to-end validation of Orbit Mapper outputs via CR3BP trajectory propagation.
- [ ] **Full Pipeline Notebook:** Single notebook to run the complete pipeline from raw data to validated results.

---

## 📋 Requirements

See `requirements.txt` for the full dependency list. Key libraries include:

```
torch              # PyTorch — Orbit Mapper model
tensorflow / keras # Orbit Classifier model
numpy              # Numerical operations
pandas             # Data loading and processing
scikit-learn       # Preprocessing, scaling, metrics
matplotlib         # Visualization and training history plots
scipy              # Numerical methods and integration
ipykernel          # Jupyter kernel registration for venv
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## ⚠️ Common Issues & Fixes

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` in notebook | Make sure the correct venv kernel is selected in Jupyter |
| `FileNotFoundError` for CSV paths | Launch Jupyter from the project root folder |
| Mapper gives bad predictions | Ensure Classifier has been run first so `outputs/merged_dataset_test_non_periodic_orbits.csv` exists |
| CUDA / GPU not detected | The models run on CPU by default; no GPU required |
| Kernel not showing in Jupyter | Run `python -m ipykernel install --user --name=venv` and restart Jupyter |

---

## 📬 Contact

For questions or contributions, please open an issue or reach out to the project maintainer.

---

> **Note:** This project is part of ongoing research in astrodynamics and machine learning. The HNN propagation and validation modules will be added in future updates.
