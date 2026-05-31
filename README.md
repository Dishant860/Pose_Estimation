# 🛸 NN-Search: Cislunar Periodic Orbit Classification & Mapping


> Search and classification of Periodic Orbits in Cislunar Space using Neural Networks — Earth-Moon CR3BP system.

**Developed by:** Dishant Nileshkumar Adesara  
**Institution:** Julius-Maximilians-Universität Würzburg  
**Module:** Aerospace Informatics — Research Praktikum

***

## 📌 Project Overview

In the **Circular Restricted Three-Body Problem (CR3BP)**, spacecraft trajectories in the Earth-Moon system can be either **periodic** (stable, repeating orbits) or **non-periodic** (chaotic/irregular). This project builds a complete end-to-end ML pipeline that:

1. **Classifies** initial conditions as Periodic or Non-Periodic using an MLP (Keras)
2. **Maps** Non-Periodic orbits to the nearest Periodic orbit initial conditions using an MLP (PyTorch)
3. **Propagates** Periodic orbits using a Hamiltonian Neural Network (HNN)
4. **Validates** Mapper output by checking periodicity of predicted initial conditions

***

## 🗂️ Repository Structure

```
NN-Search_Cislunar_Periodic_Orbit/
│
├── MLP_Models/                         # ⭐ Main ML pipeline (Classifier + Mapper)
│   ├── dataset/
│   │   ├── base_dataset/               # Raw JPL JSON orbit files + random ICs
│   │   ├── pre_processing_files/       # JSON→CSV converter, Trajectory generator
│   │   └── processed_dataset/          # Final train/test CSV splits
│   ├── Model_Training_Files/           # Training notebooks for both models
│   ├── models_MLP_orbit_classifier/    # Saved Keras Classifier (.h5 + scalers)
│   ├── models_MLP_orbit_mapper/        # Saved PyTorch Mapper (.pth + scalers)
│   ├── outputs/                        # Prediction output CSVs
│   ├── Orbital_Classifier.ipynb        # ⭐ MAIN: Run Orbit Classifier
│   ├── periodic_orbit_mapper.ipynb     # ⭐ MAIN: Run Periodic Orbit Mapper
│   ├── README.md                       # Detailed MLP_Models documentation
│   └── requirements.txt
│
├── Hamiltonian Neural Network/         # HNN for orbit propagation
│   ├── First Version/                  # hamiltonian_network_1.py + test_hnn_model.py
│   └── Second Version/                 # HamiltonianNet_PCR3BP_ver2.py
│
├── Orbit Propagators/
│   ├── Hamiltonian Orbit Propagator/   # hamiltonian_numerical_propagator.py
│   └── Newtonian Orbit Propagator/     # check_periodic.py — validates Mapper output
│
└── README.md                           # This file
```

***

## 🔄 Full Pipeline Workflow

```
Raw Dataset (JPL JSON + Random ICs)
        │
        ▼
  Data Pre-Processing
  (JSON → CSV, Trajectory Generation, Train/Test Split)
        │
        ▼
  Merged Dataset  ──  Features: x, y, z, Vx, Vy, Vz, Jacobi Constant
        │
        ▼
┌─────────────────────────────────┐
│   MLP — Orbit Classifier        │  (Keras)
└──────────┬──────────────────────┘
           │
    ┌──────┴──────┐
    ▼             ▼
Periodic     Non-Periodic
Orbits         Orbits
  │               │
  ▼               ▼
HNN           MLP — Periodic Orbit Mapper  (PyTorch)
Propagates         │
Orbits             ▼
             Predict Nearest Periodic
             Orbit Initial Conditions
                   │
                   ▼
           Newtonian Propagator
           (Check Periodicity — Validation)
```

***

## 🧠 Models

### 1. Orbit Classifier (MLP — Keras)

| Parameter | Value |
|---|---|
| Framework | Keras / TensorFlow |
| Input Features | `x, y, z, Vx, Vy, Vz, Jacobi Constant` (7 features) |
| Output | Binary: `Periodic (1)` / `Non-Periodic (0)` |
| Saved Model | `models_MLP_orbit_classifier/orbital_classifier_mlp.h5` |
| Scaler | `orbital_scaler.pkl` |

### 2. Periodic Orbit Mapper (MLP — PyTorch)

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Input | Non-Periodic orbit initial conditions (from Classifier output) |
| Output | Nearest Periodic orbit initial conditions |
| Saved Model | `models_MLP_orbit_mapper/best_model.pth` |
| Scalers | `scaler_input.pkl`, `scaler_output.pkl` |

### 3. Hamiltonian Neural Network (HNN)

Physics-consistent orbit propagator that conserves Hamiltonian energy during forward integration. Two versions available — see `Hamiltonian Neural Network/` folder for dedicated READMEs.

***

## 📊 Dataset

| Feature | Description |
|---|---|
| `x, y, z` | Position coordinates in CR3BP rotating frame |
| `Vx, Vy, Vz` | Velocity components |
| `Jacobi Constant` | Energy-like conserved quantity |
| `Label` | `1` = Periodic, `0` = Non-Periodic |

**Orbit families included:**

| Family | Lagrange Point |
|---|---|
| DRO (Distant Retrograde Orbit) | — |
| Halo Orbits | L1, L2, L3 |
| Southern Halo Orbits | L1, L2, L3 |
| Lyapunov Orbits | L1, L2, L3 |
| Random Non-Periodic ICs | — |

***

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/Dishant860/Pose_Estimation.git
cd Pose_Estimation
```

### 2. Set Up Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
cd MLP_Models
pip install -r requirements.txt
```

### 4. Register Jupyter Kernel

```bash
pip install ipykernel
python -m ipykernel install --user --name=venv --display-name "Python (MLP_Models)"
```

> ⚠️ In every notebook: **Kernel → Change Kernel → Python (MLP_Models)**

### 5. Launch Jupyter from Project Root

```bash
cd MLP_Models
jupyter notebook
```

***

## ▶️ Running the Pipeline

### ✅ Option A — Use Pre-Trained Models *(Recommended)*

**Step 1: Run Orbit Classifier**
```
Open:      MLP_Models/Orbital_Classifier.ipynb
Kernel:    Python (MLP_Models)
Action:    Run All Cells
Outputs → outputs/merged_dataset_test_periodic_orbits.csv
           outputs/merged_dataset_test_non_periodic_orbits.csv
           outputs/merged_dataset_test_all_predictions.csv
```

**Step 2: Run Periodic Orbit Mapper**
```
Open:      MLP_Models/periodic_orbit_mapper.ipynb
Kernel:    Python (MLP_Models)
Action:    Run All Cells
Input:     outputs/merged_dataset_test_non_periodic_orbits.csv
Outputs → outputs/merged_dataset_test_non_periodic_orbits_predicted_p....csv
```

### 🔧 Option B — Train Your Own Models

```bash
# Train Classifier
Open: MLP_Models/Model_Training_Files/Orbital_Classifier_TrainingFile.ipynb

# Train Mapper
Open: MLP_Models/Model_Training_Files/periodic_orbit_mapper_TrainingFile.ipynb
```

> ⚠️ Training overwrites saved models. Back up `models_MLP_orbit_classifier/` and `models_MLP_orbit_mapper/` first.

***

## ⚠️ Common Issues & Fixes

| Issue | Fix |
|---|---|
| `ModuleNotFoundError` in notebook | Select correct venv kernel in Jupyter |
| `FileNotFoundError` for CSV paths | Launch Jupyter from `MLP_Models/` folder |
| Mapper gives bad predictions | Run Classifier first — Mapper needs its output CSV |
| CUDA not detected | Models run on CPU by default — no GPU required |
| Kernel not showing in Jupyter | Run `python -m ipykernel install --user --name=venv` and restart |

***

## 📦 Key Dependencies

```
torch              # PyTorch — Orbit Mapper
tensorflow / keras # Orbit Classifier
numpy              # Numerical operations
pandas             # Data loading and processing
scikit-learn       # Preprocessing, scaling, metrics
matplotlib         # Visualisation
scipy              # Numerical integration
ipykernel          # Jupyter kernel for venv
```

Install all: `pip install -r MLP_Models/requirements.txt`

***

## 👨‍💻 Developer

**Dishant Nileshkumar Adesara**  
M.Sc. Computer Science — Julius-Maximilians-Universität Würzburg

🌐 [Portfolio](https://dishant860.github.io/portfolio) - 
💼 [LinkedIn](https://www.linkedin.com/in/dishant-adesara) - 
🐙 [GitHub](https://github.com/Dishant860)

***

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

***

> **Note:** This project is part of ongoing research in astrodynamics and machine learning at JMU Würzburg.
