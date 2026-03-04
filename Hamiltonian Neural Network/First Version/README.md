# Hamiltonian Neural Network (HNN) – Complete Architecture & Function Reference

## System Architecture & Processing Pipeline

```
Raw CSV Data (t, x, y, vx, vy)
        ↓
    csv_to_numpy_matrix()
        ↓
    state_to_canonical()  [Convert to (x, y, px, py)]
        ↓
    finite_difference_matrix()  [Compute z_dot]
        ↓
    ZdotDataset + Normalization
        ↓
    HamiltonianNN (training)
        ↓
    train() → [model weights saved]
        ↓
    propagate() → predict future trajectories
        ↓
    canonical_to_state() → convert back to physical coords
        ↓
    Output CSV with predictions
```

## Dataset Management

### `ZdotDataset` (PyTorch Dataset Class)
**Purpose**: Container for canonical state and derivative pairs with optional normalization.

**Constructor**: `ZdotDataset(z, z_dot, normalize=True)`

**Parameters**:
- `z` (numpy array, shape (N, 4)): Canonical state data
- `z_dot` (numpy array, shape (N, 4)): Time derivatives of states
- `normalize` (bool, default `True`): Apply zero-mean, unit-variance normalization

**Attributes**:
- `z`, `z_dot`: PyTorch tensors with data
- `z_mean`, `z_std`: Normalization statistics for states (if `normalize=True`)
- `zdot_mean`, `zdot_std`: Normalization statistics for derivatives (if `normalize=True`)

**Methods**:
- `__len__()`: Returns dataset size
- `__getitem__(i)`: Returns `(z[i], z_dot[i])` pair

**Usage Example**:
```python
z = np.random.randn(1000, 4).astype(np.float32)
z_dot = np.random.randn(1000, 4).astype(np.float32)
dataset = ZdotDataset(z, z_dot, normalize=True)
print(f"Dataset size: {len(dataset)}")

# Use with DataLoader for training
loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True)
for z_batch, zdot_batch in loader:
    print(z_batch.shape)  # torch.Size([256, 4])
    break
```

**Important**: Normalization statistics are stored in the dataset object and needed later for predictions.

---

## Neural Network Model

### `HamiltonianNN` (PyTorch Module Class)
**Purpose**: Neural network that learns the Hamiltonian function $H(z)$.

**Constructor**: `HamiltonianNN(in_dim=4, hidden=(128, 128), activation=nn.Tanh)`

**Parameters**:
- `in_dim` (int, default 4): Input dimension (4 for canonical coordinates)
- `hidden` (tuple, default `(128, 128)`): Sizes of hidden layers
- `activation` (activation class, default `nn.Tanh`): Activation function between layers

**Architecture**: 
- Input layer: 4 neurons
- Hidden layers: as specified in `hidden` with activation functions
- Output layer: 1 neuron (scalar Hamiltonian)

**Methods**:

#### `forward(z)`
**Purpose**: Compute Hamiltonian value for given canonical coordinates.

**Parameters**:
- `z` (torch.Tensor, shape (N, 4)): Canonical coordinates

**Returns**: 
- `H` (torch.Tensor, shape (N,)): Hamiltonian values

**Usage Example**:
```python
import torch
model = HamiltonianNN(in_dim=4, hidden=(128, 128))
z = torch.randn(32, 4)  # Batch of 32 states
H = model(z)  # Shape: (32,)
print(H.shape)  # torch.Size([32])
```

---

## Physics Computations

### `hnn_time_derivative(z, model)`
**Purpose**: Compute time derivatives $\dot{z}$ using the learned Hamiltonian via Hamilton's canonical equations.

**Parameters**:
- `z` (torch.Tensor, shape (N, 4)): Canonical coordinates (must have `requires_grad=False` initially)
- `model` (HamiltonianNN): Trained Hamiltonian network

**Returns**: 
- `z_dot` (torch.Tensor, shape (N, 4)): Time derivatives $[\dot{x}, \dot{y}, \dot{p}_x, \dot{p}_y]$

**Physics**:
$$\dot{q} = \frac{\partial H}{\partial p}, \quad \dot{p} = -\frac{\partial H}{\partial q}$$

where $q = [x, y]$ (positions) and $p = [p_x, p_y]$ (momenta).

**Usage Example**:
```python
model = HamiltonianNN()
z = torch.randn(32, 4, requires_grad=False)  # Batch of 32 states
z_dot = hnn_time_derivative(z, model)
print(z_dot.shape)  # torch.Size([32, 4])
```

**Key Feature**: Uses automatic differentiation to compute gradients of $H$.

### `compute_dynamics(model, x)`
**Purpose**: Compute time derivatives from the learned Hamiltonian model with gradient tracking.

**Parameters**:
- `model` (HamiltonianNN): Trained Hamiltonian network
- `x` (torch.Tensor, shape (N, 4)): Canonical coordinates

**Returns**: 
- Time derivatives from Hamilton's equations

**Usage Example**:
```python
x = torch.randn(32, 4)
dxdt = compute_dynamics(model, x)
print(dxdt.shape)  # torch.Size([32, 4])
```

**Note**: Similar to `hnn_time_derivative()` but preserves gradient information for further backpropagation.

---

## Training

### `train(model, dataset, epochs=500, batch_size=256, lr=1e-3, device="cpu")`
**Purpose**: Train the Hamiltonian neural network to predict time derivatives.

**Parameters**:
- `model` (HamiltonianNN): Neural network to train
- `dataset` (ZdotDataset): Training dataset with normalized $(z, \dot{z})$ pairs
- `epochs` (int, default 500): Number of training epochs
- `batch_size` (int, default 256): Batch size for SGD
- `lr` (float, default 1e-3): Learning rate for Adam optimizer
- `device` (str, default `"cpu"`): Device to train on (`"cpu"` or `"cuda"`)

**What It Does**:
1. Creates a DataLoader from the dataset with specified batch size
2. Moves model to device (CPU or GPU)
3. For each epoch:
   - Iterate through batches
   - Compute predicted derivatives: $\hat{\dot{z}} = \text{hnn\_time\_derivative}(z, \text{model})$
   - Compute MSE loss: $L = \|\hat{\dot{z}} - \dot{z}\|^2$
   - Backpropagate and update model weights with Adam optimizer
   - Report average loss every 10% of epochs

**Usage Example**:
```python
# Prepare data
dataset = build_dataset_from_csvs("./data", pattern="data_*.csv")

# Create model
model = HamiltonianNN(in_dim=4, hidden=(128, 128))

# Train
train(model, dataset, epochs=300, batch_size=256, lr=1e-3, device="cuda")

# Model is now trained and ready to use
```

**Output**: Prints loss values during training like:
```
Epoch 30/300 - train MSE: 1.234567e-03
Epoch 60/300 - train MSE: 8.901234e-04
```

---

## Dataset Building

### `build_dataset_from_csvs(data_dir, pattern="data_*.csv")`
**Purpose**: Load all CSV files from a directory, convert to canonical coordinates, and build a normalized training dataset.

**Parameters**:
- `data_dir` (str): Directory containing CSV files
- `pattern` (str, default `"data_*.csv"`): Glob pattern to match files

**Returns**: 
- `dataset` (ZdotDataset): Ready-to-use training dataset with normalization statistics

**What It Does**:
1. Finds all files matching the pattern in `data_dir`
2. For each CSV file:
   - Load $(t, x, y, v_x, v_y)$ data
   - Convert to canonical coordinates using `state_to_canonical()`
   - Compute time derivatives: $\dot{x}=v_x$, $\dot{y}=v_y$, $\dot{p}_x=a_x-\dot{y}$, $\dot{p}_y=a_y+\dot{x}$
   - Concatenate with previous data
3. Create ZdotDataset with normalization

**Usage Example**:
```python
# Assuming you have CSV files: data_000.csv, data_001.csv, ...
dataset = build_dataset_from_csvs("./data", pattern="data_*.csv")
print(f"Total training samples: {len(dataset)}")

# Use with trainer
train(model, dataset, epochs=300, device="cuda")
```

**CSV Format Expected**:
```
t,x,y,vx,vy
0.0,0.5,0.3,0.1,0.05
0.01,0.501,0.301,0.1,0.05
...
```

---

## Orbit Propagation

### `propagate_orbit(model, x0, steps=1000, dt=0.01)`
**Purpose**: Propagate an orbit forward in time using the learned Hamiltonian dynamics (simple Euler method).

**Parameters**:
- `model` (HamiltonianNN): Trained Hamiltonian network
- `x0` (numpy array, shape (4,)): Initial canonical state $[x_0, y_0, p_{x0}, p_{y0}]$
- `steps` (int, default 1000): Number of integration steps
- `dt` (float, default 0.01): Time step size

**Returns**: 
- `trajectory` (numpy array, shape (steps+1, 4)): Full trajectory in canonical coordinates

**Integration Method**: Symplectic Euler
$$z_{n+1} = z_n + \dot{z}_n \cdot dt$$

**Usage Example**:
```python
model = HamiltonianNN()
# Load trained weights...
x0 = np.array([0.5, 0.3, -0.2, 0.55])
trajectory = propagate_orbit(model, x0, steps=1000, dt=0.01)
print(trajectory.shape)  # (1001, 4)

# Convert to physical coordinates
x, y, vx, vy = canonical_to_state(trajectory)
```

### `propagate(model, z0, t_eval, normalize, device="cpu")`
**Purpose**: Propagate an orbit at specific time points with data normalization/denormalization.

**Parameters**:
- `model` (HamiltonianNN): Trained Hamiltonian network
- `z0` (numpy array, shape (4,)): Initial canonical state
- `t_eval` (numpy array): Times at which to evaluate trajectory
- `normalize` (tuple): `(z_mean, z_std)` normalization statistics from training dataset
- `device` (str, default `"cpu"`): Device to compute on

**Returns**: 
- `trajectory` (numpy array, shape (len(t_eval), 4)): Trajectory in canonical coordinates

**What It Does**:
1. Normalizes initial condition using statistics from training data
2. For each time step:
   - Compute derivatives in normalized space
   - Take Euler integration step
   - Denormalize to physical coordinates for storage
3. Returns trajectory in original (physical/canonical) scale

**Usage Example**:
```python
# After training
z_mean = dataset.z_mean
z_std = dataset.z_std

# Define time grid
t_eval = np.linspace(0, 10, 1001)  # 10 time units, 1001 points

# Propagate from initial condition
z0 = np.array([0.5, 0.3, -0.2, 0.55])
trajectory = propagate(model, z0, t_eval, normalize=(z_mean, z_std), device="cuda")

# Convert to physical coordinates
x, y, vx, vy = canonical_to_state(trajectory)

# Save to CSV
import pandas as pd
pd.DataFrame({
    "t": t_eval,
    "x": x,
    "y": y,
    "vx": vx,
    "vy": vy
}).to_csv("prediction.csv", index=False)
```

---

## Main Training and Inference Pipeline

### `main()`
**Purpose**: Complete training pipeline accessible via command line.

**Command Line Arguments**:
```bash
python hamiltonian_network_2_mod.py \
  --data-dir ./data \
  --pattern "data_*.csv" \
  --epochs 300 \
  --batch 256 \
  --lr 1e-3 \
  --device cuda \
  --save hnn_model.pt \
  --steps 200 \
  --dt 0.01 \
  --init-state 0.5 0.3 0.1 0.05
```

**Arguments**:
- `--data-dir` (default `".")`): Directory containing training CSV files
- `--pattern` (default `"data_*.csv"`): Filename pattern to load
- `--epochs` (default 300): Number of training epochs
- `--batch` (default 256): Batch size for training
- `--lr` (default 1e-3): Learning rate for Adam
- `--device` (default `"cpu"`): `"cpu"` or `"cuda"`
- `--save` (default `"hnn_model.pt"`): Path to save trained model
- `--steps` (default 200): Number of propagation steps for demo
- `--dt` (default 0.01): Time step for propagation
- `--init` (optional): Initial canonical state `[x y px py]`
- `--init-state` (optional): Initial physical state `[x y vx vy]`

**Workflow**:
1. Load training data from CSV files in `data_dir`
2. Train HamiltonianNN model
3. Save trained model to `--save`
4. Propagate an orbit (from `--init`, `--init-state`, or first dataset sample)
5. Convert to physical coordinates
6. Save predictions to `hnn_prediction.csv`

**Usage Examples**:

**Example 1: Train with default settings**
```bash
python hamiltonian_network_1.py --data-dir ./data --device cuda
```
Output: `hnn_model.pt` and `hnn_prediction.csv`

**Example 2: Train with custom parameters and specific initial condition**
```bash
python hamiltonian_network_1.py \
  --data-dir ./orbits \
  --epochs 500 \
  --batch 512 \
  --lr 5e-4 \
  --device cuda \
  --save my_hnn.pt \
  --init-state 0.5 0.3 0.1 0.05
```

**Example 3: Train on GPU, propagate from canonical coordinates**
```bash
python hamiltonian_network_1.py \
  --data-dir ./data \
  --device cuda \
  --init 0.5 0.3 -0.2 0.55 \
  --steps 500 \
  --dt 0.005
```

---

## Complete Workflow Example

```python
import numpy as np
import torch
from hamiltonian_network_2_mod import *

# Step 1: Prepare data (CSV files in ./data)
dataset = build_dataset_from_csvs("./data", pattern="data_*.csv")
print(f"Loaded {len(dataset)} training samples")

# Step 2: Create model
model = HamiltonianNN(in_dim=4, hidden=(128, 128))

# Step 3: Train model
print("Training...")
train(model, dataset, epochs=300, batch_size=256, lr=1e-3, device="cuda")

# Step 4: Save model and normalization stats
torch.save({
    "model_state": model.state_dict(),
    "z_mean": dataset.z_mean,
    "z_std": dataset.z_std,
}, "hnn_model.pt")

# Step 5: Predict trajectory
z0 = np.array([0.5, 0.3, 0.1, 0.05])  # Physical state
z0_canonical = state_to_canonical(np.array([z0[0]]), np.array([z0[1]]), 
                                   np.array([z0[2]]), np.array([z0[3]]))[0]

t_eval = np.linspace(0, 10, 1001)
trajectory = propagate(model, z0_canonical, t_eval, 
                      normalize=(dataset.z_mean, dataset.z_std), 
                      device="cuda")

# Step 6: Convert and save results
x, y, vx, vy = canonical_to_state(trajectory)
import pandas as pd
pd.DataFrame({
    "t": t_eval,
    "x": x, "y": y, "vx": vx, "vy": vy
}).to_csv("hnn_prediction.csv", index=False)
```

---
## File Outputs

**After Training**:
- `hnn_model.pt`: Contains model weights and normalization statistics
- `hnn_prediction.csv`: Predicted trajectory in physical coordinates with columns: `t, x_pred, y_pred, vx_pred, vy_pred`

---

## Expected CSV Format Reference

**Input CSV** (`data_000.csv`, etc.):
```
t,x,y,vx,vy
0.0,0.5,0.3,0.1,0.05
0.01,0.501,0.301,0.098,0.048
0.02,0.502,0.302,0.096,0.046
```

**Output CSV** (`hnn_prediction.csv`):
```
t,x_pred,y_pred,vx_pred,vy_pred
0.0,0.5,0.3,0.1,0.05
0.01,0.501,0.301,0.098,0.048
0.02,0.502,0.302,0.096,0.046
```
---

## Testing Trained Models with `test_hnn_model.py`

### Purpose
`test_hnn_model.py` allows you to test a trained Hamiltonian neural network model by propagating orbits from specified initial conditions and evaluating energy conservation (Jacobi constant).

### Usage

**Basic command**:
```bash
python test_hnn_model.py --model hnn_model.pt --init-state 0.5 0.3 0.1 0.05
```

### Command Line Arguments

- `--model` (default `"hnn_model.pt"`): Path to the saved TorchScript model checkpoint
- `--init-state` **REQUIRED**: Initial physical state in format `x y vx vy` (4 values)
- `--steps` (default 1000): Number of integration steps
- `--dt` (default 0.01): Time step size for each integration step
- `--output` (default `"hnn_test_prediction.csv"`): Path to save output results
- `--plot` (optional flag): Generate and save trajectory plots
- `--device` (default `"cpu"`): Device to use (`"cpu"` or `"cuda"`)

### Example Usage

**Example 1: Basic propagation from initial state**
```bash
python test_hnn_model.py --model hnn_model.pt --init-state 0.5 0.3 0.1 0.05
```
Output: Saves `hnn_test_prediction.csv` with trajectory data

**Example 2: Longer propagation with visualization**
```bash
python test_hnn_model.py \
  --model hnn_model.pt \
  --init-state 0.5 0.3 0.1 0.05 \
  --steps 5000 \
  --dt 0.01 \
  --output my_prediction.csv \
  --plot \
  --device cuda
```
Output: Saves `my_prediction.csv` and `hnn_test_trajectory.png`

**Example 3: Quick test with fewer steps**
```bash
python test_hnn_model.py --init-state 0.7 0.2 0.05 0.02 --steps 500
```

### Output CSV Format

The generated CSV contains the following columns:
- `t`: Time values
- `x`, `y`: Position coordinates
- `vx`, `vy`: Velocity coordinates  
- `jacobi`: Jacobi constant at each time step (energy indicator)
- `jacobi_error`: Absolute error in Jacobi constant from initial value

Example output:
```
t,x,y,vx,vy,jacobi,jacobi_error
0.0,0.5,0.3,0.1,0.05,-2.9876543210,0.0
0.01,0.501,0.301,0.098,0.048,-2.9876543205,5.0e-10
0.02,0.502,0.302,0.096,0.046,-2.9876543198,1.2e-09
```

### Visualization Output

When using the `--plot` flag, three plots are generated and saved as `hnn_test_trajectory.png`:
1. **Trajectory in Rotating Frame**: Orbit around Earth (red star) and Moon (black star)
2. **Trajectory in Inertial Frame**: Same orbit transformed to inertial reference frame
3. **Jacobi Constant Error**: Logarithmic plot showing energy conservation over time

