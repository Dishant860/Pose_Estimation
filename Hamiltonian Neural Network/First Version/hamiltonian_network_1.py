
"""Hamiltonian Neural Network (HNN) Implementation for CR3BP Dynamics.

This code trains a neural network to learn the Hamiltonian function of the Circular
Restricted Three-Body Problem (CR3BP). The network learns H(z) such that the canonical
equations of motion z_dot = J∇H(z) match observed dynamics.

Key components:
- HamiltonianNN: Neural network that predicts H(z)
- Training: Learns to match hnn_time_derivative to actual time derivatives
- Propagation: Uses learned H to integrate orbits forward in time
"""

import argparse
import glob
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.autograd import grad
from typing import Tuple, List

# Use GPU if available, otherwise CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HamiltonianNN(nn.Module):
    """Neural network that learns the Hamiltonian function H(z).
    
    Takes canonical coordinates z = [x, y, px, py] and outputs a scalar Hamiltonian.
    The network is trained such that z_dot = J∇H(z) matches observed dynamics.
    """
    def __init__(self, in_dim: int = 4, hidden=(128, 128), activation=nn.Tanh):
        """Initialize the Hamiltonian network.
        
        Args:
            in_dim: Input dimension (4 for canonical coordinates)
            hidden: Tuple of hidden layer sizes
            activation: Activation function to use
        """
        super().__init__()
        layers = []
        last = in_dim
        # Build hidden layers with activation functions
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(activation())
            last = h
        # Output layer: scalar Hamiltonian
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute Hamiltonian value for given canonical coordinates.
        
        Args:
            z: Tensor of shape (N, 4) with canonical coordinates [x, y, px, py]
            
        Returns:
            Tensor of shape (N,) with Hamiltonian values
        """
        return self.net(z).squeeze(-1)


def hnn_time_derivative(z: torch.Tensor, model: HamiltonianNN) -> torch.Tensor:
    """Compute time derivatives using the learned Hamiltonian: z_dot = J ∇H(z).
    
    Implements canonical equations of motion from Hamiltonian mechanics:
    - q_dot = ∂H/∂p  (position derivatives)
    - p_dot = -∂H/∂q (momentum derivatives)
    
    Args:
        z: Tensor of shape (N, 4) with canonical coordinates [x, y, px, py]
        model: Trained HamiltonianNN model
        
    Returns:
        Tensor of shape (N, 4) with time derivatives [x_dot, y_dot, px_dot, py_dot]
    """
    z = z.requires_grad_(True)  # Enable gradient computation for z
    H = model(z)  # Compute Hamiltonian
    # Compute gradients of H with respect to z
    gradH = torch.autograd.grad(H.sum(), z, create_graph=True)[0]
    # Symplectic matrix J applied: q_dot = ∂H/∂p (last 2 components of gradient)
    q_dot = gradH[:, 2:4]
    # p_dot = -∂H/∂q (negative of first 2 components of gradient)
    p_dot = -gradH[:, 0:2]
    return torch.cat([q_dot, p_dot], dim=1)


def csv_to_numpy_matrix(file_path, delimiter=',', skip_header=True, dtype=float):
    """Load trajectory data from CSV file.
    
    Expected columns: t (time), x, y, vx (x-velocity), vy (y-velocity).
    If velocity columns are missing, they are computed via finite differences.
    
    Args:
        file_path: Path to CSV file
        delimiter: Column delimiter
        skip_header: Whether first row is a header
        dtype: Data type for conversion
        
    Returns:
        Tuple of (t, x, y, vx, vy) numpy arrays
    """
    df = pd.read_csv(file_path, delimiter=delimiter, header=0 if skip_header else None)
    data = df.to_numpy(dtype=dtype)
    if data.shape[1] < 3:
        raise ValueError(f"CSV {file_path} must have at least 3 columns: t, x, y")
    t = data[:, 0].astype(float)
    x = data[:, 1].astype(float)
    y = data[:, 2].astype(float)
    if data.shape[1] >= 5:
        vx = data[:, 3].astype(float)
        vy = data[:, 4].astype(float)
    else:
        vx = finite_difference_series(t, x)
        vy = finite_difference_series(t, y)
    return t, x, y, vx, vy


def finite_difference_series(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Compute time derivative of x using finite differences.
    
    Args:
        t: Time array
        x: Values at each time step
        
    Returns:
        Numerical gradient dx/dt
    """
    return np.gradient(x, t)



class ZdotDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for canonical coordinates and their time derivatives.
    
    Handles normalization of both states and their derivatives for improved training.
    """
    def __init__(self, z: np.ndarray, z_dot: np.ndarray, normalize: bool = True):
        """Initialize dataset with normalization.
        
        Args:
            z: State data of shape (N, 4) with canonical coordinates
            z_dot: Time derivatives of shape (N, 4)
            normalize: Whether to normalize data (mean=0, std=1)
        """
        self.normalize = normalize
        if normalize:
            # Compute normalization statistics for both states and derivatives
            self.z_mean = z.mean(axis=0)
            self.z_std = z.std(axis=0) + 1e-6  # Small epsilon to avoid division by zero
            self.zdot_mean = z_dot.mean(axis=0)
            self.zdot_std = z_dot.std(axis=0) + 1e-6
            # Normalize
            z = (z - self.z_mean) / self.z_std
            z_dot = (z_dot - self.zdot_mean) / self.zdot_std
        self.z = torch.from_numpy(z)
        self.z_dot = torch.from_numpy(z_dot)

    def __len__(self):
        """Return dataset size."""
        return self.z.shape[0]

    def __getitem__(self, i):
        """Get canonical state and its time derivative at index i."""
        return self.z[i], self.z_dot[i]


def train(model, dataset, epochs=500, batch_size=256, lr=1e-3, device="cpu"):
    """Train the Hamiltonian neural network.
    
    Trains the model to predict time derivatives z_dot from canonical coordinates z
    using Mean Squared Error loss. The training loop runs for specified epochs with
    periodic loss reporting.
    
    Args:
        model: HamiltonianNN model to train
        dataset: ZdotDataset containing training data
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate for Adam optimizer
        device: Device to train on ("cpu" or "cuda")
    """
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    
    for ep in range(1, epochs + 1):
        total = 0.0
        n = 0
        # Iterate through batches
        for z, z_dot in loader:
            z = z.to(device)
            z_dot = z_dot.to(device)
            # Predict time derivatives using current model
            pred = hnn_time_derivative(z, model)
            loss = mse(pred, z_dot)  # Compare to ground truth derivatives
            # Backpropagation
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * z.shape[0]
            n += z.shape[0]
        
        # Print progress every 10% of epochs
        if ep % max(1, epochs // 10) == 0:
            print(f"Epoch {ep}/{epochs} - train MSE: {total / n:.6e}")




def canonical_to_state(z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert canonical coordinates to physical state variables.
    
    CR3BP uses canonical coordinates [x, y, px, py] where px and py are
    momentum-like variables. This converts them to physical velocities [vx, vy].
    
    Args:
        z: Array of shape (N, 4) with canonical coordinates [x, y, px, py]
        
    Returns:
        Tuple of (x, y, vx, vy) physical state variables
    """
    x = z[:, 0]
    y = z[:, 1]
    px = z[:, 2]
    py = z[:, 3]
    # Transform from canonical to physical coordinates
    vx = px + y
    vy = py - x
    return x, y, vx, vy

def state_to_canonical(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Convert physical state variables to canonical coordinates.
    
    Inverse transformation of canonical_to_state. Converts physical velocities
    to CR3BP canonical momentum coordinates.
    
    Args:
        x, y: Position coordinates
        vx, vy: Velocity components
        
    Returns:
        Array of shape (N, 4) with canonical coordinates [x, y, px, py]
    """
    # Transform from physical to canonical coordinates
    px = vx - y
    py = vy + x
    z = np.stack([x, y, px, py], axis=1)
    return z

def compute_dynamics(model, x):
    """Compute time derivatives from the learned Hamiltonian model.
    
    Uses automatic differentiation to compute gradients of the Hamiltonian
    and apply Hamilton's canonical equations.
    
    Args:
        model: Trained HamiltonianNN model
        x: Tensor of canonical coordinates
        
    Returns:
        Time derivatives [q_dot, p_dot] where q are positions and p are momenta
    """
    x.requires_grad_(True)
    H = model(x)  # Compute Hamiltonian
    # Compute gradient of H with respect to x
    dH = grad(H.sum(), x, create_graph=True)[0]
    
    # Apply canonical equations: dq/dt = ∂H/∂p, dp/dt = -∂H/∂q
    # q and p represent positions and momenta respectively
    q = x[:, :2]  # [x, y]
    p = x[:, 2:]  # [px, py]
    dH_dq = dH[:, :2]  # Derivatives with respect to positions
    dH_dp = dH[:, 2:]  # Derivatives with respect to momenta
    dq_dt = dH_dp  # Positions evolve as gradient of H w.r.t. momentum
    dp_dt = -dH_dq  # Momenta evolve as negative gradient of H w.r.t. position
    return torch.cat([dq_dt, dp_dt], dim=1)

def propagate_orbit(model, x0, steps=1000, dt=0.01):
    """Propagate an orbit using the learned Hamiltonian dynamics.
    
    Uses symplectic Euler method to integrate the trajectory while preserving
    phase space structure.
    
    Args:
        model: Trained HamiltonianNN model
        x0: Initial canonical coordinates [x, y, px, py]
        steps: Number of integration steps
        dt: Time step size
        
    Returns:
        Array of shape (steps+1, 4) containing the full trajectory
    """
    x = torch.tensor(x0, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    trajectory = [x0]
    
    for _ in range(steps):
        dx = compute_dynamics(model, x)
        # Symplectic Euler integration step
        x = x + dx * dt
        trajectory.append(x.squeeze(0).cpu().detach().numpy())
    
    return np.array(trajectory)


def finite_difference_matrix(t: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Compute time derivatives for each column of state matrix using finite differences.
    
    Args:
        t: Time array
        z: Matrix of state values, shape (N, D)
        
    Returns:
        Matrix of shape (N, D) with time derivatives z_dot
    """
    cols: List[np.ndarray] = []
    for i in range(z.shape[1]):
        # Compute derivative for each column
        cols.append(finite_difference_series(t, z[:, i]))
    return np.stack(cols, axis=1)


def build_dataset_from_csvs(data_dir: str, pattern: str = "data_*.csv") -> ZdotDataset:
    """Build training dataset from CSV files containing trajectory data.
    
    Reads position and velocity from CSV files, converts to canonical coordinates,
    and computes time derivatives. All data is concatenated and returned as a
    ZdotDataset with normalization.
    
    Args:
        data_dir: Directory containing CSV files
        pattern: Glob pattern for matching CSV files (default: "data_*.csv")
        
    Returns:
        ZdotDataset ready for training
    """
    all_z = []
    all_zdot = []
    
    # Load all matching CSV files
    for csv_file in sorted(glob.glob(os.path.join(data_dir, pattern))):
        print(f"Loading {csv_file}")
        t, x, y, vx, vy = csv_to_numpy_matrix(csv_file)
        
        # Convert to canonical coordinates
        z = state_to_canonical(x, y, vx, vy)
        
        # Compute time derivatives
        # Position derivatives are velocities
        x_dot = vx
        y_dot = vy
        # Momentum derivatives (acceleration adjusted for rotating frame)
        ax = finite_difference_series(t, vx)  # x acceleration
        ay = finite_difference_series(t, vy)  # y acceleration
        px_dot = ax - y_dot
        py_dot = ay + x_dot
        
        z_dot = np.stack([x_dot, y_dot, px_dot, py_dot], axis=1)
        all_z.append(z)
        all_zdot.append(z_dot)
    
    if not all_z:
        raise RuntimeError(f"No files matched pattern {pattern} in {data_dir}")
    
    # Concatenate all trajectories
    z_cat = np.concatenate(all_z, axis=0)
    zdot_cat = np.concatenate(all_zdot, axis=0)
    
    return ZdotDataset(z_cat.astype(np.float32), zdot_cat.astype(np.float32), normalize=True)


def propagate(model: HamiltonianNN, z0: np.ndarray, t_eval: np.ndarray, normalize: Tuple[np.ndarray, np.ndarray], device: str = "cpu") -> np.ndarray:
    """Propagate an orbit using the learned Hamiltonian model.
    
    Integrates the canonical equations of motion forward in time using the trained
    Hamiltonian network. Data is normalized before prediction and denormalized after
    each step to maintain physical meaning.
    
    Args:
        model: Trained HamiltonianNN model
        z0: Initial canonical state [x, y, px, py]
        t_eval: Array of times at which to evaluate trajectory
        normalize: Tuple of (z_mean, z_std) normalization statistics from training
        device: Device to compute on ("cpu" or "cuda")
        
    Returns:
        Array of shape (len(t_eval), 4) with trajectory in canonical coordinates
    """
    z_mean, z_std = normalize
    dt = float(np.mean(np.diff(t_eval)))  # Compute time step
    
    # Normalize initial condition
    z = torch.tensor((z0 - z_mean) / z_std, dtype=torch.float32, device=device).unsqueeze(0)
    traj = [z0]  # Store trajectory in physical (denormalized) coordinates
    
    # Integrate forward in time
    for _ in range(len(t_eval) - 1):
        # Compute derivatives from normalized model
        z_dot = hnn_time_derivative(z, model)
        # Take Euler step
        z = z + z_dot * dt
        # Denormalize to physical coordinates for storage
        z_denorm = z.detach().cpu().numpy() * z_std + z_mean
        traj.append(z_denorm.squeeze(0))
    
    return np.stack(traj, axis=0)

def main():
    """Main training and prediction pipeline.
    
    1. Loads training data from CSV files
    2. Trains the Hamiltonian neural network
    3. Saves trained model and normalization statistics
    4. Optionally propagates an orbit and saves predictions
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description="Train Hamiltonian Neural Network on CR3BP dynamics")
    parser.add_argument("--data-dir", default=".", help="Directory containing data_*.csv files")
    parser.add_argument("--pattern", default="data_*.csv", help="Filename pattern to load")
    parser.add_argument("--epochs", type=int, default=300, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=256, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", default="cpu", help="Device: 'cpu' or 'cuda'")
    parser.add_argument("--save", default="hnn_model.pt", help="Path to save trained model")
    parser.add_argument("--steps", type=int, default=200, help="Propagation steps for demo")
    parser.add_argument("--dt", type=float, default=0.01, help="Time step for propagation")
    parser.add_argument("--init", nargs=4, type=float, default=None, help="Initial canonical state [x,y,px,py]")
    parser.add_argument("--init-state", nargs=4, type=float, default=None, help="Initial physical state [x,y,vx,vy]")
    args = parser.parse_args()

    # Load training data
    print("Loading training data...")
    dataset = build_dataset_from_csvs(args.data_dir, args.pattern)
    print(f"Loaded {len(dataset)} training samples")

    # Create and train model
    print(f"\nTraining model on {args.device}...")
    model = HamiltonianNN(in_dim=4, hidden=(128, 128))
    train(model, dataset, epochs=args.epochs, batch_size=args.batch, lr=args.lr, device=args.device)

    # Save trained model with normalization statistics
    torch.save({
        "model_state": model.state_dict(),
        "z_mean": dataset.z_mean,
        "z_std": dataset.z_std,
    }, args.save)
    print(f"\nSaved model to {args.save}")

    # Optional: Propagate an initial condition for demo
    # Determine initial condition: prefer physical state, then canonical, then dataset sample
    if args.init_state is not None:
        # Convert from physical to canonical coordinates
        x0, y0, vx0, vy0 = args.init_state
        z0 = state_to_canonical(np.array([x0], dtype=np.float32), np.array([y0], dtype=np.float32), 
                               np.array([vx0], dtype=np.float32), np.array([vy0], dtype=np.float32))[0]
        t_eval = np.linspace(0.0, args.steps * args.dt, args.steps + 1)
    elif args.init is not None:
        # Use provided canonical coordinates directly
        z0 = np.array(args.init, dtype=np.float32)
        t_eval = np.linspace(0.0, args.steps * args.dt, args.steps + 1)
    else:
        # Use first sample from dataset
        z0 = dataset.z[0].numpy() * dataset.z_std + dataset.z_mean
        t_eval = np.linspace(0.0, args.steps * args.dt, args.steps + 1)

    # Propagate the orbit using learned dynamics
    print(f"\nPropagating orbit for {len(t_eval)} time steps...")
    Z_pred = propagate(model, z0, t_eval, normalize=(dataset.z_mean, dataset.z_std), device=args.device)
    
    # Convert back to physical coordinates
    x_pred, y_pred, vx_pred, vy_pred = canonical_to_state(Z_pred)

    # Save predictions to CSV
    out = pd.DataFrame({
        "t": t_eval,
        "x_pred": x_pred,
        "y_pred": y_pred,
        "vx_pred": vx_pred,
        "vy_pred": vy_pred,
    })
    out.to_csv("hnn_prediction.csv", index=False)
    print("Wrote predictions to hnn_prediction.csv")


if __name__ == "__main__":
    main()
