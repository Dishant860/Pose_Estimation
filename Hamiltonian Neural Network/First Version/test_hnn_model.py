import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import time

start_time = time.time()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def hnn_time_derivative(z: torch.Tensor, model) -> torch.Tensor:
    """Compute z_dot = J ∇H(z) with z.requires_grad_().
    z: (N,4) tensor, columns [x, y, px, py].
    Returns: (N,4)
    """
    z = z.requires_grad_(True)
    H = model(z)
    gradH = torch.autograd.grad(H.sum(), z, create_graph=False)[0]
    # J = [[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]]
    q_dot = gradH[:, 2:4]
    p_dot = -gradH[:, 0:2]
    return torch.cat([q_dot, p_dot], dim=1)


def canonical_to_state(z: np.ndarray):
    """Convert canonical coords [x, y, px, py] to physical state [x, y, vx, vy]."""
    x = z[:, 0]
    y = z[:, 1]
    px = z[:, 2]
    py = z[:, 3]
    vx = px + y
    vy = py - x
    return x, y, vx, vy


def state_to_canonical(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Convert physical state [x, y, vx, vy] to canonical coords [x, y, px, py]."""
    px = vx - y
    py = vy + x
    z = np.stack([x, y, px, py], axis=1)
    return z


def load_model(model_path: str, device: str = "cpu"):
    """Load trained Hamiltonian neural network model as TorchScript."""
    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    
    # Load normalization statistics
    norm_file = model_path.replace(".pt", "_norm.npz")
    norm_data = np.load(norm_file)
    z_mean = norm_data["z_mean"]
    z_std = norm_data["z_std"]
    
    return model, z_mean, z_std


def propagate(model, z0: np.ndarray, t_eval: np.ndarray, 
              z_mean: np.ndarray, z_std: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Propagate initial canonical state z0 across times in t_eval using symplectic Euler."""
    dt = float(np.mean(np.diff(t_eval)))
    z = torch.tensor((z0 - z_mean) / z_std, dtype=torch.float32, device=device).unsqueeze(0)
    traj = [z0]
    
    for _ in range(len(t_eval) - 1):
        z_dot = hnn_time_derivative(z, model)
        z = (z + z_dot * dt).detach()  # break graph growth between steps
        z_denorm = z.detach().cpu().numpy() * z_std + z_mean
        traj.append(z_denorm.squeeze(0))
    
    return np.array(traj)


def calculate_jacobi_constant(state, mu=0.0121505856):
    """Calculate Jacobi constant for a given state."""
    if len(state.shape) == 1:
        state = state.reshape(1, -1)
    
    x = state[:, 0]
    y = state[:, 1]
    px = state[:, 2]
    py = state[:, 3]
    
    # Distances to primaries
    r1 = np.sqrt((x + mu)**2 + y**2)
    r2 = np.sqrt((x - 1 + mu)**2 + y**2)
    
    # Effective potential
    U_eff = (1 - mu) / r1 + mu / r2 + 0.5 * (x**2 + y**2)
    
    # Velocities from canonical momenta
    x_dot = px + y
    y_dot = py - x
    
    # Jacobi constant: C = 2U_eff - (x_dot^2 + y_dot^2)
    C = 2 * U_eff - (x_dot**2 + y_dot**2)
    return C


def main():
    parser = argparse.ArgumentParser(description="Test trained HNN model with different initial conditions")
    parser.add_argument("--model", default="hnn_model.pt", help="Path to saved model checkpoint")
    parser.add_argument("--init-state", nargs=4, type=float, required=True,
                        help="Initial physical state: x y vx vy")
    parser.add_argument("--steps", type=int, default=1000, help="Number of integration steps")
    parser.add_argument("--dt", type=float, default=0.01, help="Time step for integration")
    parser.add_argument("--output", default="hnn_test_prediction.csv", help="Output CSV file")
    parser.add_argument("--plot", action="store_true", help="Plot trajectory")
    parser.add_argument("--device", default="cpu", help="Device to use (cpu or cuda)")
    args = parser.parse_args()
    
    #mu for Earth-Moon system
    mu = 0.0121505856  

    # Load model
    print(f"Loading model from {args.model}...")
    model, z_mean, z_std = load_model(args.model, device=args.device)
    print(f"Model loaded successfully")
    
    # Convert initial state to canonical coordinates
    x0, y0, vx0, vy0 = args.init_state
    z0 = state_to_canonical(np.array([x0]), np.array([y0]), 
                             np.array([vx0]), np.array([vy0]))[0]
    
    print(f"Initial state (physical): x={x0:.6f}, y={y0:.6f}, vx={vx0:.6f}, vy={vy0:.6f}")
    print(f"Initial state (canonical): z={z0}")
    
    # Calculate initial Jacobi constant
    jacobi_initial = calculate_jacobi_constant(z0.reshape(1, -1))[0]
    print(f"Initial Jacobi constant: {jacobi_initial:.10f}")
    
    # Propagate
    t_eval = np.linspace(0.0, args.steps * args.dt, args.steps + 1)
    print(f"Propagating for {args.steps} steps (dt={args.dt}, t_final={t_eval[-1]:.2f})...")
    Z_pred = propagate(model, z0, t_eval, z_mean, z_std, device=args.device)
    
    # Convert back to physical coordinates
    x_pred, y_pred, vx_pred, vy_pred = canonical_to_state(Z_pred)
    
    # Calculate Jacobi constant along trajectory
    jacobi_pred = np.array([calculate_jacobi_constant(Z_pred[i].reshape(1, -1))[0] 
                            for i in range(len(Z_pred))])
    jacobi_error = np.abs(jacobi_pred - jacobi_initial)
    
    # Save to CSV
    out = pd.DataFrame({
        "t": t_eval,
        "x": x_pred,
        "y": y_pred,
        "vx": vx_pred,
        "vy": vy_pred,
        "jacobi": jacobi_pred,
        "jacobi_error": jacobi_error,
    })
    out.to_csv(args.output, index=False)
    print(f"Predictions saved to {args.output}")
    
    # Print energy conservation statistics
    print(f"\nEnergy Conservation Statistics:")
    print(f"  Max Jacobi error: {jacobi_error.max():.6e}")
    print(f"  Mean Jacobi error: {jacobi_error.mean():.6e}")
    print(f"  Final Jacobi constant: {jacobi_pred[-1]:.10f}")
    
    # Plot if requested
    if args.plot:
        plt.figure(figsize=(12, 8))  # Set the figure size to 12x8 inches
        
        # Trajectory in rotating frame
        plt.subplot(2, 2, 1)
        plt.plot(x_pred, y_pred, 'b-', linewidth=0.5)
        plt.plot(x_pred[0], y_pred[0], 'go', markersize=8, label='Initial Position')
        plt.plot(-mu, 0, 'r*', markersize=15, label='Earth')
        plt.plot(1 - mu, 0, 'k*', markersize=15, label='Moon')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.title('Trajectory (Rotating Frame)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        # Trajectory in inertial frame
        x_inertial = x_pred * np.cos(t_eval) - y_pred * np.sin(t_eval)
        y_inertial = x_pred * np.sin(t_eval) + y_pred * np.cos(t_eval)
        plt.subplot(2, 2, 2)
        plt.plot(x_inertial, y_inertial, 'b-', linewidth=0.5)
        plt.plot(x_inertial[0], y_inertial[0], 'go', markersize=8, label='Initial Position')
        plt.plot(-mu, 0, 'r*', markersize=15, label='Earth')
        plt.plot(1 - mu, 0, 'k*', markersize=15, label='Moon')
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Trajectory (Inertial Frame)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axis('equal')
        
        
        # Jacobi constant error
        plt.subplot(2, 2, 3)
        plt.semilogy(t_eval, jacobi_error, 'r-', linewidth=2)
        plt.xlabel('Time')
        plt.ylabel('|C(t) - C(0)|')
        plt.title('Jacobi Constant Error')
        plt.grid(True, alpha=0.3)
        
        
        
        plt.tight_layout()
        plt.savefig("hnn_test_trajectory.png", dpi=150)
        print("Trajectory plot saved to hnn_test_trajectory.png")
        plt.show()

        end_time = time.time()

    print(f"Execution time: {end_time - start_time:.4f} seconds")


if __name__ == "__main__":
    main()
