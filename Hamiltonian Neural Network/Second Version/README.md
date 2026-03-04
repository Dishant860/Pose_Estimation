# Hamiltonian Neural Network for Planar Circular Restricted Three-Body Problem (PCR3BP)

## Overview

This code implements a **Hamiltonian Neural Network (HNN)** to solve the Planar Circular Restricted Three-Body Problem (PCR3BP), a fundamental problem in celestial mechanics. The neural network learns to predict trajectories of a small body (e.g., spacecraft) in the gravitational field of two massive bodies (e.g., Earth and Moon) while preserving the underlying Hamiltonian structure and energy conservation.

## Problem Description

### The PCR3BP System

The PCR3BP describes the motion of a massless particle under the gravitational influence of two massive bodies rotating around their common center of mass. The system is described in a rotating reference frame where the two primaries remain fixed.

**Key Parameters:**
- `μ` (mu): Mass parameter = m₂/(m₁ + m₂), where m₁ and m₂ are the masses of the two bodies
  - Earth-Moon system: μ ≈ 0.012153
  - Sun-Earth system: μ ≈ 3×10⁻⁶
- Initial conditions: Position (x₀, y₀) and momenta (px₀, py₀)

### Equations of Motion

In the rotating frame, Hamilton's equations are:

```
dx/dt = px + y
dy/dt = py - x
dpx/dt = py + x + (1-μ)(x+μ)/r₁³ + μ(x-(1-μ))/r₂³
dpy/dt = -px + y + (1-μ)y/r₁³ + μy/r₂³
```

Where:
- r₁ = √[(x+μ)² + y²] is the distance to the primary body (mass 1-μ)
- r₂ = √[(x-(1-μ))² + y²] is the distance to the secondary body (mass μ)

### The Hamiltonian

The total energy (Hamiltonian) in the rotating frame is:

```
H = ½(px² + py²) + y·px - x·py - (1-μ)/r₁ - μ/r₂
```

This Hamiltonian should be conserved throughout the trajectory, making it a critical constraint for accurate predictions.

## Neural Network Architecture

### Network Structure

The neural network (`odeNet_HH_MM`) is a feedforward network with the following architecture:

```
Input: Time t (1 dimension)
   ↓
Hidden Layer 1: Linear(1 → 128) → sin(·)
   ↓
Hidden Layer 2: Linear(128 → 128) → sin(·)
   ↓
Output Layer: Linear(128 → 4)
   ↓
Outputs: [N₁, N₂, N₃, N₄] (4 dimensions)
```

**Key Design Choices:**
- **Activation Function**: Sine activation (`sin(·)`) instead of ReLU or sigmoid
  - Provides smooth, periodic behavior suitable for orbital dynamics
  - Allows the network to capture oscillatory patterns
- **Hidden Units**: 128 neurons per layer (adjustable)
- **Depth**: 2 hidden layers for sufficient expressivity

### Parametric Solution Method

Instead of directly predicting the state variables, the network uses a **parametric ansatz** that automatically satisfies initial conditions:

```python
f(t) = 1 - exp(-(t - t₀))

x(t) = x₀ + f(t)·N₁(t)
y(t) = y₀ + f(t)·N₂(t)
px(t) = px₀ + f(t)·N₃(t)
py(t) = py₀ + f(t)·N₄(t)
```

**Advantages:**
- At t = t₀: f(0) = 0, so x(t₀) = x₀ (initial conditions automatically satisfied)
- As t → ∞: f(t) → 1, allowing full freedom for the solution
- No explicit loss terms needed for initial conditions

## How Does the Network Learn? (The Key Insight)

### The Learning Mechanism Explained

Unlike traditional supervised learning where the network learns from input-output pairs, **this network learns directly from the physics equations themselves**. Here's exactly how it works:

#### Step-by-Step Learning Process

**1. Network Makes a Prediction**
```
t → Neural Network → [N₁, N₂, N₃, N₄]
                    ↓
          x(t), y(t), px(t), py(t)
```

**2. Compute Derivatives Using Automatic Differentiation**

The key innovation is that we can compute derivatives of the network's predictions with respect to time:

```python
# Network predicts: x(t) = x₀ + (1-e^(-t))·N₁(t)
x = parametricSolutions(t, neural_net, X0)

# Automatically compute dx/dt using chain rule
dx_dt = dfx(t, x)  # This uses PyTorch's autograd!
```

PyTorch tracks the computational graph:
```
t → NN(t) → N₁(t) → f(t)·N₁(t) → x(t)
```

When we compute `dfx(t, x)`, PyTorch automatically computes:
```
dx/dt = ∂x/∂t = ∂x/∂N₁ · ∂N₁/∂weights · ∂weights/∂t + ...
```

**3. Check How Well Physics is Satisfied**

Now we have both sides of Hamilton's equations:
- **Left side**: dx/dt (computed via autograd)
- **Right side**: px + y (from physics formula)

The physics residual is:
```python
fx = dx_dt - (px + y)  # Should be zero if physics is satisfied
```

**4. Compute Loss (How Wrong We Are)**

```python
L_physics = mean(fx²)  # Penalize deviation from physics
L_energy = mean((H(t) - H₀)²)  # Penalize energy violation
L_total = L_physics + L_energy
```

**5. Backpropagation Through the Physics**

The gradient flows backward through the entire computational graph.
```

**6. Update Network Weights**

```python
# Compute gradients
L_total.backward()  # ∂L/∂weights for all parameters

# Update weights to reduce loss
optimizer.step()    # weights ← weights - lr·∂L/∂weights
```

### Why This Works: The Insight

**No Training Data Needed!** The network learns by:

1. **Self-Supervision**: The physics equations ARE the supervision signal
2. **Differentiable Physics**: Since we can differentiate through the physics, we can compute gradients
3. **Gradient Descent**: The network adjusts its weights to make the physics residuals smaller

**Example Iteration:**

```
Iteration 1:
  Network predicts: x(t) = 0.5 (random)
  Physics says: dx/dt should equal px + y = 2.0
  Computed: dx/dt = 0.1 (from network)
  Error: fx = 0.1 - 2.0 = -1.9 (BAD!)
  Loss: L = 1.9² = 3.61
  → Gradient tells network: "increase dx/dt"
  → Network weights updated to make dx/dt closer to 2.0

Iteration 1000:
  Network predicts: x(t) = 1.95
  Computed: dx/dt = 1.98
  Error: fx = 1.98 - 2.0 = -0.02 (BETTER!)
  Loss: L = 0.02² = 0.0004
  → Network is learning the physics!
```

### The Role of Stochastic Time Points

At each iteration, we randomly perturb the time points where we evaluate the physics:

```python
t = [0.1, 0.3, 0.5, ...] + random_noise
```

**Why?** This forces the network to learn the continuous physics everywhere, not just at fixed grid points. It's like asking random questions during an exam—the student must understand the material deeply, not just memorize specific answers.

### The Energy Conservation Constraint

The energy term provides additional supervision:

```python
H(t) = ½(px² + py²) + y·px - x·py - (1-μ)/r₁ - μ/r₂
L_energy = mean((H(t) - H₀)²)
```

This tells the network: "Not only must you satisfy the equations, but the total energy must remain constant." This additional constraint prevents unphysical solutions and improves long-term accuracy.

### What the Network Actually Learns

The network learns to approximate the **flow map** of the Hamiltonian system—a function that maps initial conditions and time to future states while respecting the underlying physics:

```
Φ: (t, x₀, y₀, px₀, py₀) → (x(t), y(t), px(t), py(t))
```

The weights encode:
- The geometry of the phase space
- The force field structure (gravitational interactions)
- The conservation laws (energy, momentum)
- The symplectic structure of Hamiltonian dynamics

## Training Methodology

### Loss Function Components

The total loss is a combination of two terms:

#### 1. Hamilton's Equations Loss (`hamEqs_Loss`)

Measures how well the network satisfies the differential equations:

```
L_eqs = mean[(dx/dt - px - y)²] + 
        mean[(dy/dt - py + x)²] + 
        mean[(dpx/dt - (...))²] + 
        mean[(dpy/dt - (...))²]
```

This ensures the predicted trajectory follows the correct physics.

#### 2. Energy Regularization Loss (`L_erg`)

Enforces energy conservation:

```
L_erg = λ · mean[(H(t) - H₀)²]
```

Where:
- H(t) is the Hamiltonian at time t
- H₀ is the initial energy (constant)
- λ = 1.0 is the weighting factor

**Total Loss:**
```
L_total = L_eqs + L_erg
```

### Training Process

#### Stochastic Collocation Points

At each training iteration, evaluation points are **randomly perturbed**:

```python
t = t_grid + δt·noise
```

Where noise ~ N(0, 0.1·t_max). This:
- Prevents overfitting to specific time points
- Improves generalization
- Acts as a regularization technique

#### Automatic Differentiation

All derivatives (dx/dt, dH/dx, etc.) are computed using PyTorch's automatic differentiation:

```python
def dfx(x, f):
    return grad([f], [x], create_graph=True)[0]
```

This eliminates the need for manual derivative calculations and enables backpropagation through the physics equations.

#### Optimization

- **Optimizer**: Adam with β = (0.999, 0.9999)
- **Learning Rate**: 5×10⁻³
- **Epochs**: 50,000 iterations
- **Early Stopping**: Training stops if loss < 10⁻⁸
- **Best Model Selection**: Saves model with lowest loss from final 20% of training

### Training Parameters

```python
t_max = 2π           # One orbital period (normalized units)
N = 500              # Number of training points
neurons = 128        # Hidden layer size
epochs = 50,000      # Maximum iterations
lr = 5e-3           # Learning rate
minLoss = 1e-8      # Early stopping threshold
```

## Usage

### Running the Code

1. **Set Initial Conditions:**
```python
t0 = 0
x0 = 4.0976123461511266e-1
y0 = -2.6988484146598425e-23
vx0 = -1.9237533891084223e-13
vy0 = 1.4666820372526499
mu = 0.012153  # Earth-Moon system

# Convert to Hamiltonian formalism
px0 = vx0 - y0
py0 = vy0 + x0
X0 = [t0, x0, y0, px0, py0, mu]
```

2. **Train the Network:**
```python
trainModel(X0, t_max, neurons, epochs, n_train, lr, 
           loadWeights=False, minLoss=1e-8, showLoss=True)
```

3. **Load Trained Model:**
```python
model = loadModel(neurons=128)
```

4. **Generate Predictions:**
```python
tTest = torch.linspace(t0, t_max_test, nTest).reshape(-1,1)
tTest.requires_grad = True
x, y, px, py = parametricSolutions(tTest, model, X0)
```

### Output Visualizations

The code generates two main plots:

#### 1. Trajectory Comparison (`PCR3BP_trajectories_ver2.png`)
Shows four subplots comparing:
- **Top-left**: x(t) vs time
- **Top-right**: Energy E(t) vs time
- **Bottom-left**: px(t) vs time  
- **Bottom-right**: Phase space (x vs y) with primary bodies marked

Each includes:
- Green line: Ground truth (scipy solver)
- Blue dashed: Neural network prediction
- Black dotted: Symplectic Euler (N points)
- Red dash-dot: Symplectic Euler (10N points)

#### 2. Error Analysis (`PCR3BP_trajectories_error_ver2.png`)
Shows four subplots of prediction errors:
- **Top-left**: δx(t) error in x-coordinate
- **Top-right**: δpx vs δx in phase space
- **Bottom-left**: δy(t) error in y-coordinate
- **Bottom-right**: δpy vs δy in phase space

#### 3. Loss History (`PCR3BP_loss_ver2.png`)
Log-log plot showing:
- Blue: Total loss over training
- Red: Energy penalty component

## Validation and Comparison

The code validates neural network predictions against:

### 1. Ground Truth (Scipy ODE Solver)
High-accuracy numerical integration using scipy's `odeint` or similar:
```python
x_num, y_num, px_num, py_num = numerical_propagator(t_num, x0, y0, vx0, vy0, mu)
```

### 2. Symplectic Euler Method
A structure-preserving numerical scheme that respects the Hamiltonian structure:
```python
E_s, x_s, y_s, px_s, py_s, t_s = symEuler(Ns, x0, y0, px0, py0, t0, t_max, mu)
```

Compared at two resolutions:
- Standard resolution (N points)
- Fine resolution (10N points)

### Error Metrics

Errors are computed by interpolating ground truth to neural network time points:

```python
x_num_interp = np.interp(t_net.flatten(), t_num, x_num.flatten())
dx = x_num_interp - x  # Position error
```

## Key Features

### Advantages of HNN Approach

1. **Energy Conservation**: Built-in through the loss function
2. **Fast Inference**: Once trained, predictions are nearly instantaneous
3. **Continuous Output**: Can evaluate at any time point, not just grid points
4. **Mesh-Free**: No need to discretize space or time during inference
5. **Generalization**: Can potentially generalize to nearby initial conditions

### Limitations

1. **Training Time**: May require significant computational resources
2. **Specific to Initial Conditions**: Each trajectory requires separate training
3. **Chaos Sensitivity**: Chaotic systems may diverge over long times
4. **Hyperparameter Tuning**: Requires careful balancing of loss weights

## Dependencies

```python
numpy          # Numerical arrays
torch          # Deep learning framework
matplotlib     # Visualization
scipy          # Ground truth solver (in utils_HHsystem)
```

## Mathematical Background

### Why Hamiltonian Formulation?

The Hamiltonian formulation provides several advantages:

1. **Symplectic Structure**: Phase space volume preservation (Liouville's theorem)
2. **Conservation Laws**: Energy is exactly conserved in the continuous system
3. **Long-term Stability**: Hamiltonian systems don't exhibit artificial energy drift
4. **Geometric Integration**: Natural connection to structure-preserving methods

### Physics-Informed Neural Networks (PINNs)

This code is an example of a Physics-Informed Neural Network where:
- The physics equations are embedded directly in the loss function
- The network learns to satisfy both data and physical laws
- No labeled trajectory data is needed—only initial conditions and equations


## File Structure

```
.
├── HamiltonianNet_PCR3BP_ver2.py   # Main implementation
├── utils_HHsystem.py               # Utility functions (Euler, energy, etc.)
├── numerical_propagator.py         # Ground truth solver
├── models/
│   └── model_HH                    # Trained model checkpoint
├── data/
│   └── loss.txt                    # Training loss history
└── *.png                           # Generated plots
```

## Tips for Best Results

1. **Learning Rate**: Start with 5e-3; reduce if training is unstable
2. **Energy Weight**: Increase from 1.0 to 2-5 if energy drift is observed
3. **Network Size**: 128-256 neurons for complex orbits, 64-80 for simple ones
4. **Training Time**: Monitor loss plot; stop if plateau is reached
5. **Data Type**: Use `torch.float64` for better numerical precision
6. **Perturbation**: Reduce noise (0.05-0.1) for smoother convergence


## License and Attribution

Based on work by Marios Mattheakis (original author). Modified and extended for PCR3BP applications.

