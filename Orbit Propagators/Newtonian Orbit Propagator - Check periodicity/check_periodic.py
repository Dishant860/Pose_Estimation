import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import time
import pandas as pd
from import_data import *
start_time = time.time()


# CR3BP equations of motion in rotating frame
# with the LARGER MASS, m1 to the left of the origin at (-mu,0)
# and m2, or the planet (ie. Earth), is at (1 - mu, 0)
#
#                L4
#
# -L3----m1--+-------L1--m2--L2-
#
#                L5
#
# Adapted from the code of Shane Ross (revised 9.23.97)
def prtbp(t, x, mu):
    mu1 = 1 - mu  # mass of larger primary (nearest origin on left)
    mu2 = mu      # mass of smaller primary (furthest from origin on right)

    r3 = ((x[0] + mu2) ** 2 + x[1] ** 2) ** 1.5  # r: distance to m1, LARGER MASS
    R3 = ((x[0] - mu1) ** 2 + x[1] ** 2) ** 1.5  # R: distance to m2, smaller mass

    xdot = np.zeros(4)
    xdot[0] = x[2]
    xdot[1] = x[3]
    xdot[2] = x[0] - (mu1 * (x[0] + mu2) / r3) - (mu2 * (x[0] - mu1) / R3) + 2 * x[3]
    xdot[3] = x[1] - (mu1 * x[1] / r3) - (mu2 * x[1] / R3) - 2 * x[2]
    
    return xdot

def prtbp_3d(t, x, mu):
    mu1 = 1 - mu
    mu2 = mu

    # x = [x, y, z, vx, vy, vz]
    r1 = ((x[0] + mu2)**2 + x[1]**2 + x[2]**2)**1.5
    r2 = ((x[0] - mu1)**2 + x[1]**2 + x[2]**2)**1.5

    xdot = np.zeros(6)
    xdot[0] = x[3]  # dx/dt = vx
    xdot[1] = x[4]  # dy/dt = vy
    xdot[2] = x[5]  # dz/dt = vz
    xdot[3] = x[0] - (mu1 * (x[0] + mu2) / r1) - (mu2 * (x[0] - mu1) / r2) + 2 * x[4]
    xdot[4] = x[1] - (mu1 * x[1] / r1) - (mu2 * x[1] / r2) - 2 * x[3]
    xdot[5] = - (mu1 * x[2] / r1) - (mu2 * x[2] / r2)
    return xdot

# Transformation from M body-centered rotating (nondim.) coordinates to
# inertial (nondim.) coordinates
def rot2iner(X, t, M=0, mu=0, del_offset=0):
    # Defaults
    # Handled by function signature default arguments

    if M == 1:
        d = -mu  # distance to LARGER  primary in CR3BP (M1)
    elif M == 2:
        d = 1 - mu  # distance to smaller primary in CR3BP (M2)
    elif M == 0:
        d = 0  # center-of-mass is the origin
    else:
        # Handle unexpected M value, though original Matlab doesn't explicitly
        # error, it would fall through. We'll default d=0 as in M=0 case.
        # Or raise an error for strictness. Let's default to 0 to match
        # the implicit behavior if M is not 0, 1, or 2.
        d = 0


    c = np.cos(t + del_offset)
    s = np.sin(t + del_offset)

    # Ensure X is a numpy array for consistent indexing and operations
    X = np.asarray(X)

    # Initialize Xin with the correct shape (number of rows in X, 4 columns)
    Xin = np.zeros((X.shape[0], 4))

    Xin[:, 0] = c * (X[:, 0] - d) - s * X[:, 1]
    Xin[:, 1] = s * (X[:, 0] - d) + c * X[:, 1]
    Xin[:, 2] = -s * (X[:, 0] + X[:, 3] - d) + c * (X[:, 2] - X[:, 1])
    Xin[:, 3] = c * (X[:, 0] + X[:, 3] - d) + s * (X[:, 2] - X[:, 1])

    return Xin

def rot2iner3D(X, t, M=0, mu=0, del_offset=0):
    """
    Transform from rotating to inertial frame for 2D or 3D CR3BP states.
    X: array of shape (N, 4) or (N, 6)
    t: scalar or array of length N
    Returns: array of same shape as X
    """
    X = np.asarray(X)
    N, D = X.shape
    if D not in [4, 6]:
        raise ValueError("X must have shape (N, 4) for 2D or (N, 6) for 3D states.")

    if M == 1:
        d = -mu
    elif M == 2:
        d = 1 - mu
    elif M == 0:
        d = 0
    else:
        d = 0

    t = np.asarray(t)
    if t.ndim == 0:
        t = np.full(N, t)
    elif t.shape[0] != N:
        raise ValueError("t must be scalar or have same length as X")

    c = np.cos(t + del_offset)
    s = np.sin(t + del_offset)

    Xin = np.zeros_like(X)

    # Position
    Xin[:, 0] = c * (X[:, 0] - d) - s * X[:, 1]
    Xin[:, 1] = s * (X[:, 0] - d) + c * X[:, 1]
    if D == 6:
        Xin[:, 2] = X[:, 2]  # z unchanged

    # Velocity
    Xin[:, 2 if D == 4 else 3] = -s * (X[:, 0] + X[:, 2 if D == 4 else 4] - d) + c * (X[:, 2 if D == 4 else 3] - X[:, 1])
    Xin[:, 3 if D == 4 else 4] = c * (X[:, 0] + X[:, 2 if D == 4 else 4] - d) + s * (X[:, 2 if D == 4 else 3] - X[:, 1])
    if D == 6:
        Xin[:, 5] = X[:, 5]  # vz unchanged

    return Xin


# Energy function for the CR3BP system
def energy(X, mu):

    X = np.asarray(X)
    
    mu1 = 1.0 - mu
    mu2 = mu
    
    x = X[:, 0]
    y = X[:, 1]
    vx = X[:, 2]
    vy = X[:, 3]
    
    Vsqrd = vx**2 + vy**2
    r1 = np.sqrt((x + mu2)**2 + y**2)
    r2 = np.sqrt((x - mu1)**2 + y**2)
    
    Ubar = - mu1 / r1 - mu2 / r2 - 0.5 * (x**2 + y**2) - 0.5 * mu1 * mu2
    
    E = 0.5 * Vsqrd + Ubar
    return E


# Energy function for the CR3BP system
def energy3d(X, mu):
    """
    Compute the effective energy (0.5*v^2 + Ubar) for 3D rotating-frame states.
    X: array-like shape (N,6) with columns [x,y,z,vx,vy,vz]
    """

    # X should be Nx6 where columns are [x, y, z, vx, vy, vz]
    X = np.asarray(X)

    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    vx = X[:, 3]
    vy = X[:, 4]
    vz = X[:, 5]
    
    # mu is the mass ratio, mu1 is the larger primary, mu2 the smaller
    mu1 = 1.0 - mu
    mu2 = mu

    Vsqrd = vx**2 + vy**2 + vz**2
    r1 = np.sqrt((x + mu2)**2 + y**2 + z**2)
    r2 = np.sqrt((x - mu1)**2 + y**2 + z**2)

    Ubar = - mu1 / r1 - mu2 / r2 - 0.5 * (x**2 + y**2) - 0.5 * mu1 * mu2

    E = 0.5 * Vsqrd + Ubar
    return E


def cr3bp_2dprop(prop_period, X0, mu):
    T = 2 * np.pi  # period of primaries in non-dimensional units
    tfinal = prop_period * T
    tspan = np.arange(0, tfinal, 0.001 * T)

    opts = {'rtol': 1e-6, 'atol': 1e-8}
    sol = solve_ivp(lambda t, X: prtbp(t, X, mu), [tspan[0], tspan[-1]], X0, method='RK45', **opts)

    t = sol.t
    X = sol.y.T

    x = X[:, 0]
    y = X[:, 1]
    vx = X[:, 2]
    vy = X[:, 3]

    Xin_m1 = rot2iner(X, t, 1, mu)
    Xin_m2 = rot2iner(X, t, 2, mu)


    return t, X



    
def cr3bp_3dprop(prop_period, X0, mu, t_start_check):
    T = 2 * np.pi  # period of primaries in non-dimensional units
    tfinal = prop_period
    tspan = np.arange(0, tfinal, 0.01 * T)

    opts = {'rtol': 1e-10, 'atol': 1e-12}
    sol = solve_ivp(lambda t, X: prtbp_3d(t, X, mu), [tspan[0], tspan[-1]], X0, method='RK45', **opts)

    t = sol.t
    X = sol.y.T

    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    vx = X[:, 3]
    vy = X[:, 4]
    vz = X[:, 5]

    Xin_m1 = rot2iner3D(X, t, 1, mu)
    Xin_m2 = rot2iner3D(X, t, 2, mu)

    periodic = 0


    # Check periodicity at the final state (after one complete period)
    #periodic = check_periodicity(X0, X[-1,:], verbose=True)
    
    for i in range(len(t)):
        if t[i] > t_start_check:  # Only check after t_start_check time
            periodic = check_periodicity(X0, X[i,:], verbose=False)  # Print 5% of orbits for debugging
            if periodic == 1:
                break


    return periodic


def check_periodicity(X0, Xf, tol=1e-2, verbose=False):
    """
    Check if the final state Xf is periodic with respect to the initial state X0
    within a specified tolerance.
    X0, Xf: arrays of shape (4,) or (6,)
    tol: tolerance for periodicity check
    verbose: if True, print the differences for debugging
    Returns: 1 if periodic, 0 otherwise
    """
    X0 = np.asarray(X0)
    Xf = np.asarray(Xf)
    
    if X0.shape != Xf.shape:
        raise ValueError("X0 and Xf must have the same shape.")
    
    # Determine dimensionality
    dim = len(X0)
    
    # Check ONLY position components (x, y, z for 3D or x, y for 2D)
    if dim == 6:
        # 3D case: check x, y, z
        position_indices = [0, 1, 2]
    elif dim == 4:
        # 2D case: check x, y
        position_indices = [0, 1]
    else:
        raise ValueError("X0 must have shape (4,) or (6,)")
    
    difference = np.abs(Xf - X0)
    position_difference = difference[position_indices]
    
    if verbose:
        labels = ['x', 'y', 'z', 'vx', 'vy', 'vz'][:len(X0)]
        print("\nState differences:")
        for i, label in enumerate(labels):
            checked = "(checked)" if i in position_indices else "(not checked)"
            print(f"  {label}: {difference[i]:.6e} (tol: {tol:.6e}) {checked} {'periodic' if difference[i] < tol else 'not periodic'}")
        print(f"  Max position difference: {np.max(position_difference):.6e}")
    
    # Check if all position components are within tolerance
    if np.all(position_difference < tol):
        flag = 1
    else:
        flag = 0
        
    return flag
                        





def import_data_csv(csv_file):
    # Read the CSV file
    data = pd.read_csv(csv_file)
    
    # Extract columns and convert to numpy arrays
    x = np.array(data['x'].values)
    y = np.array(data['y'].values)
    z = np.array(data['z'].values)
    vx = np.array(data['vx'].values)
    vy = np.array(data['vy'].values)
    vz = np.array(data['vz'].values)
    jacobi = np.array(data['jacobi'].values)
    
    
    return x, y, z, vx, vy, vz, jacobi


if __name__ == '__main__':
    #mu for Earth-Moon system
    mu = 0.0121505856  

    # Get L1 
    poly1 = [1, -1 * (3 - mu), (3 - 2 * mu), -mu, 2 * mu, -mu]
    rt1 = np.roots(poly1)
    gamma = None
    for k in range(5):
        if np.isreal(rt1[k]):
            gamma = rt1[k].real
    xL = (1-mu)-gamma
    print(xL)

    x0, y0, z0, vx0, vy0, vz0, jacobi = import_data_csv('predicted_periodic_orbits_only.csv')
    print(len(x0))
    ## Define Period (multiples of period of primaries in nondim. units)
    prop_period = 4 # 4 periods of the primaries

    # Collect all data in a list
    all_orbits = []
    
    for i in range(len(x0)):
        X0_3d = [x0[i], y0[i], z0[i], vx0[i], vy0[i], vz0[i]]
        
        periodic = cr3bp_3dprop(prop_period, X0_3d, mu, t_start_check=0.01)  # Start checking after t      
        
        # Create a DataFrame with proper column names
        orbit_data = pd.DataFrame({
            'orbit_id': [i],
            'x': [x0[i]],
            'y': [y0[i]],
            'z': [z0[i]],
            'vx': [vx0[i]],
            'vy': [vy0[i]],
            'vz': [vz0[i]],
            'jacobi': [jacobi[i]],
            'periodic': [periodic]
        })
        
        # Append to list
        all_orbits.append(orbit_data)
        print(f"Processed orbit {i}")
    
    # Concatenate all data and save to single CSV file
    # true_periodic.csv contains all orbits with a column indicating periodicity (1 for periodic, 0 for non-periodic)
    combined_data = pd.concat(all_orbits, ignore_index=True)
    csv_filename = f'C:\\Users\\nukid\\OneDrive\\Documents\\JMU\\Third Semester\\Pose estimation\\Check_periodicity\\true_periodic.csv'
    combined_data.to_csv(csv_filename, index=False)
    print(f"Saved all orbits to {csv_filename}")

