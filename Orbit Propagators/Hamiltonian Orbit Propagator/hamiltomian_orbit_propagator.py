import numpy as np
import matplotlib.pyplot as plt
from import_data import *

# PCR3BP HAMILTONIAN PROPAGATOR


def cr3bp_hamiltonian_derivatives(state, mu):
 
    #Canonical CR3BP equations in rotating frame.
    #state = [x, y, px, py]

    x, y, px, py = state

    # Distances to primaries
    r1 = np.sqrt((x + mu)**2 + y**2)
    r2 = np.sqrt((x - 1 + mu)**2 + y**2)

    # Potential U(x,y,z) = -(1-mu)/r1 - mu/r2
    # For convention to U(x,y,z) we add -1/2*mu(1-mu) so that L4 adn L5 have a Jacobi constant = 3
    # Ux and Uy are the EFFECTIVE POTENTIAL DERIVATIVES

    Ux = -(1-mu)*(x+mu)/(r1**3) - mu*(x-1+mu)/(r2**3)
    Uy = -(1-mu)*y/(r1**3) - mu*y/(r2**3)

    # Hamiltonian canonical equations (Hamilton's equations)
    # dx/dt = dH/dpx, dy/dt = dH/dpy
    # dpx/dt = -dH/dx, dpy/dt = -dH/dy
    x_dot  = px + y
    y_dot  = py - x

    px_dot = py + Ux   # = -dH/dx (Ux already contains the gradient)
    py_dot = -px + Uy  # = -dH/dy (Uy already contains the gradient)

    #pz_dot = -Uz

    return np.array([x_dot, y_dot, px_dot, py_dot])


def rk4_step(func, state, dt, mu):

    k1 = func(state, mu)
    k2 = func(state + 0.5 * dt * k1, mu)
    k3 = func(state + 0.5 * dt * k2, mu)
    k4 = func(state + dt * k3, mu)

    return state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)


def propagate_cr3bp(initial_state, t_final, dt, mu):
    
    steps = int(t_final / dt)
    
    states = np.zeros((steps+1, 4))
    times  = np.zeros(steps+1)

    states[0] = initial_state
    current_state = initial_state.copy()

    for i in range(steps):
        current_state = rk4_step(cr3bp_hamiltonian_derivatives, current_state, dt, mu)
        states[i+1] = current_state
        times[i+1] = times[i] + dt

    return times, states

def calculate_jacobi_constant(state, mu):

    x, y, px, py = state
    
    # Distances to primaries
    r1 = np.sqrt((x + mu)**2 + y**2)
    r2 = np.sqrt((x - 1 + mu)**2 + y**2)
    
    # Jacobi constant: C = -2H where H is the Hamiltonian
    
    U_bar = -0.5*((1-mu)*r1**2 + mu*r2**2) - (1 - mu)/r1 - mu/r2
    H = 0.5*((px+y)**2 + (py - x)**2) + U_bar
    C = -2*H


    return C


def rotating_to_inertial_frame(times, states):
    x = states[:, 0]
    y = states[:, 1]

    X_in = x*np.cos(times) - y*np.sin(times)
    Y_in = x*np.sin(times) + y*np.cos(times)
    return X_in, Y_in



if __name__ == "__main__":
    #mu for Earth-Moon system
    mu = 0.0121505856

    # Initial conditions, import jpl dataset (in this case Lyapunov orbit around L1)
    x0, y0, z0, vx0, vy0, vz0, jacobi, T, stability = import_data()

    n = 0
    x0 = x0[n]
    y0 = y0[n]
    vx0 = vx0[n]
    vy0 = vy0[n]

    print("Initial Jacobi Constant:", jacobi[0])

    # px0 and py0 to have initial condition for Hamiltonian formalism
    px0 = vx0 - y0 
    py0 = vy0 + x0

    state0 = np.array([x0, y0, px0, py0])

    # Calculate initial Jacobi constant from imported data
    jacobi_initial = jacobi[n]

    dt = 1e-3
    t_final = 4*np.pi

    t, traj = propagate_cr3bp(state0, t_final, dt, mu)

    # Calculate Jacobi constant along the trajectory
    jacobi_values = np.array([calculate_jacobi_constant(state, mu) for state in traj])
    jacobi_error = np.abs(jacobi_values - jacobi_initial)

    X_in, Y_in = rotating_to_inertial_frame(t, traj)

    plt.figure(figsize=(12, 8))  # Set the figure size to 12x8 inches

    plt.subplot(2, 2, 2)
    # Plot trajectory: inertial frame centered in barycenter
    plt.plot(X_in, Y_in, label='Trajectory')
    plt.plot(-mu, 0, 'bo', label='Primary 1 (Earth)')
    plt.plot(1 - mu, 0, 'ro', label='Primary 2 (Moon)')
    plt.plot(x0, y0, 'go', label='Initial Position')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.axis('equal')
    plt.title(' Inertial frame centered in barycenter')
    plt.legend()
    plt.grid(True)

    # Plot trajectory: rotating frame centered in barycenter
    plt.subplot(2, 2, 1)
    plt.plot(traj[:, 0], traj[:, 1], label='Trajectory')
    plt.plot(-mu, 0, 'bo', label='Primary 1 (Earth)')
    plt.plot(1 - mu, 0, 'ro', label='Primary 2 (Moon)')
    plt.plot(x0, y0, 'go', label='Initial Position')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.axis('equal')
    plt.title('Rotating frame centered in barycenter')
    plt.legend()
    plt.grid(True)

    # Plot Jacobi constant conservation
    plt.subplot(2, 2, 3)
    plt.semilogy(t, jacobi_error, 'r-', linewidth=2, label='Jacobi Constant Error')
    plt.xlabel('Time')
    plt.ylabel('|C(t) - C(0)|')
    plt.title(f'Energy Conservation - Jacobi Constant Error\n(Initial C = {jacobi_initial:.10f})')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()