
import torch
from torch.utils.data import DataLoader
import numpy as np
from scipy.integrate import odeint
   
    
###################
# Symplectic Euler
####################
def symEuler(Ns, x0,y0, px0, py0, t0, t_max,param, system='pcr3bp'):
    """
    Symplectic Euler integration
    param: lam for Henon-Heiles, mu for PCR3BP
    system: 'henon' for Henon-Heiles, 'pcr3bp' for PCR3BP
    """
    t_s = np.linspace(t0, t_max, Ns+1)
    ts = t_max/Ns
    dts = t_max/Ns
    
    x_s = np.zeros(Ns+1); px_s = np.zeros(Ns+1)
    y_s = np.zeros(Ns+1); py_s = np.zeros(Ns+1)
     
    x_s[0], px_s[0], y_s[0], py_s[0] = x0, px0, y0, py0
    
    for n in range(Ns):
        if system == 'pcr3bp':
            mu = param
            # PCR3BP equations (canonical form, matching numerical_propagator)
            x_s[n+1] = x_s[n] + dts*(px_s[n] + y_s[n])
            y_s[n+1] = y_s[n] + dts*(py_s[n] - x_s[n])
            
            r1 = np.sqrt((x_s[n+1] + mu)**2 + y_s[n+1]**2 + 1e-10)
            r2 = np.sqrt((x_s[n+1] - (1-mu))**2 + y_s[n+1]**2 + 1e-10)
            
            px_s[n+1] = px_s[n] + dts*(py_s[n] - (1-mu)*(x_s[n+1] + mu)/r1**3 - mu*(x_s[n+1] - (1-mu))/r2**3)
            py_s[n+1] = py_s[n] + dts*(-px_s[n] - (1-mu)*y_s[n+1]/r1**3 - mu*y_s[n+1]/r2**3)
        else:
            # Henon-Heiles equations
            lam = param
            x_s[n+1] = x_s[n] + dts*px_s[n]
            y_s[n+1] = y_s[n] + dts*py_s[n]
            
            px_s[n+1] = px_s[n] - dts*(x_s[n+1] + 2*lam*x_s[n+1]*y_s[n+1])
            py_s[n+1] = py_s[n] - dts*(y_s[n+1] + lam*(x_s[n+1]**2-y_s[n+1]**2))

    E_euler = energy(x_s, y_s, px_s, py_s, param, system)
    return E_euler, x_s, y_s, px_s, py_s, t_s
 
   
    
   
# Use below in the Scipy Solver   
def f(u, t, param=1, system='pcr3bp'):
    """
    Equations of motion
    param: lam for Henon-Heiles, mu for PCR3BP
    system: 'henon' for Henon-Heiles, 'pcr3bp' for PCR3BP
    """
    x, y, px, py = u      # unpack current values of u
    
    if system == 'pcr3bp':
        mu = param
        r1 = np.sqrt((x + mu)**2 + y**2 + 1e-10)
        r2 = np.sqrt((x - (1-mu))**2 + y**2 + 1e-10)
        
        derivs = [
            px + y,  # dx/dt
            py - x,  # dy/dt
            py - (1-mu)*(x + mu)/r1**3 - mu*(x - (1-mu))/r2**3,  # dpx/dt
            -px - (1-mu)*y/r1**3 - mu*y/r2**3   # dpy/dt
        ]
    else:
        # Henon-Heiles
        lam = param
        derivs = [px, py, -x - 2*lam*x*y, -y - lam*(x**2-y**2)]
    
    return derivs

# Scipy Solver   
def HHsolution(N, t, x0, y0, px0, py0, param=1, system='pcr3bp'):
    """
    Solve equations using scipy odeint
    param: lam for Henon-Heiles, mu for PCR3BP
    system: 'henon' for Henon-Heiles, 'pcr3bp' for PCR3BP
    """
    u0 = [x0, y0, px0, py0]
    # Call the ODE solver
    solPend = odeint(f, u0, t, args=(param, system))
    xP = solPend[:,0];    yP  = solPend[:,1]
    pxP = solPend[:,2];   pyP = solPend[:,3]
    return xP, yP, pxP, pyP

# Energy/Hamiltonian
def energy(x, y, px, py, param=1, system='pcr3bp'):    
    """
    Compute energy/Hamiltonian
    param: lam for Henon-Heiles, mu for PCR3BP
    system: 'henon' for Henon-Heiles, 'pcr3bp' for PCR3BP
    """
    Nx = len(x)
    x = x.reshape(Nx);      y = y.reshape(Nx)
    px = px.reshape(Nx);    py = py.reshape(Nx)
    
    if system == 'pcr3bp':
        mu = param
        r1 = np.sqrt((x + mu)**2 + y**2 + 1e-10)
        r2 = np.sqrt((x - (1-mu))**2 + y**2 + 1e-10)
        E = 0.5*(px**2 + py**2) + y*px - x*py - (1-mu)/r1 - mu/r2
    else:
        # Henon-Heiles
        lam = param
        E = 0.5*(px**2 + py**2) + 0.5*(x**2+y**2) + lam*(x**2*y - y**3/3)
    
    E = E.reshape(Nx)
    return E

# initial energy
def HH_exact(N, x0, y0, vx0, vy0, param=1, system='pcr3bp'):
    """
    Compute initial energy (should be conserved)
    param: lam for Henon-Heiles, mu for PCR3BP
    system: 'henon' for Henon-Heiles, 'pcr3bp' for PCR3BP
    """
    if system == 'pcr3bp':
        mu = param
        r1 = np.sqrt((x0 + mu)**2 + y0**2 + 1e-10)
        r2 = np.sqrt((x0 - (1-mu))**2 + y0**2 + 1e-10)
        E0 = 0.5*(vx0**2 + vy0**2) + y0*vx0 - x0*vy0 - (1-mu)/r1 - mu/r2
    else:
        # Henon-Heiles
        lam = param
        E0 = 0.5*(vx0**2+vy0**2) + 0.5*(x0**2+y0**2) + lam*(x0**2*y0 - y0**3/3)
    
    E_ex = E0*np.ones(N)
    return E0, E_ex
