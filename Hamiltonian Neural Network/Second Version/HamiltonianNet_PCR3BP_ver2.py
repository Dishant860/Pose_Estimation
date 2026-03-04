

import numpy as np
import torch
import torch.optim as optim
from torch.autograd import grad
import matplotlib.pyplot as plt
import time
import copy
from os import path
import sys
from hamiltonian_numerical_propagator import *

from utils_HHsystem import symEuler, HH_exact, HHsolution, energy

dtype=torch.float64


# %matplotlib inline
plt. close('all')


# Define the sin() activation function
class mySin(torch.nn.Module):
    @staticmethod
    def forward(input):
        return torch.sin(input)
   
    
   #####################################
# Hamiltonian Neural Network (HNN) class
####################################


# Calculate the derivatice with auto-differention
def dfx(x,f):
    return grad([f], [x], grad_outputs=torch.ones(x.shape, dtype=dtype), create_graph=True)[0]

def perturbPoints(grid,t0,tf,sig=0.5):
#   stochastic perturbation of the evaluation points
#   force t[0]=t0  & force points to be in the t-interval
    delta_t = grid[1] - grid[0]  
    noise = delta_t * torch.randn_like(grid)*sig
    t = grid + noise
    t.data[2] = torch.ones(1,1)*(-1)
    t.data[t<t0]=t0 - t.data[t<t0]
    t.data[t>tf]=2*tf - t.data[t>tf]
    # t.data[0] = torch.ones(1,1)*t0
    t.requires_grad = False
    return t

    
def parametricSolutions(t, nn, X0):
    # parametric solutions
    t0, x0, y0, px0, py0, _ = X0[0],X0[1],X0[2],X0[3],X0[4],X0[5]
    N1, N2, N3, N4 = nn(t)
    dt =t-t0
#### THERE ARE TWO PARAMETRIC SOLUTIONS. Uncomment f=dt 
    f = (1-torch.exp(-dt))
    #f=dt
    x_hat  = x0  + f*N1
    y_hat  = y0  + f*N2
    px_hat = px0 + f*N3
    py_hat = py0 + f*N4
    return x_hat, y_hat, px_hat, py_hat

def hamEqs_Loss(t,x,y,px,py,mu):
    # Define the loss function by Hamilton Eqs. for PCR3BP
    # mu is the mass parameter (mass of smaller body / total mass)
    xd,yd,pxd,pyd= dfx(t,x),dfx(t,y),dfx(t,px),dfx(t,py)
    
    # Distances to primary bodies
    r1 = torch.sqrt((x + mu)**2 + y**2 + 1e-10)  # distance to primary (1-mu)
    r2 = torch.sqrt((x - (1-mu))**2 + y**2 + 1e-10)  # distance to secondary (mu)
    
    # PCR3BP equations of motion in rotating frame
    fx  = xd - px - y
    fy  = yd - py + x
    fpx = pxd - py + x + (1-mu)*(x + mu)/r1.pow(3) + mu*(x - (1-mu))/r2.pow(3)
    fpy = pyd + px + y + (1-mu)*y/r1.pow(3) + mu*y/r2.pow(3)
    
    Lx  = (fx.pow(2)).mean();  Ly  = (fy.pow(2)).mean(); 
    Lpx = (fpx.pow(2)).mean(); Lpy = (fpy.pow(2)).mean();
    L = Lx + Ly + Lpx + Lpy
    return L


def jacobi_constant(x, y, px, py, mu):
    """Compute Jacobi constant: C = -2*H where H is the Hamiltonian in rotating frame"""
    r1 = torch.sqrt((x + mu)**2 + y**2 + 1e-10)
    r2 = torch.sqrt((x - (1-mu))**2 + y**2 + 1e-10)
    
    # Hamiltonian in rotating frame
    H = 0.5*(px**2 + py**2) + y*px - x*py - (1-mu)/r1 - mu/r2
    C = -2*H
    return C




def hamiltonian(x,y,px,py,mu):
    #returns the hamiltonian for PCR3BP in rotating frame
    # H = 0.5*(px^2 + py^2) + y*px - x*py - (1-mu)/r1 - mu/r2
    # Convert to tensors if scalars
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=dtype)
    if not isinstance(y, torch.Tensor):
        y = torch.tensor(y, dtype=dtype)
    if not isinstance(px, torch.Tensor):
        px = torch.tensor(px, dtype=dtype)
    if not isinstance(py, torch.Tensor):
        py = torch.tensor(py, dtype=dtype)
    
    r1 = torch.sqrt((x + mu)**2 + y**2 + 1e-10)  # distance to primary
    r2 = torch.sqrt((x - (1-mu))**2 + y**2 + 1e-10)  # distance to secondary
    
    K = 0.5*(px**2 + py**2)  # Kinetic energy
    Coriolis = y*px - x*py  # Coriolis term in rotating frame
    V = -(1-mu)/r1 - mu/r2  # Gravitational potential
    
    ham = K + Coriolis + V
    return ham


def hamiltonian_Loss(t,x,y,px,py,mu):
# Define the loss function as the time derivative of the hamiltonian for PCR3BP
    xd,yd,pxd,pyd= dfx(t,x),dfx(t,y),dfx(t,px),dfx(t,py)
    
    r1 = torch.sqrt((x + mu).pow(2) + y.pow(2) + 1e-10)
    r2 = torch.sqrt((x - (1-mu)).pow(2) + y.pow(2) + 1e-10)
    
    ham = 0.5*(px.pow(2)+py.pow(2)) + y*px - x*py - (1-mu)/r1 - mu/r2
    
    hx  = grad([ham], [x], grad_outputs=torch.ones(x.shape, dtype=dtype), create_graph=True)[0]
    hy  = grad([ham], [y], grad_outputs=torch.ones(y.shape, dtype=dtype), create_graph=True)[0]
    hpx = grad([ham], [px], grad_outputs=torch.ones(px.shape, dtype=dtype), create_graph=True)[0]
    hpy = grad([ham], [py], grad_outputs=torch.ones(py.shape, dtype=dtype), create_graph=True)[0]
    ht = hx*xd + hy*yd + hpx*pxd + hpy*pyd
    L = (ht.pow(2)).mean()
    return L


# NETWORK ARCHITECTURE

# A two hidden layer NN, 1 input & two output
class odeNet_HH_MM(torch.nn.Module):
    def __init__(self, D_hid=10):
        super(odeNet_HH_MM,self).__init__()

        # Define the Activation
#         self.actF = torch.nn.Sigmoid()   
        self.actF = mySin()
        
        # define layers
        self.Lin_1   = torch.nn.Linear(1, D_hid)
        self.Lin_2   = torch.nn.Linear(D_hid, D_hid)
        self.Lin_out = torch.nn.Linear(D_hid, 4)

    def forward(self,t):
        # layer 1
        l = self.Lin_1(t);    h = self.actF(l)
        # layer 2
        l = self.Lin_2(h);    h = self.actF(l)
        # output layer
        r = self.Lin_out(h)
        xN  = (r[:,0]).reshape(-1,1); yN  = (r[:,1]).reshape(-1,1)
        pxN = (r[:,2]).reshape(-1,1); pyN = (r[:,3]).reshape(-1,1)
        return xN, yN, pxN, pyN

# Train the NN
def run_odeNet_HH_MM(X0, tf, neurons, epochs, n_train, lr, PATH="models/model_HH", loadWeights=False,
                     minLoss=1e-6, energy_weight=0.1, jacobi_weight=0.05, l2_weight=1e-6):
                    
    fc0 = odeNet_HH_MM(neurons)
    fc1 =  copy.deepcopy(fc0) # fc1 is a deepcopy of the network with the lowest training loss
    # optimizer
    betas = [0.999, 0.9999]
    
    optimizer = optim.Adam(fc0.parameters(), lr=lr, betas=betas)
    Loss_history = [];     Llim =  1 
    Loss_erg_history= []
    
    t0=X0[0]
    x0, y0, px0, py0, mu = X0[1], X0[2], X0[3], X0[4], X0[5]
    # Initial Energy and Jacobi constant that should be conserved
    
    ham0 = hamiltonian(x0,y0,px0,py0,mu)
    C0 = jacobi_constant(torch.tensor(x0, dtype=dtype), torch.tensor(y0, dtype=dtype),
                         torch.tensor(px0, dtype=dtype), torch.tensor(py0, dtype=dtype), mu)
    grid = torch.linspace(t0, tf, n_train).reshape(-1,1)
    
    
    
## LOADING WEIGHTS PART if PATH file exists and loadWeights=True
    if path.exists(PATH) and loadWeights==True:
        checkpoint = torch.load(PATH)
        fc0.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        tt = checkpoint['epoch']
        Ltot = checkpoint['loss']
        fc0.train(); # or model.eval
    
    
## TRAINING ITERATION    
    TeP0 = time.time()
    for tt in range(epochs):
        # Perturbing the evaluation points & forcing t[0]=t0
        t=perturbPoints(grid,t0,tf,sig=0.15*tf)  # Moderate perturbation
        t.requires_grad = True

        # Network solutions 
        x,y,px,py = parametricSolutions(t,fc0,X0)

        # LOSS FUNCTION
        # 1. Loss function defined by Hamilton Eqs.
        L_ham = hamEqs_Loss(t,x,y,px,py,mu)
        
        # 2. ENERGY REGULARIZATION - Moderate weighting for stability
        ham = hamiltonian(x,y,px,py,mu)
        L_erg = energy_weight * ((ham - ham0).pow(2)).mean()
        
        # 3. JACOBI CONSTANT CONSERVATION - PCR3BP conserved quantity (optional, can set weight to 0)
        C_pred = jacobi_constant(x, y, px, py, mu)
        L_jacobi = jacobi_weight * ((C_pred - C0).pow(2)).mean()
        
        # 4. L2 REGULARIZATION - Mild weight regularization
        L_l2 = l2_weight * sum(p.pow(2).sum() for p in fc0.parameters())
        
        # Combine all losses
        Ltot = L_ham + L_erg + L_jacobi + L_l2
    

        # OPTIMIZER
        Ltot.backward(retain_graph=False)
        optimizer.step() 
        loss = Ltot.data.numpy()
        loss_erg = L_erg.data.numpy()
        optimizer.zero_grad()

        # keep the loss function history
        Loss_history.append(loss)       
        Loss_erg_history.append(loss_erg)

        # Keep the best model (lowest loss) by using a deep copy
        if tt > 0.8*epochs and Ltot < Llim:
            fc1 = copy.deepcopy(fc0)
            Llim = Ltot 
        
        # Print progress periodically
        if (tt+1) % max(1, epochs // 10) == 0:
            print(f"Epoch {tt+1}/{epochs} - Total Loss: {loss:.6e}, Energy: {loss_erg:.6e}")

        # break the training after a threshold of accuracy
        if Ltot < minLoss:
            fc1 = copy.deepcopy(fc0)
            print(f'Reach minimum requested loss at epoch {tt}: {Ltot.item():.6e}')
            break



    TePf = time.time()
    runTime = TePf - TeP0     
    
    
    torch.save({
    'epoch': tt,
    'model_state_dict': fc1.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': Ltot,
    }, PATH)

    return fc1, Loss_history, runTime, Loss_erg_history

###

def trainModel(X0, t_max, neurons, epochs, n_train, lr, loadWeights=True, minLoss=1e-6, showLoss=True,
              energy_weight=0.1, jacobi_weight=0.05, l2_weight=1e-6, PATH='models/'):
    model, loss, runTime, loss_erg = run_odeNet_HH_MM(
        X0, t_max, neurons, epochs, n_train, lr,
        loadWeights=loadWeights, minLoss=minLoss,
        energy_weight=energy_weight, jacobi_weight=jacobi_weight, l2_weight=l2_weight)

    np.savetxt('data/loss.txt',loss)
    
    if showLoss==True :
        print('Training time (minutes):', runTime/60)
        print('Training Loss: ',  loss[-1] )
        plt.figure()
        plt.loglog(loss,'-b',alpha=0.975, label='Total loss')
        plt.loglog(loss_erg,'-r',alpha=0.75, label='Energy penalty')
        plt.legend()
        plt.tight_layout()
        plt.ylabel('Loss');plt.xlabel('t')
    
        plt.savefig('PCR3BP_loss_ver2.png')
    

def loadModel(PATH="models/model_HH", neurons=80):
    if path.exists(PATH):
        fc0 = odeNet_HH_MM(neurons)
        checkpoint = torch.load(PATH)
        fc0.load_state_dict(checkpoint['model_state_dict'])
        fc0.eval()
    else:
        print('Warning: There is not any trained model. Terminate')
        sys.exit()

    return fc0    



############
# Set the initial state for PCR3BP
# mu is the mass parameter (for Earth-Moon: mu ≈ 0.012153, for Sun-Earth: mu ≈ 3e-6)
# Example: Halo orbit around L1 point in Earth-Moon system
t0 = 0
x0 = 4.0976123461511266e-1
y0 = -2.6988484146598425e-23
vx0 = -1.9237533891084223e-13
vy0 = 1.4666820372526499	
mu = 0.012153

# px0 and py0 to have initial condition for Hamiltonian formalism
px0 = vx0 - y0  # vx0 is x_dot
py0 = vy0 + x0

X0 = [t0, x0, y0, px0, py0, mu]

# Run first a short time prediction. 
# Then load the model and train for longer time

# ## SHORT TIME
#t_max, N =  6*np.pi, 500; 
#print(t_max * 0.069, ' Lyapunov times prediction'); dt = t_max/N; 
#n_train, neurons, epochs, lr = N, 80, int(2e4 ), 8e-3
#trainModel(X0, t_max, neurons, epochs, n_train, lr,  loadWeights=False, minLoss=1e-8, showLoss=True)


## LONG TIME: use loadWeights=True
# For PCR3BP, one period is 2π in normalized units
t_max, N = 2*np.pi, 500
print('Prediction time:', t_max, ' (normalized time units)'); dt = t_max/N
n_train, neurons, epochs, lr = N, 80, int(5e4), 1e-3  # Conservative learning rate
# TRAIN THE NETWORK with conservative regularization weights
trainModel(X0, t_max, neurons, epochs, n_train, lr, loadWeights=False, minLoss=1e-6,
          energy_weight=0.0, jacobi_weight=0.0, l2_weight=0, showLoss=True)

model = loadModel(neurons=neurons)



#####################################
# TEST THE PREDICTED SOLUTIONS
#######################################3
# 

nTest = N ; t_max_test = 1.0*t_max
tTest = torch.linspace(t0,t_max_test,nTest)

tTest = tTest.reshape(-1,1)
tTest.requires_grad=True
t_net = tTest.detach().numpy()


x,y,px,py =parametricSolutions(tTest,model,X0)
x=x.data.numpy(); y=y.data.numpy()
px=px.data.numpy(); py=py.data.numpy()
mu = X0[5]
E  = energy(x, y, px, py, mu, system='pcr3bp')



dt = 1e-3
# ####################
# Scipy solver
######################
t_num = np.linspace(t0, t_max_test, int(t_max_test/dt)+1)
print('prop time length',len(t_num))
E0, E_ex = HH_exact(len(t_num),x0, y0, px0, py0, mu, system='pcr3bp')
x_num, y_num, px_num, py_num = hamiltonian_numerical_propagator()
print('numerical points',len(x_num))
E_num = energy(x_num, y_num, px_num, py_num, mu, system='pcr3bp')



# ###################
# # Symplectic Euler
# # ####################
Ns = n_train -1
E_s, x_s, y_s, px_s, py_s, t_s = symEuler(Ns, x0,y0, px0,py0,t0,t_max_test,mu, system='pcr3bp')
# # 10 times more time points

Ns10 = 10*n_train

T0 = time.time()
E_s10, x_s10, y_s10, px_s10, py_s10, t_s10 = symEuler(Ns10, x0,y0, px0,py0,t0,t_max_test,mu, system='pcr3bp')
runTimeEuler = time.time() - T0
print('Euler runtime is ', runTimeEuler/60)

################
# Make the plots
#################

# Figure for trajectories: x(t), p(t), energy in time E(t), 
#          and phase space trajectory p(x)

lineW = 2 # Line thickness

plt.figure(figsize=(10,8))

plt.subplot(2,2,1)
plt.plot(t_num,x_num,'-g',linewidth=lineW, label='Ground truth'); 
plt.plot(t_net, x,'--b', label='Neural Net'); 
plt.plot(t_s,x_s,':k',linewidth=lineW, label='Symplectic Euler'); 
plt.plot(t_s10,x_s10,'-.r',linewidth=lineW, label='Symplectic Euler x 10 points'); 
plt.ylabel('x');plt.xlabel('t')
plt.legend()

plt.subplot(2,2,2)

plt.plot(t_num,E_ex,'-g',linewidth=lineW); 
plt.plot(t_net, E,'--b')
plt.plot(t_s,E_s,':k',linewidth=lineW); 
plt.plot(t_s10,E_s10,'-.r',linewidth=lineW); 
plt.ylabel('E');plt.xlabel('t')
plt.ylim([1.1*E0,0.9*E0])


plt.subplot(2,2,3)
plt.plot(t_num,px_num,'-g',linewidth=lineW); 
plt.plot(t_net, px,'--b')
plt.plot(t_s,px_s,':k',linewidth=lineW); 
plt.plot(t_s10,px_s10,'-.r',linewidth=lineW); 
plt.ylabel('$p_x$');plt.xlabel('t')


plt.subplot(2,2,4)
plt.plot(x_num,y_num,'-g',linewidth=lineW); 
plt.plot(x, y,'--b')
plt.plot(x_s,y_s,'--k',linewidth=lineW); 
plt.plot(x_s10, y_s10,'-.r',linewidth=lineW)
plt.plot(-mu,0,'ok',markersize=10,label='Primary Body (1-mu)')
plt.plot(1-mu,0,'or',markersize=10,label='Secondary Body (mu)') 
plt.ylabel('y');plt.xlabel('x')

plt.tight_layout()
plt.savefig('PCR3BP_trajectories_ver2.png')




# calculate the errors for the solutions obtained by network 
# Interpolate numerical solution to match network time points
x_num_interp = np.interp(t_net.flatten(), t_num, x_num.flatten())
y_num_interp = np.interp(t_net.flatten(), t_num, y_num.flatten())
px_num_interp = np.interp(t_net.flatten(), t_num, px_num.flatten())
py_num_interp = np.interp(t_net.flatten(), t_num, py_num.flatten())

dx = x_num_interp.reshape(-1,1) - x
dpx = px_num_interp.reshape(-1,1) - px
dy = y_num_interp.reshape(-1,1) - y
dpy = py_num_interp.reshape(-1,1) - py

# # calculate the errors for the solutions obtained by Euler
x_numN, y_numN, px_numN, py_numN   = HHsolution(Ns,t_s, x0, y0, px0, py0, mu, system='pcr3bp')
dx_s = x_numN - x_s;        dpx_s = px_numN - px_s
dy_s = y_numN - y_s;        dpy_s = py_numN - py_s

x_numN, y_numN, px_numN, py_numN   = HHsolution(Ns10,t_s10, x0, y0, px0, py0, mu, system='pcr3bp')
dx_s10 =  x_numN - x_s10;      dpx_s10 = px_numN - px_s10
dy_s10 = y_numN -  y_s10;       dpy_s10 = py_numN - py_s10





plt.figure(figsize=(10,8))


plt.subplot(2,2,1)
plt.plot(t_net,dx, 'b', label='Neural Net')
plt.plot(t_s, dx_s, ':k', label='Symplectic Euler')
plt.plot(t_s10, dx_s10, '-.r', label='Symplectic Euler x 10')
plt.ylabel('$\delta_x$');plt.xlabel('t')
plt.legend()



plt.subplot(2,2,2)
plt.plot(dx,dpx,'b')
plt.plot(dx_s, dpx_s, ':k')
plt.plot(dx_s10, dpx_s10, '-.r')
plt.ylabel('$\delta_{p_x}$'); plt.xlabel('$\delta_x$')


plt.subplot(2,2,3)
plt.plot(t_net,dy, 'b')
plt.plot(t_s, dy_s, ':k')
plt.plot(t_s10, dy_s10, '-.r')
plt.ylabel('$\delta_y$');plt.xlabel('t')

plt.subplot(2,2,4)
plt.plot(dy,dpy,'b')
plt.plot(dy_s, dpy_s, ':k')
plt.plot(dy_s10, dpy_s10, '-.r')
plt.ylabel('$\delta_{p_y}$'); plt.xlabel('$\delta_y$');

plt.tight_layout()
plt.savefig('PCR3BP_trajectories_error_ver2.png')

