import multiprocessing
import numpy as np
import os
import torch
from mpi4py import MPI
from arena5.algos.vpg.utils.mpi_tools import broadcast, mpi_avg, num_procs, proc_id

def setup_pytorch_for_mpi(comm=None):
    """
    Avoid slowdowns caused by each separate process's PyTorch using
    more than its fair share of CPU resources.
    
    Args:
        comm: MPI communicator to use. If None, uses MPI.COMM_WORLD.
    """
    #print('Proc %d: Reporting original number of Torch threads as %d.'%(proc_id(comm), torch.get_num_threads()), flush=True)
    if torch.get_num_threads()==1:
        return
    fair_num_threads = max(int(torch.get_num_threads() / num_procs(comm)), 1)
    torch.set_num_threads(fair_num_threads)
    #print('Proc %d: Reporting new number of Torch threads as %d.'%(proc_id(comm), torch.get_num_threads()), flush=True)

def mpi_avg_grads(module, comm=None):
    """ 
    Average contents of gradient buffers across MPI processes.
    
    Args:
        module: PyTorch module whose gradients should be averaged.
        comm: MPI communicator to use. If None, uses MPI.COMM_WORLD.
    """
    if comm is None:
        comm = MPI.COMM_WORLD
    if num_procs(comm)==1:
        return
    for p in module.parameters():
        if p.grad is not None:
            p_grad_numpy = p.grad.numpy()   # numpy view of tensor data
            avg_p_grad = mpi_avg(p.grad.numpy(), comm=comm)
            p_grad_numpy[:] = avg_p_grad[:]

def sync_params(module, comm=None):
    """ 
    Sync all parameters of module across all MPI processes.
    
    Args:
        module: PyTorch module whose parameters should be synchronized.
        comm: MPI communicator to use. If None, uses MPI.COMM_WORLD.
    """
    if num_procs(comm)==1:
        return
    for p in module.parameters():
        p_numpy = p.data.numpy()
        broadcast(p_numpy, comm=comm)