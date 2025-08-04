from mpi4py import MPI
import os, subprocess, sys
import numpy as np


def mpi_fork(n, bind_to_core=False):
    """
    Re-launches the current script with workers linked by MPI.

    Also, terminates the original process that launched it.

    Taken almost without modification from the Baselines function of the
    `same name`_.

    .. _`same name`: https://github.com/openai/baselines/blob/master/baselines/common/mpi_fork.py

    Args:
        n (int): Number of process to split into.

        bind_to_core (bool): Bind each MPI process to a core.
    """
    if n<=1: 
        return
    if os.getenv("IN_MPI") is None:
        env = os.environ.copy()
        env.update(
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            IN_MPI="1"
        )
        args = ["mpirun", "-np", str(n)]
        if bind_to_core:
            args += ["-bind-to", "core"]
        args += [sys.executable] + sys.argv
        subprocess.check_call(args, env=env)
        sys.exit()


def msg(m, string='', comm=None):
    if comm is None:
        comm = MPI.COMM_WORLD
    print(('Message from %d: %s \t '%(comm.Get_rank(), string))+str(m))

def proc_id(comm=None):
    """Get rank of calling process."""
    if comm is None:
        comm = MPI.COMM_WORLD
    return comm.Get_rank()

def allreduce(x, buff, op, comm=None):
    if comm is None:
        comm = MPI.COMM_WORLD
    return comm.Allreduce(x, buff, op=op)

def num_procs(comm=None):
    """Count active MPI processes."""
    if comm is None:
        return MPI.COMM_WORLD.Get_size()
    else:
        return comm.Get_size()

def broadcast(x, root=0, comm=None):
    if comm is None:
        comm = MPI.COMM_WORLD
    comm.Bcast(x, root=root)

def mpi_op(x, op, comm=None):
    x, scalar = ([x], True) if np.isscalar(x) else (x, False)
    x = np.asarray(x, dtype=np.float32)
    buff = np.zeros_like(x, dtype=np.float32)
    allreduce(x, buff, op=op, comm=comm)
    return buff[0] if scalar else buff

def mpi_sum(x, comm=None):
    return mpi_op(x, MPI.SUM, comm=comm)

def mpi_avg(x, comm=None):
    """Average a scalar or vector over MPI processes."""
    return mpi_op(x, MPI.SUM, comm=comm) / num_procs(comm=comm)
    
def mpi_statistics_scalar(x, with_min_and_max=False, comm=None):
    """
    Get mean/std and optional min/max of scalar x across MPI processes.

    Args:
        x: An array containing samples of the scalar to produce statistics
            for.

        with_min_and_max (bool): If true, return min and max of x in 
            addition to mean and std.
            
        comm: MPI communicator to use. If None, uses MPI.COMM_WORLD.
    """
    x = np.array(x, dtype=np.float32)
    global_sum, global_n = mpi_sum([np.sum(x), len(x)], comm=comm)
    mean = global_sum / global_n

    global_sum_sq = mpi_sum(np.sum((x - mean)**2), comm=comm)
    std = np.sqrt(global_sum_sq / global_n)  # compute global std

    if with_min_and_max:
        global_min = mpi_op(np.min(x) if len(x) > 0 else np.inf, op=MPI.MIN, comm=comm)
        global_max = mpi_op(np.max(x) if len(x) > 0 else -np.inf, op=MPI.MAX, comm=comm)
        return mean, std, global_min, global_max
    return mean, std