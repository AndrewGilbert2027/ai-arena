"""
This is a REINFORCE algorithm implementation for the AI Arena. 
This will serve as a template for creating reinforcement learning algorithms that can be used in the arena environment. 

And will help in training agents to perform tasks in the arena environment using the REINFORCE algorithm.
"""

import torch
from arena5.algos.vpg.core import MLPCategoricalActor, discount_cumsum
from arena5.algos.vpg.utils.mpi_pytorch import mpi_avg_grads, sync_params, setup_pytorch_for_mpi
from torch.optim import Adam
import mpi4py.MPI as MPI

def compute_loss(trajectory, model, gamma=0.99):
    obs, actions, rewards, _ = zip(*trajectory)

    # discounted returns come back with negative strides (throws a pytorch error)
    # make a positive-stride copy before tensor conversion ()
    discount_rewards = discount_cumsum(rewards, discount=gamma)
    discount_rewards = discount_rewards.copy()
    discount_rewards = torch.tensor(discount_rewards, dtype=torch.float32)

    obs = torch.stack(obs)                             
    actions = torch.tensor(actions, dtype=torch.long)

    _, log_probs = model(obs, actions) # Handles vectorized inputs and outputs
    loss = -(log_probs * discount_rewards).mean()
    return loss




class ReinforcePolicy:
    """
    TODO:
    1. Synchronize the gradient updates across multiple processes. (Use importance sampling with buffer every 200 steps)

    Right now this isn't optimized for multiple processes, but it will work. 
    The current implementation could run into a deadlock if one process finishes before the others and a still running process-
    tries to synchronize the gradients.

    2. Implement a method to save the policy weights after training is complete.
    3. Implement a method to load the policy weights from a saved file.
    """
    def __init__(self, env, policy_comm, optim=None, lr=1e-3):
        self.env = env                 # The environment in which the agent will interact with (proxy environment)
        self.policy_comm = policy_comm # Needed to synchronize the policy across multiple processes (for gradient updates)
        self.obs_space = env.observation_space
        self.act_space = env.action_space
        print("Hello I am a REINFORCE policy with observation space:", self.obs_space,
              "and action space:", self.act_space)
    
        
        # Fix: Extract the number of actions from the Discrete action space
        act_dim = self.act_space.n if hasattr(self.act_space, 'n') else self.act_space
        
        self.model = MLPCategoricalActor(obs_space=self.obs_space,
                                         act_dim=act_dim,  # Use act_dim instead of self.act_space
                                         hidden_sizes=[64, 64],
                                         activation=torch.nn.ReLU)
        self.optimizer = optim(self.model.parameters(), lr=lr) if optim else Adam(self.model.parameters(), lr=lr)

    def run(self, num_steps, data_dir, policy_record=None):
        """
        Run the REINFORCE algorithm for a specified number of steps.
        This function will train the agent using the REINFORCE algorithm. 
        Args:
            num_steps (int): The number of steps to run the algorithm.
            data_dir (str): Directory to save the policy record.
            policy_record (PolicyRecord, optional): Record to save the policy results.

        Steps:
        1. Synchronize the policy across processes.
        2. Collect trajectories locally by interacting with the environment.
        3. Compute returns and advantages.
        4. Compute loss and gradients on the local process.
        5. Synchronize gradients across processes (mpi_average).
        6. Update the policy using the computed gradients.
        7. Repeat steps 2-6 for the specified number of steps on each process. 
        """
        setup_pytorch_for_mpi(comm=self.policy_comm)
        sync_params(self.model, comm=self.policy_comm)
        local_steps = int(num_steps / self.policy_comm.Get_size())
        obs = self.env.reset()
        trajectory = []
        
        for stp in range(local_steps):
            obs_tensor = torch.tensor(obs, dtype=torch.float32)
            action, log_prob = self.model.act(obs_tensor)
            next_obs, reward, done, _ = self.env.step(action)
            trajectory.append((obs_tensor, action, reward, log_prob))
            obs = next_obs


            if done:
                obs = self.env.reset()
                 # Compute returns and advantages
                 # TODO: Could use a more efficient way to compute returns
                returns = [reward for _, _, reward, _ in trajectory]

                # Compute loss and gradients
                self.optimizer.zero_grad()
                loss = compute_loss(trajectory, self.model)
                loss.backward()
                mpi_avg_grads(self.model, comm=self.policy_comm)
                self.optimizer.step()

                total_reward = sum(returns)
                avg_return = total_reward / len(trajectory) if trajectory else 0
                if policy_record is not None:
                    print("Average return for this trajectory:", avg_return)
                    print("Total reward for this trajectory:", total_reward)
                    print("Length of trajectory:", len(trajectory))
                    policy_record.add_result(avg_return, len(trajectory))
                trajectory = [] # Reset trajectory for the next episode
                
        # Save the policy record if provided
        if policy_record is not None:
            policy_record.save()
            print("Policy record saved for the REINFORCE policy.")
        print("REINFORCE policy run completed for", num_steps, "steps.")