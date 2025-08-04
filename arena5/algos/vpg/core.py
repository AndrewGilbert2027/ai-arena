import numpy as np
import scipy.signal
from gym.spaces import Box, Discrete

import torch
import torch.nn as nn
from torch.distributions.normal import Normal
from torch.distributions.categorical import Categorical

from collections import deque, namedtuple
import random

def combined_shape(length, shape=None):
    if shape is None:
        return (length,)
    return (length, shape) if np.isscalar(shape) else (length, *shape)


def mlp(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)

def cnn(sizes, activation, output_activation=nn.Identity):
    layers = []
    for j in range(len(sizes)-1):
        act = activation if j < len(sizes)-2 else output_activation
        layers += [nn.Conv2d(sizes[j], sizes[j+1], kernel_size=3, stride=1, padding=1), act()]
    return nn.Sequential(*layers)

def cnn_mlp(cnn_sizes, mlp_sizes, obs_dim, activation=nn.Tanh, output_activation=nn.Identity):
    layers = []
    H, W, C = obs_dim
    curr_h, curr_w = H, W
    print("Building CNN-MLP with input shape:", obs_dim)

    # build conv layers (kernel=3, stride=2, pad=1)
    for j in range(len(cnn_sizes) - 1):
        in_ch, out_ch = cnn_sizes[j], cnn_sizes[j+1]
        layers += [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
            activation()
        ]
        # update spatial dims: floor((in + 2*pad − (kernel−1) −1)/stride +1)
        curr_h = (curr_h + 2*1 - (3 - 1) - 1) // 2 + 1
        curr_w = (curr_w + 2*1 - (3 - 1) - 1) // 2 + 1

    # now flatten and build FC using the true conv_output_size
    conv_output_size = cnn_sizes[-1] * curr_h * curr_w
    # ignore mlp_sizes[0], replace with conv_output_size
    fc_sizes = [conv_output_size] + mlp_sizes[1:]
    layers += [nn.Flatten()]
    for j in range(len(fc_sizes) - 1):
        act_fn = activation if j < len(fc_sizes) - 2 else output_activation
        layers += [
            nn.Linear(fc_sizes[j], fc_sizes[j+1]),
            act_fn()
        ]

    return nn.Sequential(*layers)


def count_vars(module):
    return sum([np.prod(p.shape) for p in module.parameters()])


def discount_cumsum(x, discount):
    """
    magic from rllab for computing discounted cumulative sums of vectors.

    input: 
        vector x, 
        [x0, 
         x1, 
         x2]

    output:
        [x0 + discount * x1 + discount^2 * x2,  
         x1 + discount * x2,
         x2]
    """
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


class Actor(nn.Module):

    def _distribution(self, obs):
        raise NotImplementedError

    def _log_prob_from_distribution(self, pi, act):
        raise NotImplementedError

    def forward(self, obs, act=None):
        # Produce action distributions for given observations, and 
        # optionally compute the log likelihood of given actions under
        # those distributions.
        pi = self._distribution(obs)
        logp_a = None
        if act is not None:
            logp_a = self._log_prob_from_distribution(pi, act)
        return pi, logp_a


class MLPCategoricalActor(Actor):
    def __init__(self, obs_space, act_dim, hidden_sizes, activation):
        super().__init__()
        self.is_image = len(obs_space.shape) == 3
        self.act_dim = act_dim

        if self.is_image:
            H, W, C = obs_space.shape
            self.encoder = cnn_mlp(
                cnn_sizes=[C, 32, 64],
                # first entry will be overwritten by cnn_mlp
                mlp_sizes=[0, *hidden_sizes, act_dim],
                obs_dim=(H, W, C),
                activation=activation
            )
        else:
            obs_dim = obs_space.shape[0]
            self.encoder = mlp([obs_dim] + list(hidden_sizes) + [act_dim], activation)

    def _distribution(self, obs):
        if self.is_image and len(obs.shape) == 3:
            obs = obs.permute(2, 0, 1).unsqueeze(0)  # [C, H, W] -> [1, C, H, W]
        elif self.is_image and len(obs.shape) == 4:
            obs = obs.permute(0, 3, 1, 2)
        logits = self.encoder(obs)
        return Categorical(logits=logits)

    def _log_prob_from_distribution(self, pi, act):
        return pi.log_prob(act)
    
    def act(self, obs):
        pi = self._distribution(obs)
        a_tensor = pi.sample()            # torch tensor, shape [1] or [batch]
        logp_tensor = pi.log_prob(a_tensor)
        a = a_tensor.item()               # scalar
        logp_a = logp_tensor.item()       # scalar
        return a, logp_a


class MLPGaussianActor(Actor):

    def __init__(self, obs_dim, act_dim, hidden_sizes, activation):
        super().__init__()
        log_std = -0.5 * np.ones(act_dim, dtype=np.float32)
        self.log_std = torch.nn.Parameter(torch.as_tensor(log_std))
        self.mu_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim], activation)

    def _distribution(self, obs):
        mu = self.mu_net(obs)
        std = torch.exp(self.log_std)
        return Normal(mu, std)

    def _log_prob_from_distribution(self, pi, act):
        return pi.log_prob(act).sum(axis=-1)    # Last axis sum needed for Torch Normal distribution


class MLPCritic(nn.Module):

    def __init__(self, obs_dim, hidden_sizes, activation):
        super().__init__()
        self.v_net = mlp([obs_dim] + list(hidden_sizes) + [1], activation)

    def forward(self, obs):
        return torch.squeeze(self.v_net(obs), -1) # Critical to ensure v has right shape.



class MLPActorCritic(nn.Module):
    def __init__(self, observation_space, action_space, 
                 hidden_sizes=(64,64), activation=nn.Tanh):
        super().__init__()

        obs_dim = observation_space.shape[0]

        # policy builder depends on action space
        if isinstance(action_space, Box):
            self.pi = MLPGaussianActor(obs_dim, action_space.shape[0], hidden_sizes, activation)
        elif isinstance(action_space, Discrete):
            self.pi = MLPCategoricalActor(obs_dim, action_space.n, hidden_sizes, activation)

        # build value function
        self.v  = MLPCritic(obs_dim, hidden_sizes, activation)

    def step(self, obs):
        with torch.no_grad():
            pi = self.pi._distribution(obs)
            a = pi.sample()
            logp_a = self.pi._log_prob_from_distribution(pi, a)
            v = self.v(obs)
        return a.numpy(), v.numpy(), logp_a.numpy()

    def act(self, obs):
        return self.step(obs)[0]
    

Transition = namedtuple('Transition',
                        ('obs', 'act', 'rew', 'logp_a'))


class VPGBuffer:
    """
    A buffer for storing trajectories experienced by a VPG agent interacting
    with the environment, and for computing advantages and returns
    during training.
    It stores observations, actions, rewards, and other information
    necessary for training the agent.
    """
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        """Save a transition"""
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)




