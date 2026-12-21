"""Cross-Entropy Method (CEM) policy training for Gymnasium CartPole-v1.

Trains a two-layer feedforward policy network (``Net``) on the ``CartPole-v1``
environment by sampling batches of episodes, filtering to episodes at or above
a reward percentile threshold, and updating the network with cross-entropy loss
via Adam. Training metrics (``loss``, ``reward_bound``, and ``reward_mean``)
are logged to TensorBoard until ``reward_mean`` exceeds 475.

Attributes
----------
HIDDEN_SIZE : int
    Number of units in the hidden layer of ``Net`` (default: 128).
BATCH_SIZE : int
    Number of completed episodes collected per training iteration (default: 16).
PERCENTILE : int
    Reward percentile threshold used to select elite episodes (default: 70).
"""

from typing import List, Generator, Tuple
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter

import gymnasium as gym

HIDDEN_SIZE = 128
BATCH_SIZE = 16
PERCENTILE = 70


class Net(nn.Module):
    """Feedforward policy network mapping environment observations to action logits.

    Parameters
    ----------
    obs_size : int
        Dimensionality of the environment observation vector.
    hidden_size : int
        Number of units in the hidden linear layer.
    n_actions : int
        Number of discrete actions (output logits).

    Attributes
    ----------
    net : nn.Sequential
        Two-layer fully connected network with a ReLU activation between layers.
    """

    def __init__(self, obs_size: int, hidden_size: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_size, hidden_size), nn.ReLU(), nn.Linear(hidden_size, n_actions))

    def forward(self, x: torch.Tensor):
        """Compute raw action scores (logits) for a batch of observations.

        Parameters
        ----------
        x : torch.Tensor
            Input observation tensor of shape ``(batch_size, obs_size)``.

        Returns
        -------
        torch.Tensor
            Unnormalized action scores of shape ``(batch_size, n_actions)``.
        """

        return self.net(x)


@dataclass
class EpisodeStep:
    """Single environment transition recorded during an episode.

    Attributes
    ----------
    observation : NDArray
        Environment observation received prior to taking ``action``.
    action : int
        Discrete action selected and executed for ``observation``.
    """

    observation: NDArray
    action: int


@dataclass
class Episode:
    """Completed episode containing its total reward and recorded steps.

    Attributes
    ----------
    reward : float
        Cumulative scalar reward accumulated over the episode.
    steps : List[EpisodeStep]
        Ordered sequence of ``EpisodeStep`` instances recorded in the episode.
    """

    reward: float
    steps: List[EpisodeStep]


def iterate_batches(env: gym.Env, net: Net, batch_size: int) -> Generator[List[Episode], None, None]:
    """Generate batches of completed episodes by interacting with an environment.

    Continuously steps through ``env`` by sampling actions from the softmax
    probability distribution produced by ``net`` without tracking gradients.
    Records observations, actions, and cumulative rewards for each episode,
    resetting the environment upon termination or truncation, and yields a list
    of episodes whenever ``batch_size`` episodes have been collected.

    Parameters
    ----------
    env : gym.Env
        Gymnasium environment to sample episodes from.
    net : Net
        Policy network that maps an observation tensor to raw action scores
        (logits).
    batch_size : int
        Number of completed episodes to collect per yielded batch.

    Yields
    ------
    List[Episode]
        A list of length ``batch_size`` containing completed ``Episode``
        instances, each storing its total reward and sequence of
        ``EpisodeStep`` objects.
    """

    sm = nn.Softmax(dim=1)

    batch: List[Episode] = []
    episode_reward = 0.0
    episode_steps: List[EpisodeStep] = []

    observation, _ = env.reset()

    while True:
        with torch.no_grad():
            observation_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            action_probabilities = sm(net(observation_tensor)).numpy()[0]

        action = int(np.random.choice(len(action_probabilities), p=action_probabilities))

        next_observation, reward, is_done, is_trunc, _ = env.step(action=action)
        episode_reward += float(reward)
        episode_steps.append(EpisodeStep(observation=observation, action=action))

        if is_done or is_trunc:
            batch.append(Episode(reward=episode_reward, steps=episode_steps))

            episode_reward = 0.0
            episode_steps = []
            next_observation, _ = env.reset()

            if len(batch) == batch_size:
                yield batch
                batch = []

        observation = next_observation


def filter_batch(batch: List[Episode], percentile: float) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Filter a batch of episodes by reward percentile into training tensors.

    Computes the reward threshold at ``percentile`` and the mean reward across
    all episodes in ``batch``. Collects observations and actions from episodes
    whose total reward is greater than or equal to the threshold, stacking the
    observations and converting both collections into PyTorch tensors.

    Parameters
    ----------
    batch : List[Episode]
        Completed episodes to evaluate and filter.
    percentile : float
        Percentile value in ``[0, 100]`` used to compute the minimum reward
        threshold via ``numpy.percentile``.

    Returns
    -------
    train_observations_tensor : torch.Tensor
        2D ``torch.float32`` tensor of stacked observations from all qualifying
        episodes.
    train_actions_tensor : torch.Tensor
        1D ``torch.int64`` tensor of actions corresponding to
        ``train_observations_tensor``.
    reward_bound : float
        Reward threshold at the specified ``percentile``.
    reward_mean : float
        Mean total reward across all episodes in ``batch``.
    """

    rewards = [episode.reward for episode in batch]
    reward_bound = float(np.percentile(rewards, percentile))
    reward_mean = float(np.mean(rewards))

    train_observations: List[NDArray] = []
    train_actions: List[int] = []

    for episode in batch:
        if episode.reward < reward_bound:
            continue

        train_observations.extend([step.observation for step in episode.steps])
        train_actions.extend([step.action for step in episode.steps])

    train_observations_tensor = torch.as_tensor(np.vstack(train_observations), dtype=torch.float32)
    train_actions_tensor = torch.as_tensor(train_actions, dtype=torch.long)
    return train_observations_tensor, train_actions_tensor, reward_bound, reward_mean


if __name__ == "__main__":
    # Train a model
    env = gym.make("CartPole-v1")
    assert env.observation_space.shape is not None
    obs_size = env.observation_space.shape[0]
    assert isinstance(env.action_space, gym.spaces.Discrete)
    n_actions = int(env.action_space.n)

    network = Net(obs_size=obs_size, hidden_size=HIDDEN_SIZE, n_actions=n_actions)
    print(network)
    objective = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params=network.parameters(), lr=0.01)
    writer = SummaryWriter(comment="-cartpole")

    for iter_no, batch in enumerate(iterate_batches(env=env, net=network, batch_size=BATCH_SIZE)):
        observations, actions, reward_bound, reward_mean = filter_batch(batch=batch, percentile=PERCENTILE)
        optimizer.zero_grad()

        action_logits = network(observations)
        loss = objective(action_logits, actions)
        loss.backward()
        optimizer.step()

        print(f"{iter_no}: loss={loss.item():.3f}, reward_mean={reward_mean:.1f}, rw_bound={reward_bound:.1f}")
        writer.add_scalar("loss", loss.item(), iter_no)
        writer.add_scalar("reward_bound", reward_bound, iter_no)
        writer.add_scalar("reward_mean", reward_mean, iter_no)

        if reward_mean > 475:
            print("Solved!")
            break

    # Visualize performance of the model
    env = gym.make("CartPole-v1", render_mode="human")
    observation, info = env.reset()

    episode_over = False
    total_reward = 0

    while not episode_over:
        with torch.no_grad():
            # Convert the observation into tensor
            observation_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            logits = network(observation_tensor)
            action = int(torch.argmax(logits, dim=1).item())

            observation, reward, terminated, truncated, info = env.step(action=action)
            total_reward += float(reward)
            episode_over = terminated or truncated

    env.close()
    writer.close()
