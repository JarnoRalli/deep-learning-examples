"""Train a Deep Convolutional GAN (DCGAN) on Atari frames using PyTorch Ignite.

Collects live gameplay frames from multiple Atari 2600 environments
(``ALE/Breakout-v5``, ``ALE/AirRaid-v5``, and ``ALE/Pong-v5``) using a random
policy, preprocesses them into ``(3, 64, 64)`` tensors normalized to
``[-1, 1]``, and trains a transposed-convolutional Generator against a
strided-convolutional Discriminator using ``BCEWithLogitsLoss``, one-sided
label smoothing, and an event-driven PyTorch Ignite ``Engine``.

Running averages of generator/discriminator losses and sample image grids
(real vs. generated frames) are logged continuously to TensorBoard under
``runs/``.

Usage
-----
Run on CPU (default):
    $ python PyTorch/atari_gan_ignite.py

Run on an NVIDIA GPU:
    $ python PyTorch/atari_gan_ignite.py --dev cuda

Monitor training metrics and generated images in TensorBoard:
    $ tensorboard --logdir=runs

Notes
-----
- Based on the PyTorch Ignite Atari DCGAN example from Maxim Lapan's *Deep
  Reinforcement Learning Hands-On*, updated for Gymnasium ``v1.0+``
  (``ale-py``) and ``pytorch-ignite==0.5.1``, and stabilized with DCGAN normal
  weight initialization, ``LeakyReLU(0.2)`` discriminator activations, and
  one-sided label smoothing (``0.9``).
- The Ignite engine runs indefinitely until interrupted with ``Ctrl+C``.
"""

import argparse
from collections.abc import Iterator, Sequence
import logging
import random
from typing import Any, TypeVar

import ale_py
import cv2
import gymnasium as gym
from gymnasium import spaces
from ignite.engine import Engine, Events
from ignite.handlers import Timer
from ignite.handlers.tensorboard_logger import OutputHandler, TensorboardLogger
from ignite.metrics import RunningAverage
import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
gym.register_envs(ale_py)

LATENT_VECTOR_SIZE = 100
DISCR_FILTERS = 64
GENER_FILTERS = 64
BATCH_SIZE = 16

# Image size that the input image will be scaled to
IMAGE_SIZE = 64

# Learning and reporting parameters
LEARNING_RATE = 0.0001
REPORT_EVERY_ITER = 100
SAVE_IMAGE_EVERY_ITER = 1000

ActType = TypeVar("ActType")


class InputWrapper(gym.ObservationWrapper[NDArray[np.float32], ActType, NDArray[np.uint8]]):
    """Preprocess image observations by resizing, transposing axes, and casting to float32.

    Transforms HWC ``uint8`` image observations to CHW ``float32`` arrays
    suitable for deep convolutional neural network architectures.

    Type Parameters
    ---------------
    WrapperObsType : NDArray[np.float32]
        Output observation type returned by ``reset()`` and ``step()``.
    ActType : TypeVar
        Action type passed through unchanged from the wrapped environment.
    ObsType : NDArray[np.uint8]
        Input observation type received from the wrapped environment.

    Parameters
    ----------
    env : gym.Env[NDArray[np.uint8], ActType]
        The Gymnasium environment to wrap. Must have a ``spaces.Box``
        observation space with three dimensions (height, width, channels).

    Attributes
    ----------
    observation_space : gymnasium.spaces.Box
        The transformed observation space with shape ``(CHANNELS, IMAGE_SIZE, IMAGE_SIZE)``
        and dtype ``np.float32``.

    Raises
    ------
    AssertionError
        If the wrapped environment's ``observation_space`` is not an instance of
        ``gymnasium.spaces.Box``.
    """

    def __init__(self, env: gym.Env[NDArray[np.uint8], ActType]) -> None:
        """Initialize the wrapper and update the environment's observation space.

        Parameters
        ----------
        env : gym.Env[NDArray[np.uint8], ActType]
            The Gymnasium environment to wrap.

        Raises
        ------
        AssertionError
            If ``env.observation_space`` is not an instance of ``spaces.Box``.
        """
        super().__init__(env)
        old_space = self.observation_space
        assert isinstance(old_space, spaces.Box)
        self.observation_space = spaces.Box(
            low=0.0,
            high=255.0,
            shape=(old_space.shape[2], IMAGE_SIZE, IMAGE_SIZE),
            dtype=np.float32,
        )

    def observation(self, observation: NDArray[np.uint8]) -> NDArray[np.float32]:
        """Resize, transpose, and cast a raw image observation.

        Parameters
        ----------
        observation : NDArray[np.uint8]
            Raw observation array with shape ``(H, W, C)`` and dtype ``np.uint8``.

        Returns
        -------
        NDArray[np.float32]
            Preprocessed observation array with shape ``(CHANNELS, IMAGE_SIZE, IMAGE_SIZE)``
            and dtype ``np.float32``.
        """
        new_obs = cv2.resize(observation, (IMAGE_SIZE, IMAGE_SIZE))
        new_obs = np.moveaxis(new_obs, 2, 0)
        return new_obs.astype(np.float32)


class Discriminator(nn.Module):
    """Strided-convolutional discriminator for 64x64 Atari RGB frames.

    Maps a batch of normalized image tensors of shape ``(B, C, 64, 64)`` to
    unbounded scalar logits of shape ``(B,)`` representing real-vs-fake
    classification scores suitable for ``nn.BCEWithLogitsLoss``.

    Parameters
    ----------
    input_shape : tuple[int, ...]
        Shape of a single input observation in ``(C, H, W)`` format. Only the
        channel dimension ``input_shape[0]`` is used to configure the first
        convolutional layer.

    Attributes
    ----------
    network : nn.Sequential
        Sequential stack of strided 2D convolutions, batch normalization
        layers, and ``LeakyReLU(0.2)`` activations.
    """

    def __init__(self, input_shape: tuple[int, ...]) -> None:
        """Initialize the discriminator convolutional layers.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Shape of a single input observation in ``(C, H, W)`` format.
        """
        super().__init__()

        self.network = nn.Sequential(
            # input: (B, C, 64, 64) -> (B, 64, 32, 32)
            nn.Conv2d(in_channels=input_shape[0], out_channels=DISCR_FILTERS, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # 1st: (B, 64, 32, 32) -> (B, 128, 16, 16)
            nn.Conv2d(in_channels=DISCR_FILTERS, out_channels=DISCR_FILTERS * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(DISCR_FILTERS * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 2nd: (B, 128, 16, 16) -> (B, 256, 8, 8)
            nn.Conv2d(in_channels=DISCR_FILTERS * 2, out_channels=DISCR_FILTERS * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(DISCR_FILTERS * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 3rd: (B, 256, 8, 8) -> (B, 512, 4, 4)
            nn.Conv2d(in_channels=DISCR_FILTERS * 4, out_channels=DISCR_FILTERS * 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # head: (B, 512, 4, 4) -> (B, 1, 1, 1)
            nn.Conv2d(in_channels=DISCR_FILTERS * 8, out_channels=1, kernel_size=4, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw classification logits for a batch of images.

        Parameters
        ----------
        x : torch.Tensor
            Input batch of images with shape ``(B, C, 64, 64)``.

        Returns
        -------
        torch.Tensor
            1D tensor of raw discriminator logits with shape ``(B,)``.
        """
        conv_output: torch.Tensor = self.network(x)
        return conv_output.view(-1, 1).squeeze(dim=1)


class Generator(nn.Module):
    """Transposed-convolutional generator producing 64x64 Atari RGB frames.

    Upsamples a batch of 1D latent vectors of shape ``(B, LATENT_VECTOR_SIZE, 1, 1)``
    into synthetic image tensors of shape ``(B, C, 64, 64)`` normalized to
    ``[-1, 1]`` via a final ``Tanh`` activation.

    Parameters
    ----------
    output_shape : tuple[int, ...]
        Target shape of a single generated image in ``(C, H, W)`` format. Only
        the channel dimension ``output_shape[0]`` is used to configure the final
        transposed convolution.

    Attributes
    ----------
    network : nn.Sequential
        Sequential stack of transposed 2D convolutions, batch normalization
        layers, ``ReLU`` activations, and a terminal ``Tanh`` layer.
    """

    def __init__(self, output_shape: tuple[int, ...]) -> None:
        """Initialize the generator transposed-convolutional layers.

        Parameters
        ----------
        output_shape : tuple[int, ...]
            Target shape of a single generated image in ``(C, H, W)`` format.
        """
        super().__init__()

        self.network = nn.Sequential(
            # input: (B, Z, 1, 1) -> (B, 512, 4, 4)
            nn.ConvTranspose2d(
                in_channels=LATENT_VECTOR_SIZE, out_channels=GENER_FILTERS * 8, kernel_size=4, stride=1, padding=0
            ),
            nn.BatchNorm2d(GENER_FILTERS * 8),
            nn.ReLU(),
            # 1st: (B, 512, 4, 4) -> (B, 256, 8, 8)
            nn.ConvTranspose2d(in_channels=GENER_FILTERS * 8, out_channels=GENER_FILTERS * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENER_FILTERS * 4),
            nn.ReLU(),
            # 2nd: (B, 256, 8, 8) -> (B, 128, 16, 16)
            nn.ConvTranspose2d(in_channels=GENER_FILTERS * 4, out_channels=GENER_FILTERS * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENER_FILTERS * 2),
            nn.ReLU(),
            # 3rd: (B, 128, 16, 16) -> (B, 64, 32, 32)
            nn.ConvTranspose2d(in_channels=GENER_FILTERS * 2, out_channels=GENER_FILTERS, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(GENER_FILTERS),
            nn.ReLU(),
            # head: (B, 64, 32, 32) -> (B, C, 64, 64)
            nn.ConvTranspose2d(in_channels=GENER_FILTERS, out_channels=output_shape[0], kernel_size=4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate a batch of synthetic images from latent noise vectors.

        Parameters
        ----------
        x : torch.Tensor
            Latent noise tensor of shape ``(B, LATENT_VECTOR_SIZE, 1, 1)``.

        Returns
        -------
        torch.Tensor
            Generated image batch of shape ``(B, C, 64, 64)`` with pixel
            values in ``[-1, 1]``.
        """
        output: torch.Tensor = self.network(x)
        return output


def weights_init(m: nn.Module) -> None:
    """Initialize Conv and BatchNorm weights using standard DCGAN normal distributions.

    Parameters
    ----------
    m : nn.Module
        Submodule passed recursively by ``nn.Module.apply()``.
    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0.0)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0.0)


def iterate_batches(
    envs: Sequence[gym.Env[NDArray[np.float32], Any]],
    batch_size: int = BATCH_SIZE,
) -> Iterator[torch.Tensor]:
    """Yield normalized batches of Atari observations sampled across environments.

    Randomly steps through the provided environments, filters out near-black
    transition frames (mean pixel intensity <= 0.01), and yields batches scaled
    to ``[-1.0, 1.0]``.

    Parameters
    ----------
    envs : Sequence[gym.Env[NDArray[np.float32], Any]]
        Collection of preprocessed Gymnasium environments producing
        ``(C, H, W)`` ``float32`` arrays in ``[0, 255]``.
    batch_size : int, optional
        Number of frames per yielded batch, by default ``BATCH_SIZE``.

    Yields
    ------
    torch.Tensor
        Batch of normalized frames with shape ``(batch_size, C, H, W)`` and
        dtype ``torch.float32`` in ``[-1.0, 1.0]``.
    """
    batch: list[NDArray[np.float32]] = [e.reset()[0] for e in envs]
    env_gen = iter(lambda: random.choice(envs), None)

    while True:
        e = next(env_gen)
        action = e.action_space.sample()
        obs, _reward, is_done, is_trunc, _info = e.step(action=action)
        if np.mean(obs) > 0.01:
            batch.append(obs)
        if len(batch) == batch_size:
            batch_np = np.array(batch, dtype=np.float32)
            yield torch.tensor(batch_np * 2.0 / 255.0 - 1.0)
            batch.clear()
        if is_done or is_trunc:
            e.reset()


def train(device_name: str) -> None:
    """Run the event-driven PyTorch Ignite DCGAN training loop.

    Instantiates the wrapped Atari environments, initializes the Generator and
    Discriminator networks with DCGAN normal weights, attaches Ignite
    ``RunningAverage``, ``Timer``, and ``TensorboardLogger`` handlers, and
    executes the training engine until interrupted.

    Parameters
    ----------
    device_name : str
        PyTorch device identifier (e.g., ``"cpu"`` or ``"cuda"``).
    """
    device = torch.device(device_name)
    envs: list[InputWrapper[Any]] = [
        InputWrapper(gym.make(name)) for name in ("ALE/Breakout-v5", "ALE/AirRaid-v5", "ALE/Pong-v5")
    ]

    shape = envs[0].observation_space.shape
    assert shape is not None

    discriminator_net = Discriminator(input_shape=shape).to(device)
    generator_net = Generator(output_shape=shape).to(device)

    discriminator_net.apply(weights_init)
    generator_net.apply(weights_init)

    objective = nn.BCEWithLogitsLoss()
    generator_optimizer = optim.Adam(params=generator_net.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))
    discriminator_optimizer = optim.Adam(params=discriminator_net.parameters(), lr=LEARNING_RATE, betas=(0.5, 0.999))

    true_labels = torch.full((BATCH_SIZE,), 0.9, device=device)
    fake_labels = torch.zeros(BATCH_SIZE, device=device)

    tb = TensorboardLogger(log_dir=None)

    def process_batch(trainer: Engine, batch: torch.Tensor) -> tuple[float, float]:
        """Execute one adversarial discriminator and generator update step.

        Parameters
        ----------
        trainer : ignite.engine.Engine
            Active Ignite training engine holding current iteration state.
        batch : torch.Tensor
            Batch of real normalized observations from ``iterate_batches``.

        Returns
        -------
        tuple[float, float]
            Scalar discriminator loss and generator loss for the current step.
        """
        generator_input = torch.randn(BATCH_SIZE, LATENT_VECTOR_SIZE, 1, 1, device=device)
        batch = batch.to(device)
        generator_output = generator_net(generator_input)

        # Train discriminator
        discriminator_optimizer.zero_grad()
        discriminator_output_true = discriminator_net(batch)
        discriminator_output_fake = discriminator_net(generator_output.detach())
        discriminator_loss = objective(discriminator_output_true, true_labels) + objective(discriminator_output_fake, fake_labels)
        discriminator_loss.backward()
        discriminator_optimizer.step()

        # Train generator
        generator_optimizer.zero_grad()
        discriminator_output = discriminator_net(generator_output)
        generator_loss = objective(discriminator_output, true_labels)
        generator_loss.backward()
        generator_optimizer.step()

        if trainer.state.iteration % SAVE_IMAGE_EVERY_ITER == 0:
            fake_img = vutils.make_grid(generator_output[:64], normalize=True, value_range=(-1, 1))
            tb.writer.add_image("fake", fake_img, trainer.state.iteration)
            real_img = vutils.make_grid(batch[:64], normalize=True, value_range=(-1, 1))
            tb.writer.add_image("real", real_img, trainer.state.iteration)
            tb.writer.flush()

        return discriminator_loss.item(), generator_loss.item()

    engine = Engine(process_batch)
    RunningAverage(output_transform=lambda out: out[1]).attach(engine, "avg_loss_gen")
    RunningAverage(output_transform=lambda out: out[0]).attach(engine, "avg_loss_dis")

    handler = OutputHandler(tag="train", metric_names=["avg_loss_gen", "avg_loss_dis"])
    tb.attach(engine, log_handler=handler, event_name=Events.ITERATION_COMPLETED)

    timer = Timer()
    timer.attach(engine)

    @engine.on(Events.ITERATION_COMPLETED)
    def log_losses(trainer: Engine) -> None:
        """Log exponential running averages of losses every ``REPORT_EVERY_ITER`` steps."""
        if trainer.state.iteration % REPORT_EVERY_ITER == 0:
            log.info(
                "%d in %.2fs: gen_loss=%.3e, dis_loss=%.3e",
                trainer.state.iteration,
                timer.value(),
                trainer.state.metrics["avg_loss_gen"],
                trainer.state.metrics["avg_loss_dis"],
            )
            timer.reset()

    try:
        engine.run(data=iterate_batches(envs))
    finally:
        tb.close()
        for env in envs:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", default="cpu", help="Device name, default=cpu")
    args = parser.parse_args()
    train(device_name=args.dev)
