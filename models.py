from abc import ABC, abstractmethod
from typing import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree

import equinox as eqx


class BaseModel(eqx.Module, ABC):
    """Abstract interface for models used inside the hybrid ODE.

    A model consumes
        - current time
        - state
            - ODE state variables (e.g. S, X, P)
            - internal model state (used for RNNs, `None` for stateless models)
        - control inputs (e.g. D, T)
    and produces `(qs, ratios, new_state)`.
    """

    def zero_state(self) -> PyTree:
        """
        Return a zero-initialized dynamic state for the model.

        By default, just return `None` for stateless models.
        """
        return None

    @abstractmethod
    def __call__(
        self,
        t: float,
        inputs: Float[Array, " input_size"],
        state: PyTree,
    ) -> tuple[Float[Array, " output_size"], PyTree]:
        """
        Run the model. Downstream code can attach task-specific heads as needed.
        """
        raise NotImplementedError


class LSTM(BaseModel):
    """Multi-layer LSTM producing a feature vector from the last hidden state."""

    input_size: int
    lstm_layers: list[eqx.nn.LSTMCell]
    hidden_sizes: list[int] = eqx.field(static=True)

    def __init__(
        self,
        *,
        input_size: int,
        hidden_sizes: list[int],
        key: Array,
    ):
        """
        Initializes the LSTM stack; applies Xavier init to weights and zero to biases.
        """
        if not (
            isinstance(hidden_sizes, list)
            and len(hidden_sizes) > 0
            and all(isinstance(h, int) and h > 0 for h in hidden_sizes)
        ):
            raise ValueError("hidden_sizes must be a non-empty list of integers.")

        self.input_size = input_size
        self.hidden_sizes = hidden_sizes

        # initialize LSTM layers
        self.lstm_layers = []
        current_input_size = self.input_size
        for h_size in hidden_sizes:
            key, creation_key, w_ih_key, w_hh_key = jax.random.split(key, 4)
            layer = eqx.nn.LSTMCell(current_input_size, h_size, key=creation_key)
            # initialize weights/biases
            new_w_ih = jax.nn.initializers.glorot_uniform()(
                w_ih_key, layer.weight_ih.shape
            )
            layer = eqx.tree_at(lambda layer: layer.weight_ih, layer, new_w_ih)
            new_w_hh = jax.nn.initializers.glorot_uniform()(
                w_hh_key, layer.weight_hh.shape
            )
            layer = eqx.tree_at(lambda layer: layer.weight_hh, layer, new_w_hh)
            new_bias = jnp.zeros_like(layer.bias)
            layer = eqx.tree_at(lambda layer: layer.bias, layer, new_bias)
            self.lstm_layers.append(layer)
            current_input_size = h_size

    def zero_state(self) -> PyTree:
        # returns tuples of zeros as (hs, cs)
        hs = tuple(jnp.zeros(h) for h in self.hidden_sizes)
        cs = tuple(jnp.zeros(h) for h in self.hidden_sizes)
        return (hs, cs)

    def __call__(
        self,
        t: float,
        inputs: Float[Array, " input_size"],
        state: tuple[tuple[Array, ...], tuple[Array, ...]],
    ) -> tuple[Float[Array, " output_size"], PyTree]:
        hs, cs = state
        new_hs = []
        new_cs = []
        inputs = jnp.concatenate((jnp.asarray([t]), inputs))
        for i, layer in enumerate(self.lstm_layers):
            h, c = layer(inputs, (hs[i], cs[i]))
            new_hs.append(h)
            new_cs.append(c)
            inputs = h
        output = new_hs[-1].squeeze()
        return output, (tuple(new_hs), tuple(new_cs))


class FFNN(BaseModel):
    """Feed-forward network producing a feature vector.

    Accepts a list of hidden sizes, similar to the LSTM class.
    """

    input_size: int
    hidden_layers: list
    hidden_sizes: list[int] = eqx.field(static=True)
    activation: Callable = eqx.field(static=True)

    def __init__(
        self,
        *,
        input_size: int,
        hidden_sizes: list[int],
        key: Array,
        activation: Callable = jax.nn.silu,
    ):
        if not (
            isinstance(hidden_sizes, list)
            and len(hidden_sizes) > 0
            and all(isinstance(h, int) and h > 0 for h in hidden_sizes)
        ):
            raise ValueError("hidden_sizes must be a non-empty list of integers.")

        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.activation = activation

        # build hidden layers
        self.hidden_layers = []
        current_input_size = self.input_size
        for h_size in hidden_sizes:
            key, creation_key, w_key = jax.random.split(key, 3)
            layer = eqx.nn.Linear(current_input_size, h_size, key=creation_key)
            # initialize weights with glorot uniform and biases to zero
            new_w = jax.nn.initializers.glorot_uniform()(w_key, layer.weight.shape)
            layer = eqx.tree_at(lambda layer: layer.weight, layer, new_w)
            new_b = jnp.zeros_like(layer.bias)
            layer = eqx.tree_at(lambda layer: layer.bias, layer, new_b)
            self.hidden_layers.append(layer)
            current_input_size = h_size

    def __call__(
        self,
        t: float,
        inputs: Float[Array, " input_size"],
        _state: PyTree,
    ) -> tuple[Float[Array, " output_size"], PyTree]:
        x = jnp.concatenate((jnp.asarray([t]), inputs))
        for layer in self.hidden_layers:
            x = layer(x)
            x = self.activation(x)
        features = x.squeeze()
        return features, self.zero_state()
