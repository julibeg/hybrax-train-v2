from abc import ABC, abstractmethod

from jaxtyping import Array, Float, PyTree
import equinox as eqx

from config import Config
from parse_data import ParsedData


class Component(eqx.Module, ABC):
    """
    Abstract base class for all components of the hybrid ODE model. Enforces `__call__`
    and provides default `__init__` that takes `config` and `parsed_data`.

    For the signatures of `__call__`, see the respective subclasses.
    """

    def __init__(
        self, config: Config | None = None, parsed_data: ParsedData | None = None
    ):
        pass

    @abstractmethod
    def __call__(self, *args, **kwargs):
        raise NotImplementedError


class PreProcessor(Component):
    """
    Handles input preprocessing (e.g. feature scaling) and parameter postprocessing
    (enforcing positivity, etc.).

    Accepts time, state vars, controls, and arguments, as inputs.
    """

    @abstractmethod
    def __call__(
        self,
        t: float,
        state_vars: Float[Array, " state_vars_size"],
        controls: Float[Array, " controls_size"],
        args: PyTree,
    ) -> Float[Array, " inputs_size"]:
        raise NotImplementedError


class Model(Component):
    """
    Abstract interface for models used inside the hybrid ODE for parameter prediction.
    """

    @abstractmethod
    def __call__(
        self, t: float, inputs: Float[Array, " input_size"], model_state: PyTree
    ) -> PyTree:
        raise NotImplementedError


class PostProcessor(Component):
    """
    Postprocessing of predicted ODE parameters before passing to the RHS (e.g. enforcing
    positivity, etc.).
    """

    @abstractmethod
    def __call__(self, params: PyTree) -> PyTree:
        raise NotImplementedError


class RHS(Component):
    """
    Right-hand side of the system of ODEs.
    """

    @abstractmethod
    def __call__(
        self,
        t: float,
        state_vars: Float[Array, " state_vars_size"],
        control_vals: Float[Array, " controls_size"],
        args: PyTree,
        params: tuple[float, Float[Array, " output_size"], PyTree],
    ) -> tuple[Float[Array, " output_size"], PyTree]:
        raise NotImplementedError


class PerProcessArgs(eqx.Module, ABC):
    """Process-specific arguments."""

    def __init__(
        self, config: Config | None = None, parsed_data: ParsedData | None = None
    ):
        pass

    @abstractmethod
    def __getitem__(self, proc_idx: int) -> PyTree:
        raise NotImplementedError
