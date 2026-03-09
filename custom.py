import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree
import pytest

import data_utils as du
from config import Config
from parse_data import ParsedData
import models
import templates

MODEL_INPUT_SIZE = 5  # t, S, X, P, T
N_STATE_VARS = 3  # S, X, P
N_CONTROLS = 3  # D, Cf_norm, T
N_RATIOS = 3  # growth, product, maintenance
N_ODE_PARAMS = N_RATIOS + 1  # qs and ratios


class Model(eqx.Module):
    """
    Wraps a backbone model and uses its outputs to predict `qs` and `ratios` in two
    linear heads.
    """

    model: models.BaseModel
    linear_for_qs: eqx.nn.Linear
    linear_for_ratios: eqx.nn.Linear

    def __init__(
        self,
        config: Config,
        parsed_data: ParsedData | None = None,
        key: Array | None = None,
    ):
        # initialize backbone model
        model_type = config.custom["model_type"]
        input_size = MODEL_INPUT_SIZE
        hidden_sizes = config.custom["hidden_sizes"]
        if model_type == "LSTM":
            self.model = models.LSTM(
                input_size=input_size,
                hidden_sizes=hidden_sizes,
                key=key,
            )
        elif model_type == "FFNN":
            self.model = models.FFNN(
                input_size=input_size,
                hidden_sizes=hidden_sizes,
                key=key,
            )
        else:
            raise ValueError(f"Invalid model type: {model_type}")
        # add heads for qs and ratios
        qs_key, ratio_key = jax.random.split(key)
        self.linear_for_qs = eqx.nn.Linear(hidden_sizes[-1], 1, key=qs_key)
        self.linear_for_ratios = eqx.nn.Linear(
            hidden_sizes[-1], N_RATIOS, key=ratio_key
        )
        # init biases (1.0 for qs, 0.0 for ratios)
        new_qs_bias = jnp.ones_like(self.linear_for_qs.bias)
        self.linear_for_qs = eqx.tree_at(
            lambda layer: layer.bias, self.linear_for_qs, new_qs_bias
        )
        new_ratios_bias = jnp.zeros_like(self.linear_for_ratios.bias)
        self.linear_for_ratios = eqx.tree_at(
            lambda layer: layer.bias, self.linear_for_ratios, new_ratios_bias
        )

    def zero_state(self) -> PyTree:
        return self.model.zero_state()

    def __call__(
        self,
        t: float,
        inputs: Float[Array, " input_size"],
        model_state: PyTree,
    ) -> tuple[Float[Array, " N_ODE_PARAMS"], PyTree]:
        features, new_state = self.model(t, inputs, model_state)
        qs = self.linear_for_qs(features)
        ratios = self.linear_for_ratios(features)
        ode_params = jnp.concatenate([qs, ratios])
        return ode_params, new_state


class PreProcessor(templates.PreProcessor):
    scaler: du.Scaler

    def __init__(self, config: Config, parsed_data: ParsedData | None = None):
        scale_inputs = config.training.scale_inputs
        if scale_inputs == "none":
            self.scaler = du.NoOpScaler()
            return
        if parsed_data is None:
            raise ValueError("`parsed_data` is required for scaling.")
        # get the means and stds of the non-validation processes
        validation_process = parsed_data.processes[config.fold.validation_index]
        offline = parsed_data.offline.query(f"process != '{validation_process}'")
        online = parsed_data.online.query(f"process != '{validation_process}'")
        # TODO: maybe it's easier if we just put process indices into the
        # `parsed_data` dfs (offline and online)
        means = jnp.array([*offline[["S", "X", "P"]].mean(), online["T"].mean()])
        if scale_inputs == "standard":
            stds = jnp.array([*offline[["S", "X", "P"]].std(), online["T"].std()])
        elif scale_inputs == "mean_only":
            # only mean-center and don't scale
            stds = jnp.ones_like(means)
        else:
            # this shouldn't happen since the config is validated, but can't hurt to
            # check
            raise ValueError(f"Invalid scale_inputs: '{scale_inputs}'")
        self.scaler = du.StandardScaler(means, stds)

    def __call__(
        self,
        _t: float,
        state_vars: Float[Array, " state_vars_size"],
        controls: Float[Array, " controls_size"],
        args: PyTree,
    ) -> Float[Array, " inputs_size"]:
        # unpack
        S, X, P = state_vars
        _D, _Cf_norm, T = controls

        # combine and scale inputs
        scaled_inputs = self.scaler(jnp.array([S, X, P, T]))
        return scaled_inputs


class PostProcessor(templates.PostProcessor):
    ratios_softmax_temp: float

    def __init__(self, config: Config, parsed_data: ParsedData | None = None):
        self.ratios_softmax_temp = config.custom["ratios_softmax_temp"]

    def __call__(
        self, params: Float[Array, " N_ODE_PARAMS"]
    ) -> Float[Array, " N_ODE_PARAMS"]:
        # use `:1` instead of `0` here to preserve 1d shape needed for `jnp.concatenate`
        qs = params[:1]
        ratio_logits = params[1:]
        # qs should be positive and ratios should sum to 1
        qs = jax.nn.softplus(qs)
        ratios = jax.nn.softmax(ratio_logits / self.ratios_softmax_temp)
        ode_params = jnp.concatenate([qs, ratios])
        return ode_params


class RHS(templates.RHS):
    def __call__(
        self,
        _t: float,
        state_vars: Float[Array, " state_vars_size"],
        control_vals: Float[Array, " controls_size"],
        args: PyTree,
        params: Float[Array, " N_ODE_PARAMS"],
    ) -> Float[Array, " N_STATE_VARS"]:
        # unpack
        S, X, P = state_vars
        D, Cf_norm, _T = control_vals
        qs = params[0]
        ratios = params[1:]
        Y_XS, Y_PS, _G_CF = args

        # substrate uptake is split into biomass growth, product formation, and
        # maintenance
        substrate_uptake = jnp.minimum(qs * X, Cf_norm)

        # everything is in mass concentrations (g/kg)
        dS_dt = Cf_norm - substrate_uptake
        dX_dt = ratios[0] * substrate_uptake * Y_XS
        dP_dt = ratios[1] * substrate_uptake * Y_PS

        # take dilution into account
        dS_dt -= D * S
        dX_dt -= D * X
        dP_dt -= D * P

        return jnp.array([dS_dt, dX_dt, dP_dt])


class PerProcessArgs(templates.PerProcessArgs):
    yields: Float[Array, " 2"]
    g_cf: Float[Array, " n_exp"]

    def __init__(self, config: Config, parsed_data: ParsedData | None = None):
        self.yields = jnp.array([config.custom["Y_XS"], config.custom["Y_PS"]])
        g_cf_map = config.custom["g_cf_per_exp"]
        self.g_cf = jnp.array([g_cf_map[proc] for proc in parsed_data.processes])

    def __getitem__(self, proc_idx: int) -> Float[Array, " 3"]:
        return jnp.append(self.yields, self.g_cf[proc_idx])


@pytest.fixture(scope="session", params=["LSTM", "FFNN"])
def custom_config(request):
    model_type = request.param
    custom = {
        "model_type": model_type,
        "hidden_sizes": [4, 4],
        "ratios_softmax_temp": 1.0,
        "Y_XS": 0.5,
        "Y_PS": 0.5,
        "g_cf_per_exp": {},
    }
    return custom
