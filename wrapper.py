from __future__ import annotations
import functools

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PyTree

import diffrax as dfx
import equinox as eqx

import data_utils as du
from custom import PreProcessor, PostProcessor, Model, RHS, PerProcessArgs


class HybridWrapper(eqx.Module):
    """
    Takes a model and wraps the model-agnostic ODE right-hand side; provides initial
    state handling and ODE solving.
    """

    model: Model
    initial_model_state: PyTree
    preprocessor: PreProcessor
    postprocessor: PostProcessor
    rhs: RHS
    all_ctrl_interps: du.AllCtrlLinearInterp
    per_process_args: PerProcessArgs
    train_initial_states: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        preprocessor: PreProcessor,
        model: Model,
        postprocessor: PostProcessor,
        ode_rhs: RHS,
        all_ctrl_interps: du.AllCtrlLinearInterp,
        per_process_args: PerProcessArgs,
        train_initial_states: bool,
    ):
        self.preprocessor = preprocessor
        self.model = model
        self.postprocessor = postprocessor
        self.rhs = ode_rhs
        self.all_ctrl_interps = all_ctrl_interps
        self.per_process_args = per_process_args
        # some models (e.g. RNNs) have a state we need to track
        self.train_initial_states = train_initial_states
        self.initial_model_state = model.zero_state()

    def partition(self) -> tuple[HybridWrapper, HybridWrapper]:
        """
        Return a partition of `self` with only the model params and (optionally) the
        initial model state as non-`None` leafs in the first piece.
        """
        # create a `PyTree` like `self` with all leafs set to `False`
        mask = jax.tree.map(lambda _: False, self)

        # set the model to `True`
        mask = eqx.tree_at(lambda tree: tree.model, mask, True)

        # set the initial model state to `True` if trainable
        if self.train_initial_states:
            mask = eqx.tree_at(lambda tree: tree.initial_model_state, mask, True)

        return eqx.partition(self, mask)

    def __call__(
        self,
        *,
        ts: Float[Array, " n_points"],
        y0: Float[Array, " n_state_vars"],
        exp_index: Int[Array, ""],
        save_all: bool = False,
        **kwargs,
    ):
        """Run the ODE solver with the configured predictor and RHS."""
        initial_model_state = (
            # use the existing state if we are meant to learn it; otherwise use zero
            # state for each call
            self.initial_model_state
            if self.train_initial_states
            else self.model.zero_state()
            # TODO: find a better way to handle this (e.g. by adding a abstract method
            # that gives the structure tree of trainable parameters)
        )
        y0 = (jnp.asarray(y0), initial_model_state)

        # select the controls and other args for this process
        controls = self.all_ctrl_interps.get_controls(exp_index)
        jump_ts = self.all_ctrl_interps.get_jump_ts(exp_index)
        args = self.per_process_args[exp_index]

        solution = dfx.diffeqsolve(
            dfx.ODETerm(self._step),
            dfx.Tsit5(),
            t0=ts[0],
            t1=ts[-1],
            dt0=None,
            y0=y0,
            args=(controls, args),
            stepsize_controller=dfx.ClipStepSizeController(
                dfx.PIDController(rtol=1e-3, atol=1e-6),
                jump_ts=jump_ts,
            ),
            saveat=(
                dfx.SaveAt(
                    ts=ts,
                    fn=functools.partial(
                        self._step,
                        # `_step(save=True)` returns early for saving state vars,
                        # controls, etc.; we can also save only the state vars (e.g.
                        # during training)
                        save=True,
                        save_state_vars_only=not save_all,
                    ),
                )
            ),
            **kwargs,
        )
        # TODO: we rather should run it with `throw=False` and check the result object
        return solution

    def _step(
        self,
        t: float,
        y: tuple[Float[Array, " state_vars_size"], PyTree],
        args: tuple[du.CtrlLinearInterp, Array],
        save: bool = False,
        save_state_vars_only: bool = False,
    ):
        """ODE vector field function passed to `diffeqsolve`."""
        # unpack y
        state_vars, model_state = y

        if save_state_vars_only:
            return jnp.atleast_1d(state_vars)

        # unpack args
        controls, args = args

        # interpolate the control variables
        control_vals = controls.evaluate(t)

        # get the ODE params: pre-process the inputs, run the model, and post-process
        # the predictions
        inputs = self.preprocessor(t, state_vars, control_vals, args)
        ode_params, new_model_state = self.model(t, inputs, model_state)
        ode_params = self.postprocessor(ode_params)

        if save:
            # don't run the full step; just return the variables for saving
            return (
                jnp.atleast_1d(state_vars),
                jnp.atleast_1d(control_vals),
                jnp.atleast_1d(ode_params),
            )

        dstate_vars_dt = self.rhs(t, state_vars, control_vals, args, ode_params)

        # the dynamic state's derivative is the step change
        dmodel_state_dt = jax.tree.map(
            lambda new, old: new - old, new_model_state, model_state
        )

        return dstate_vars_dt, dmodel_state_dt
