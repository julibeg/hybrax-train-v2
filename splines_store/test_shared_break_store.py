"""End-to-end tests for SharedBreakPowerBasisStore.

These tests compare against a simple reference implementation that selects
segments by jump times and evaluates original scipy splines via splev.
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.interpolate import splrep, splev  # noqa: E402

from store import (  # noqa: E402
    SharedBreakPowerBasisStore,
    _load_experiments_and_jumps_from_hdf5,
)


class ReferenceJumpSplineStore:
    """Simple reference store using explicit jump times + scipy splev."""

    def __init__(self, experiments, jumps):
        if len(experiments) != len(jumps):
            raise ValueError("experiments and jumps must have the same number of experiments")
        self.experiments = experiments
        self.jumps = jumps

    def evaluate(self, exp_idx, trace_idx, t):
        trace_splines = self.experiments[exp_idx][trace_idx]
        trace_jumps = np.asarray(self.jumps[exp_idx][trace_idx], dtype=float)

        if len(trace_splines) == 1:
            seg_idx = 0
        else:
            # left-continuous at jump time
            seg_idx = int(np.searchsorted(trace_jumps, t, side="left"))
            seg_idx = int(np.clip(seg_idx, 0, len(trace_splines) - 1))

        return float(splev(t, trace_splines[seg_idx]))


def _segment_domain(tck):
    t, _, k = tck
    return float(t[k]), float(t[-k - 1])


def _make_synthetic_experiments_and_jumps():
    rng = np.random.default_rng(7)

    experiments = []
    jumps_all = []

    # two experiments with same trace count (required by shared-break store)
    for exp_idx, n_traces in enumerate([3, 3]):
        exp_traces = []
        exp_jumps = []
        for trace_idx in range(n_traces):
            n_segments = 1 if trace_idx == 0 else 3

            if n_segments == 1:
                t = np.linspace(0.0, 6.0 + exp_idx, 80)
                y = np.sin((1.0 + 0.1 * trace_idx) * t)
                exp_traces.append([splrep(t, y, k=3)])
                exp_jumps.append(np.array([], dtype=float))
                continue

            # exact jump targets
            jump_times = np.array([2.0 + 0.2 * exp_idx, 4.5 + 0.2 * exp_idx])

            segs = []
            left = np.linspace(0.0, jump_times[0] - 0.003, 45)
            mid = np.linspace(jump_times[0] + 0.002, jump_times[1] - 0.002, 40)
            right = np.linspace(jump_times[1] + 0.004, 7.0 + 0.2 * exp_idx, 50)
            grids = [left, mid, right]

            for seg_i, t in enumerate(grids):
                offset = 0.6 * seg_i + 0.2 * trace_idx
                y = offset + np.sin((0.8 + 0.2 * seg_i) * t) + 0.01 * rng.normal(size=t.shape)
                segs.append(splrep(t, y, k=3))

            exp_traces.append(segs)
            exp_jumps.append(jump_times)

        experiments.append(exp_traces)
        jumps_all.append(exp_jumps)

    return experiments, jumps_all


def _assert_store_matches_reference(store, ref_store, experiments, jumps, *, n_random=40, rtol=1e-11, atol=1e-11):
    rng = np.random.default_rng(123)

    for exp_i, exp_traces in enumerate(experiments):
        n_traces = len(exp_traces)

        # random times per trace over full trace domain
        for trace_j, trace_splines in enumerate(exp_traces):
            t_start, _ = _segment_domain(trace_splines[0])
            _, t_end = _segment_domain(trace_splines[-1])
            t_rand = rng.uniform(t_start, t_end, size=n_random)

            for t in t_rand:
                got = float(store.evaluate(exp_i, trace_j, t))
                ref = ref_store.evaluate(exp_i, trace_j, t)
                np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)

        # jump-edge checks: just before, at, just after
        for trace_j, jump_times in enumerate(jumps[exp_i]):
            for jump in np.asarray(jump_times, dtype=float):
                t_before = np.nextafter(jump, -np.inf)
                t_at = jump
                t_after = np.nextafter(jump, np.inf)

                for t in (t_before, t_at, t_after):
                    got = float(store.evaluate(exp_i, trace_j, t))
                    ref = ref_store.evaluate(exp_i, trace_j, t)
                    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)

        # evaluate_all_traces should match evaluate per trace
        t_probe = rng.uniform(0.0, 1.0)
        vals = np.array(store.evaluate_all_traces(exp_i, float(t_probe)))
        for trace_j in range(n_traces):
            single = float(store.evaluate(exp_i, trace_j, float(t_probe)))
            np.testing.assert_allclose(vals[trace_j], single, rtol=rtol, atol=atol)


def test_shared_break_store_matches_reference_synthetic():
    experiments, jumps = _make_synthetic_experiments_and_jumps()

    ref = ReferenceJumpSplineStore(experiments, jumps)
    store = SharedBreakPowerBasisStore.from_segments_and_jumps(
        experiments,
        jumps,
        snap_jumps=True,
    )

    _assert_store_matches_reference(store, ref, experiments, jumps)


@pytest.mark.parametrize("sample_experiments", [2])
def test_shared_break_store_matches_reference_hdf5(sample_experiments):
    h5_path = Path(__file__).with_name("processed-v1.h5")
    if not h5_path.exists():
        pytest.skip("processed-v1.h5 not present")

    experiments, jumps, _, _ = _load_experiments_and_jumps_from_hdf5(str(h5_path))
    experiments = experiments[:sample_experiments]
    jumps = jumps[:sample_experiments]

    ref = ReferenceJumpSplineStore(experiments, jumps)
    store = SharedBreakPowerBasisStore.from_segments_and_jumps(
        experiments,
        jumps,
        snap_jumps=True,
    )

    _assert_store_matches_reference(
        store,
        ref,
        experiments,
        jumps,
        n_random=20,
        rtol=3e-10,
        atol=3e-10,
    )


def test_shared_break_store_hdf5_factory_smoke():
    h5_path = Path(__file__).with_name("processed-v1.h5")
    if not h5_path.exists():
        pytest.skip("processed-v1.h5 not present")

    store = SharedBreakPowerBasisStore.from_hdf5(str(h5_path))
    assert store.n_experiments > 0
    assert store.n_traces_total > 0


def test_shared_break_store_requires_uniform_trace_count():
    t = np.linspace(0.0, 1.0, 40)
    tck = splrep(t, np.sin(t), k=3)

    experiments = [
        [[tck], [tck]],  # 2 traces
        [[tck]],         # 1 trace
    ]
    jumps = [
        [np.array([], dtype=float), np.array([], dtype=float)],
        [np.array([], dtype=float)],
    ]

    with pytest.raises(ValueError, match="same number of traces"):
        SharedBreakPowerBasisStore.from_segments_and_jumps(
            experiments,
            jumps,
            snap_jumps=True,
        )
