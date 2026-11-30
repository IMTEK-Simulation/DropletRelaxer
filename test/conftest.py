"""Shared helpers for the test suite.

Fast tests (everything not marked `slow`; run by plain `pytest`) check single
formulas against independent references (analytic values, finite differences,
brute-force integrals). Slow tests (marker `slow`) run real relaxations and
compare equilibria and forces with analytic geometry / numerical energy
derivatives. Run them with `pytest -m slow`, everything with `pytest -m ""`,
or a single slow test by naming its node id.
"""
from pathlib import Path

import numpy as np
import pytest


def _requested_node_ids(config):
    """(path, name) for every `path::name` argument on the command line, with
    `path` resolved against the directory pytest was started from."""
    out = []
    for a in config.args:
        path, sep, name = str(a).partition("::")
        if sep:
            out.append(((config.invocation_params.dir / path).resolve(), name))
    return out


def _mark_expression_given(config):
    return any(a == "-m" or (a.startswith("-m") and not a.startswith("--"))
               for a in config.invocation_params.args)


def pytest_collection_modifyitems(config, items):
    """Slow tests run only on request: with any -m expression (`-m slow`, or
    `-m ""` for everything), or when the test is named by its node id."""
    if _mark_expression_given(config):
        return
    requested = _requested_node_ids(config)
    keep, drop = [], []
    for it in items:
        name = it.nodeid.split("::", 1)[1]
        named = any(Path(it.path).resolve() == p and (name == n or name.startswith(n + "[")
                                                       or name.startswith(n + "::"))
                    for p, n in requested)
        (drop if "slow" in it.keywords and not named else keep).append(it)
    if drop:
        config.hook.pytest_deselected(items=drop)
        items[:] = keep


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture(params=["native", "numba"])
def backend(request, monkeypatch):
    """Runs the test once with the NumPy/SciPy kernels and once with Numba
    (skipped without Numba)."""
    from DropletRelaxer import _fast
    if request.param == "numba" and not _fast.numba_available():
        pytest.skip("requires Numba")
    monkeypatch.setattr(_fast, "_native_requested", request.param == "native")
    return request.param
