"""The fast paths give the same numbers as the plain ones: runtime mode number and wall position,
one toroidal point for axisymmetric equilibria, and the structured radial solve. The compilation cache
is private to the user."""
import os
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mist as mx
from mist import cache
from mist import operator as op_mod
from mist.io import EquilibriumData
from mist.operator import wall_blocks
from tests import cylinder as cyl
from tests.test_cylinder import FREE_RADII, FREE_REGIONS, NFP, R0

RES = mx.Resolution(n0=50, m_range=(2, 4), j_range=(-1, 1), steps=8, grid=32)


def _free():
    return cyl.torus_equilibrium(FREE_RADII, FREE_REGIONS, R0, NFP, free=True)


def test_mode_number_and_wall_do_not_recompile_and_can_be_mapped():
    eq = _free()
    ref = mx.assemble(eq, RES)
    programs = op_mod._assemble_jit._cache_size()
    wall_programs = None
    for n0, wall in ((51, 1.0), (53, 0.4), (50, 0.7)):
        res = replace(RES, n0=n0, wall=wall)
        a = mx.assemble(eq, res)
        b = mx.assemble(eq, RES, n0=n0, wall=wall)  # the same values given as numbers
        np.testing.assert_array_equal(np.asarray(a.H), np.asarray(b.H))
        np.testing.assert_array_equal(np.asarray(b.mn), res.labels(eq.nfp))
        if wall < 1:
            wb = wall_blocks(eq, res)
            wc = wall_blocks(eq, RES, n0=n0, wall=wall)
            np.testing.assert_array_equal(np.asarray(wb.H_ww), np.asarray(wc.H_ww))
            wall_programs = wall_programs or op_mod._wall_blocks_jit._cache_size()
            assert op_mod._wall_blocks_jit._cache_size() == wall_programs
    assert op_mod._assemble_jit._cache_size() == programs
    assert not np.allclose(np.asarray(a.H), np.asarray(ref.H))

    # mapped over both: every case equals its own calculation
    n0s, walls = jnp.asarray([50.0, 51.0, 53.0]), jnp.asarray([1.0, 0.4, 0.7])
    batch = jax.vmap(lambda n, w: mx.assemble(eq, RES, n0=n, wall=w)[:2])(n0s, walls)
    for k in range(3):
        one = mx.assemble(eq, replace(RES, n0=int(n0s[k]), wall=float(walls[k])))
        np.testing.assert_allclose(np.asarray(batch[0][k]), np.asarray(one.H), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(np.asarray(batch[1][k]), np.asarray(one.M), rtol=1e-10, atol=1e-12)


def test_one_toroidal_point_is_exact_for_an_axisymmetric_equilibrium(monkeypatch):
    eq = _free()
    assert eq.axisymmetric
    res = replace(RES, wall=0.6, steps=7)  # a resolution no other test compiles
    fast = mx.assemble(eq, res)
    fast_wall = wall_blocks(eq, res)
    monkeypatch.setattr(EquilibriumData, "axisymmetric", property(lambda self: False))
    jax.clear_caches()
    try:
        full = mx.assemble(eq, res)
        full_wall = wall_blocks(eq, res)
    finally:
        monkeypatch.undo()
        jax.clear_caches()
    scale = np.abs(np.asarray(full.H)).max()
    for a, b in ((fast.H, full.H), (fast.M, full.M), (fast.H_curv, full.H_curv)):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-11 * scale)
    for a, b in zip(fast_wall, full_wall):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=0, atol=1e-11 * np.abs(np.asarray(b)).max())


def test_structured_radial_solve_matches_the_dense_solve():
    rng = np.random.default_rng(0)
    for K, nb in ((2, 3), (6, 4), (8, 2), (12, 5)):  # segment counts K - 1: one, odd, and with a carried interval
        s = 2 * nb
        nodes = jnp.asarray(np.sort(rng.uniform(0, 1, K)))
        A_nodes = jnp.asarray(rng.normal(size=(K, s, s)) + 1j * rng.normal(size=(K, s, s)))
        A_mid = jnp.asarray(rng.normal(size=(K - 1, s, s)) + 1j * rng.normal(size=(K - 1, s, s)))
        first = jnp.asarray(rng.normal(size=(nb, 3)) + 0j)
        last = jnp.asarray(rng.normal(size=(nb, 3)) + 0j)
        dense = op_mod._collocation_states(A_nodes, A_mid, nodes, first, last)
        y0, y1 = op_mod._collocation_solve(A_nodes, A_mid, nodes, first, last)
        np.testing.assert_allclose(np.asarray(y0), np.asarray(dense[0]), rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(np.asarray(y1), np.asarray(dense[-1]), rtol=1e-9, atol=1e-10)


def test_compilation_cache_directory_is_private(tmp_path):
    before = (jax.config.jax_compilation_cache_dir, cache._state["dir"])
    try:
        d = cache.enable(tmp_path / "jax")
        assert d == tmp_path / "jax" and cache.directory() == d
        assert jax.config.jax_compilation_cache_dir == str(d)
        assert (d.stat().st_mode & 0o777) == 0o700
        (d / "entry").write_bytes(b"x" * 10)
        assert cache.usage() == (1, 10) and cache.clear() == 1 and cache.usage() == (0, 0)
        shared = tmp_path / "shared"
        shared.mkdir()
        os.chmod(shared, 0o777)
        with pytest.warns(UserWarning, match="not private"):
            assert cache.enable(shared) is None
        assert cache.directory() == d  # the refused directory is not used
    finally:
        jax.config.update("jax_compilation_cache_dir", before[0])
        cache._state["dir"] = before[1]
