"""Implicit-function-theorem equilibrium tangent (needs SPECTRE and a converged NCSX run)."""
import numpy as np
import pytest

from tests.conftest import ROOT

RUN = ROOT / "examples" / "ncsx_finite_beta" / "runs" / "p1.00"
pytestmark = [pytest.mark.slow, pytest.mark.spectre]


@pytest.fixture(scope="module")
def family(tmp_path_factory):
    pytest.importorskip("spectre")
    if not (RUN / "ncsx_p1.00_opt.toml").exists():
        pytest.skip("NCSX p=1.00 SPECTRE run not present (examples/ncsx_finite_beta)")
    from mist import implicit

    return implicit.Family(RUN / "ncsx_p1.00_opt.toml", workdir=tmp_path_factory.mktemp("spectre"))


def test_live_state_matches_spectre_output(family):
    import mist as mx

    ref = mx.load_equilibrium(str(RUN / "ncsx_p1.00_opt.h5"))
    eq = family.base.eq
    assert eq.m == ref.m and eq.n == ref.n
    np.testing.assert_allclose(np.asarray(eq.rz), np.asarray(ref.rz), atol=1e-12)
    np.testing.assert_allclose(np.asarray(eq.bc), np.asarray(ref.bc), atol=1e-8)
    np.testing.assert_allclose(np.asarray(eq.mu), np.asarray(ref.mu), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(eq.pressure), np.asarray(ref.pressure), rtol=1e-14)


def test_tangent_exact_vs_continuation(family):
    """IFT tangent vs central difference of the corrector-converged family (refined base)."""
    from mist import implicit, sensitivity

    family.refine(max_iter=4)
    T = family.tangent()
    family.base.tangent = T
    assert T.fd_error < 1e-5  # field-solve derivative (Richardson) is accurate
    assert T.linear_residual < 1e-2  # least-squares consistency, ~ |F| / |dF/dp|
    np.testing.assert_allclose(np.asarray(T.eq.pressure), family.profile, rtol=1e-14)
    d = 0.02
    sp, sm = (family.solve(family.base.pscale + s, max_iter=6) for s in (d, -d))
    fd = sensitivity.tangent_from_equilibria(sp.eq, sm.eq, d)
    dn, dn_fd = (implicit.normal_displacement(family.base.eq, t.rz) for t in (T.eq, fd))
    assert np.linalg.norm(dn - dn_fd) < 0.05 * np.linalg.norm(dn_fd)
