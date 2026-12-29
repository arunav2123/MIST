from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "tests" / "data" / "G3V08L3Fi_compare.h5"


@pytest.fixture(scope="session")
def bench():
    if not BENCH.exists():
        pytest.skip("SPEC G3V08L3Fi benchmark not present (tests/data)")
    import mist as mx

    return mx.load_equilibrium(str(BENCH))
