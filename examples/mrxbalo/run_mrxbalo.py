"""MRxBalo run:  python examples/mrxbalo/run_mrxbalo.py in_mrxbalo.<ext>

Same as ``python -m mist.cli mrxbalo in_mrxbalo.<ext>``; mrxbalo_grate.<ext> is written next to the input file.
"""
import sys
from pathlib import Path

from mist import mrxbalo

for name in sys.argv[1:]:
    path = Path(name)
    if not path.exists():
        path = Path(__file__).resolve().parent / name
    mrxbalo.run(path, outdir=path.resolve().parent)
