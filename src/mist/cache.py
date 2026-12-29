"""Persistent compilation cache: compiled programs are kept on disk between runs.

The first call of ``assemble`` or of the eigen-solver for a new resolution compiles for several seconds,
far longer than the calculation itself. With the cache, a later process that asks for the same program
(same resolution and equilibrium layout, same JAX version and device type) loads it from disk instead.
Tracing the Python code is not cached, so a first call never becomes as cheap as a repeat call.

The cache is switched on when ``mist`` is imported:

    MIST_CACHE=0            do not touch the JAX cache settings
    MIST_CACHE_DIR=PATH     directory (default: $XDG_CACHE_HOME/mist/jax or ~/.cache/mist/jax)
    JAX_COMPILATION_CACHE_DIR set by the user is respected and left alone.

A cache directory is trusted: JAX executes the programs it finds there. MIST therefore creates it
private to the user (mode 700) and refuses a directory that belongs to someone else or that others can
write to. There is no eviction; ``mist cache --clear`` (or ``clear()``) empties it.
"""
from __future__ import annotations

import os
import stat
import warnings
from pathlib import Path

import jax

_OFF = {"0", "off", "false", "no"}
_state = {"dir": None}


def default_dir() -> Path:
    if os.environ.get("MIST_CACHE_DIR"):
        return Path(os.environ["MIST_CACHE_DIR"]).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "mist" / "jax"


def _private(path: Path) -> bool:
    st = path.stat()
    return st.st_uid == os.getuid() and not st.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


def enable(path=None, min_compile_secs: float = 0.0, xla_caches: str = "none") -> Path | None:
    """Keep compiled programs in ``path`` (default ``default_dir()``). Returns the directory, or None
    if it cannot be used (not creatable, or not private to the user); a warning says why.

    min_compile_secs: programs that compile faster than this are not stored. xla_caches: the extra
    caches of the XLA compiler kept beside the programs ("none", "all", or one of the names JAX
    documents for ``jax_persistent_cache_enable_xla_caches``). Call before the first
    compilation of the process: JAX fixes its cache on first use (``jax.config`` is global).
    """
    path = Path(path).expanduser() if path else default_dir()
    try:
        path.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not _private(path):
            warnings.warn(f"compilation cache {path} is not private to this user (owner or write "
                          "permission of group/others); not used", stacklevel=2)
            return None
        jax.config.update("jax_compilation_cache_dir", str(path))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_secs))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_enable_xla_caches", xla_caches)
    except (OSError, AttributeError) as err:  # read-only home, or a JAX without these options
        warnings.warn(f"compilation cache not enabled: {err}", stacklevel=2)
        return None
    _state["dir"] = path
    return path


def directory() -> Path | None:
    """The cache directory in use (set by MIST or by JAX_COMPILATION_CACHE_DIR), or None."""
    if _state["dir"] is not None:
        return _state["dir"]
    d = jax.config.jax_compilation_cache_dir
    return Path(d) if d else None


def usage() -> tuple[int, int]:
    """(number of files, bytes) in the cache directory."""
    d = directory()
    if d is None or not d.is_dir():
        return 0, 0
    files = [f for f in d.rglob("*") if f.is_file()]
    return len(files), sum(f.stat().st_size for f in files)


def clear() -> int:
    """Delete the stored programs of the directory in use. Returns the number of files removed."""
    d = directory()
    if d is None or not d.is_dir():
        return 0
    count = 0
    for f in sorted(d.rglob("*"), reverse=True):  # entries, and the subdirectories of the XLA caches
        if f.is_symlink() or f.is_file():
            f.unlink()
            count += 1
        elif f.is_dir():
            f.rmdir()
    return count


def _auto():
    """On import: enable the default cache unless switched off or already configured by the user."""
    if os.environ.get("MIST_CACHE", "1").strip().lower() in _OFF:
        return
    if os.environ.get("JAX_COMPILATION_CACHE_DIR") and not os.environ.get("MIST_CACHE_DIR"):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an unusable default directory is not an error on import
        enable()
