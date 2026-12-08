"""Copy package code into a working folder without deleting anything already there.

Checkpoints, stage state and outputs live in the same folder; a rerun must not remove them.
"""
import shutil
from pathlib import Path


def sync_package(src, dst):
    src, dst = Path(src), Path(dst)
    if not (src / "takween_graph_v5.py").exists():
        raise FileNotFoundError(f"{src} is not the V5 package")
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    return dst
