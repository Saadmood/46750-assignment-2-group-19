"""Reproduce the Q1 report with one command: python run_q1.py."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    src=Path(__file__).resolve().parent/"src"
    sys.path.insert(0,str(src))
    runpy.run_path(str(src/"q1_figures.py"),run_name="__main__")
