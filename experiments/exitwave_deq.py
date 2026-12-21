"""Compatibility shim: the research scripts in this folder import `exitwave_deq`; the code lives in exitwave/core.py."""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from exitwave.core import *  # noqa: F401,F403
