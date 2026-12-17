#!/usr/bin/env python3
"""Verify all six publication matrices with the T=126 reconstruction."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name('reconstruct_base_window.py')),run_name='__main__')
