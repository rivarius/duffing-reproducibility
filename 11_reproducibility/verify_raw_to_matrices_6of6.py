#!/usr/bin/env python3
"""Verify the homogeneous publication fields against original spectra and TRACE."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parents[1]/'04_matrix_builder/reconstruct_base_window.py'),run_name='__main__')
