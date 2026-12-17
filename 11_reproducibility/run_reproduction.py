#!/usr/bin/env python3
"""Compatibility entry point: delegates to quick_replay.py."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).with_name('quick_replay.py')),run_name='__main__')
