#!/usr/bin/env python3
"""Compatibility entry point for native compiled-MJCF USD authoring.

Use convert_arx_scene_to_isaacsim.py for the complete conversion workflow.
"""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name('author_arx_physics_scene.py')),run_name='__main__')
