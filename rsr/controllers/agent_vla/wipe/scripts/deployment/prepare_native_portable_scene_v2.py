#!/usr/bin/env python3
"""Prepare a native Isaac rollout bundle from the room-scene portable v2 contract."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_legacy_path = Path(__file__).with_name("prepare_native_portable_scene.py")
_spec = importlib.util.spec_from_file_location("_portable_scene_converter_v2", _legacy_path)
_converter = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_converter)
_converter.EXPECTED_SCHEMA = _converter.ROOM_SCHEMA


if __name__ == "__main__":
    _converter.main()
