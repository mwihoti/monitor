"""Build the fast OpenVINO models used by the live system. Run once, and again after
editing vocabulary.py:

  .venv/bin/python export_models.py

The first run downloads the YOLOE weights and a text encoder (about 280 MB) into models/build.
The live system never needs that folder, so it can be deleted afterwards.
"""
import os
import pathlib
import shutil

import vocabulary

ROOT = pathlib.Path(__file__).resolve().parent
MODELS = ROOT / "models"
SIZE = (384, 640)   # height, width: matches the camera's 16:9 picture


