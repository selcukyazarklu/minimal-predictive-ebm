# Makes `python -m pytest tests` work from an extracted, uninstalled checkout (pytest inserts this
# file's directory into sys.path), also when the interpreter runs in safe-path mode.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
