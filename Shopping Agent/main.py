"""
Top-level convenience wrapper — delegates to shopping_agent/main.py.

Lets you run:
  python main.py query --query "..."
  python main.py api
  python main.py dashboard

from the project root without worrying about Python path.
"""
import runpy
import sys
from pathlib import Path

# Ensure the project root (this file's directory) is first on sys.path
_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Delegate fully to the package entry point
runpy.run_module("shopping_agent.main", run_name="__main__", alter_sys=True)
