"""Convenience launcher for the Chat-to-Simulation Copilot web app.

Usage:
  .venv/bin/python scripts/run_copilot.py --port 8080
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.web.server import main

if __name__ == "__main__":
    main()
