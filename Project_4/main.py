"""Run Project 4 from its checkout without installation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from project4.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
