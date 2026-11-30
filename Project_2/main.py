"""Run the local Project2 source package without requiring an editable install."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from Project2.cli import main

if __name__ == '__main__':
    raise SystemExit(main())
