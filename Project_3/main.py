"""Run Project 3 without installing the local package."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from project3.cli import main
if __name__=='__main__': raise SystemExit(main())
