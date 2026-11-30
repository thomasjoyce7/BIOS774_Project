"""Run from project root with python -m src --path input.csv."""
import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from .agent import run_agent
from .planning import ANALYSIS_OBJECTIVES


def main():
    if sys.argv[1:2] == ["render"]:
        parser = argparse.ArgumentParser(description="Render an existing Markdown report without running analysis")
        parser.add_argument("--input", required=True, type=Path)
        parser.add_argument("--format", choices=["pdf"], required=True)
        args = parser.parse_args(sys.argv[2:])
        try:
            from .pdf_reporting import render_pdf
            destination = render_pdf(args.input)
        except Exception as error:
            parser.exit(1, f"PDF rendering failed: {error}\n")
        print(f"PDF report: {destination}")
        return
    load_dotenv(Path.cwd() / ".env", override=False)
    parser = argparse.ArgumentParser(description="Automated exploratory dimension reduction")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", choices=["bloodmnist"])
    inputs.add_argument("--path", help="Previously unseen CSV, NPY, NPZ, or H5AD")
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    parser.add_argument("--label-column")
    parser.add_argument("--cell-type-annotations", help="Supply visualization-only annotations for an H5AD input")
    parser.add_argument("--output-dir", default="outputs/runs")
    parser.add_argument("--planner", choices=["auto", "offline"], default="auto")
    parser.add_argument("--analysis-objective", choices=ANALYSIS_OBJECTIVES, default="auto",
                        help="Preference for LLM planning; offline/fallback policy is unchanged")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL", "gpt-5.6-sol"))
    parser.add_argument("--seed", type=int, default=774)
    parser.add_argument("--max-nonlinear-samples", type=int, default=3000)
    parser.add_argument("--memory-limit-mb", type=int, default=1024)
    parser.add_argument("--report-name", default="report")
    parser.add_argument("--pdf", action="store_true", help="Also render the completed Markdown report as PDF")
    parser.add_argument("--review", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-revisions", type=int, choices=[0, 1, 2], default=1)
    parser.add_argument("--reviewer-model", default=os.environ.get("OPENAI_REVIEWER_MODEL"))
    parser.add_argument("--component-strategy", choices=["fixed", "variance_target", "elbow"])
    parser.add_argument("--variance-target", type=float)
    parser.add_argument("--component-cap", type=int)
    parser.add_argument("--stability-runs", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    try:
        directory = run_agent(**vars(args))
    except (ValueError, TypeError, OSError, ImportError) as error:
        parser.exit(1, f"Analysis failed: {error}\n")
    print(f"Analysis complete: {directory}")


if __name__ == "__main__":
    main()
