#!/usr/bin/env python
"""Entry points for the salary optimization crew.

Usage (after installing the package, see README):

    run_crew       # execute the crew once
    train_crew     # train the crew for N iterations
    replay_crew    # replay from a specific task id
    test_crew      # test the crew for N iterations

These console scripts are declared in ``pyproject.toml``.
"""

import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from salary_optimization.crew import SalaryOptimizationCrew

# Load environment variables from a local .env file (OPENAI_API_KEY, MODEL, ...)
load_dotenv()

# Workshop-friendly defaults: disable tracing/telemetry prompts unless overridden.
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

# Path to the example dataset shipped with the repo.
DATA_FILE = Path(__file__).resolve().parents[2] / "data" / "employees.csv"


def load_employees() -> pd.DataFrame:
    """Load the employee dataset from CSV."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_FILE}. "
            "Expected an 'employees.csv' file with columns: name, salary, location, job."
        )
    return pd.read_csv(DATA_FILE)


def build_inputs() -> dict:
    """Build the input payload passed to the crew.

    We send a compact statistical summary rather than the full table to keep
    token usage (and cost) low, plus the constraints used by the tasks.
    """
    df = load_employees()

    workforce_summary = df.describe(include="all").to_string()

    return {
        "workforce_summary": workforce_summary,
        "locations": sorted(df["location"].unique().tolist()),
        "target_savings": "20%",
        "max_headcount_reduction": "10%",
        "protected_locations": ["India", "Brazil"],
        "critical_roles": ["Data Analyst", "Software Engineer", "Project Manager"],
    }


def run() -> None:
    """Run the crew once and print the final optimization plan."""
    print("Starting workforce optimization analysis...")
    inputs = build_inputs()
    result = SalaryOptimizationCrew().crew().kickoff(inputs=inputs)

    print("\nFINAL OPTIMIZATION PLAN")
    print("-" * 50)
    print(result.raw)
    print("-" * 50)
    print("\nFull report saved to 'optimization_results.md'")


def train() -> None:
    """Train the crew for a given number of iterations.

    Usage: train_crew <n_iterations> <output_filename>
    """
    inputs = build_inputs()
    n_iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    filename = sys.argv[2] if len(sys.argv) > 2 else "training.pkl"
    try:
        SalaryOptimizationCrew().crew().train(
            n_iterations=n_iterations, filename=filename, inputs=inputs
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"An error occurred while training the crew: {exc}") from exc


def replay() -> None:
    """Replay the crew execution from a specific task.

    Usage: replay_crew <task_id>
    """
    if len(sys.argv) < 2:
        raise SystemExit("Usage: replay_crew <task_id>")
    task_id = sys.argv[1]
    try:
        SalaryOptimizationCrew().crew().replay(task_id=task_id)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"An error occurred while replaying the crew: {exc}") from exc


def test() -> None:
    """Test the crew and return the evaluation results.

    Usage: test_crew <n_iterations> <eval_llm>
    """
    inputs = build_inputs()
    n_iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    eval_llm = sys.argv[2] if len(sys.argv) > 2 else os.getenv("MODEL", "gpt-4-turbo")
    try:
        SalaryOptimizationCrew().crew().test(
            n_iterations=n_iterations, eval_llm=eval_llm, inputs=inputs
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"An error occurred while testing the crew: {exc}") from exc


if __name__ == "__main__":
    run()
