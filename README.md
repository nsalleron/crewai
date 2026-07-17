# Salary Optimization Crew

A [CrewAI](https://docs.crewai.com/) multi-agent application that analyzes a
workforce and proposes a salary-cost reduction plan while preserving
geographic balance and critical job functions.

This repository is the "official project structure" version of the workshop
notebook `10_CrewAI_1.2.1_Cost_Review.ipynb` (McGill LLM Workshop, Nov 2025).

## Architecture

The crew runs **4 agents sequentially**, each task feeding the next through
CrewAI's task `context` chaining:

| # | Agent | Role | Task | Output |
|---|-------|------|------|--------|
| 1 | `data_analyst` | Senior Data Analyst | Analyze workforce distribution & salary costs | Workforce report |
| 2 | `cost_optimizer` | Cost Optimization Specialist | Propose a cost reduction plan | Cost reduction plan |
| 3 | `geo_specialist` | Geographic Distribution Manager | Validate geographic balance | Geo-balanced plan |
| 4 | `role_specialist` | Job Function Coordinator | Validate critical roles | Final plan → `optimization_results.md` |

```
Analyze  ──►  Reduce cost  ──►  Geo balance  ──►  Role balance  ──►  optimization_results.md
(analyst)     (optimizer)       (geo)             (role)
```

- **Process**: `sequential`
- **Memory**: enabled (`memory=True`) for cross-task context retention
- **LLM**: configurable via the `MODEL` env var (default `gpt-4-turbo`)

### Project layout

```
crewai_salary_optimization/
├── data/
│   └── employees.csv                # example dataset (100 employees)
├── src/
│   └── salary_optimization/
│       ├── config/
│       │   ├── agents.yaml           # agent definitions
│       │   └── tasks.yaml            # task definitions
│       ├── tools/                    # (placeholder for custom tools)
│       ├── crew.py                   # @CrewBase crew wiring
│       └── main.py                   # run / train / replay / test entry points
├── environment.yml                   # conda environment
├── pyproject.toml                    # package + console scripts
├── .env.example                      # environment variable template
└── README.md
```

## Setup (conda)

Requires [conda](https://docs.conda.io/) and an OpenAI API key.

```bash
# 1. Create and activate the environment (installs deps + this package editable)
conda env create -f environment.yml
conda activate crewai_salary_optimization

# 2. Configure your credentials
cp .env.example .env
# then edit .env and set OPENAI_API_KEY (and optionally MODEL)
```

If `conda env create` skips the `pip:` section on your setup, install manually
after activating the environment:

```bash
pip install -e .
```

## Usage

Run the crew once:

```bash
run_crew
```

The final plan is printed to the console and written to
`optimization_results.md`.

Other entry points:

```bash
train_crew <n_iterations> <output.pkl>   # train the crew
replay_crew <task_id>                     # replay from a specific task
test_crew <n_iterations> <eval_model>     # evaluate the crew
```

You can also run it as a module:

```bash
python -m salary_optimization.main
```

## Data

`data/employees.csv` contains 100 synthetic employees with columns
`name, salary, location, job` (salary in thousands of USD). It was generated
deterministically (fixed random seed) so results are reproducible. Replace it
with your own CSV using the same columns to analyze a different workforce.

The crew receives a **statistical summary** of the data (`df.describe`), not the
full table, to keep token usage — and cost — low.

## Cost notes

- Each `run_crew` triggers multiple LLM calls (4 agents, possibly several
  iterations each). With `gpt-4-turbo` this costs real money per run.
- For the workshop, set a cheaper model in `.env`, e.g. `MODEL=gpt-4o-mini`.
- `memory=True` also generates embedding calls and writes a local vector store
  (git-ignored). Disable it in `crew.py` if you want to avoid embedding costs.
- This tool produces **AI-generated suggestions only**. It is not financial,
  legal, or HR advice and must not be used to make real employment decisions
  without human review.

## Security

Never commit secrets. The real API key lives only in `.env` (git-ignored).
If a key was ever exposed (e.g. hardcoded in a notebook), **revoke it** in the
OpenAI dashboard and issue a new one.
