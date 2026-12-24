# Experiment 12 — Generation Defaults

This project compares LLM generation configurations using a local Ollama model.

## Requirements
- Python 3.10+
- Ollama installed and running
- At least one Ollama model downloaded

## Setup
1. Open this folder in PyCharm.
2. Install the dependency:
   ```bash
   pip install -r requirements.txt
   ```
3. In a terminal, run `ollama list`.
4. Open `main.py` and change `MODEL` to exactly match an installed model name.
5. Run `main.py`.

## Experiment design
- Temperatures: 0.2, 0.7, 1.0
- Top-p values: 0.8, 0.9, 1.0
- Prompts: 3
- Repetitions per prompt/configuration: 2
- Expected generations: 3 × 3 × 3 × 2 = 54

## Outputs
The program creates:
- `results/generation_results.csv` — individual runs
- `results/generation_summary.csv` — aggregated measurements

The consistency score is textual similarity between repeated responses. It is not a measure of factual correctness. Review response quality before selecting defaults.

## Notes
Latency and throughput depend on hardware, model, and system load. Keep the same model and machine conditions across comparisons.
