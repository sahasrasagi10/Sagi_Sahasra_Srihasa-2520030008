import requests
import csv
import os
import itertools
from collections import defaultdict
from difflib import SequenceMatcher
from statistics import mean
from datetime import datetime

# ==========================================
# EXPERIMENT 12: GENERATION DEFAULTS
# ==========================================

OLLAMA_URL = "http://localhost:11434/api/generate"

# Replace with an installed model shown by: ollama list
MODEL = "llama3.2:latest"

TEMPERATURES = [0.2, 0.7, 1.0]
TOP_P_VALUES = [0.8, 0.9, 1.0]
MAX_TOKENS = 180
REPEATS = 2

PROMPTS = [
    "Explain object-oriented programming with a simple example.",
    "Explain the importance of database normalization.",
    "What is the difference between supervised and unsupervised learning?"
]

OUTPUT_DIR = "results"


def check_ollama():
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=10)
        response.raise_for_status()
        models = response.json().get("models", [])
        model_names = [m["name"] for m in models]

        print("\nInstalled Ollama models:")
        for name in model_names:
            print("-", name)

        if MODEL not in model_names:
            raise RuntimeError(
                f"Model '{MODEL}' not found. Update MODEL in main.py "
                "to exactly match a name shown by `ollama list`."
            )

        print("\nOllama connection successful!")
        print("Selected model:", MODEL)

    except requests.RequestException as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Make sure Ollama is installed and running."
        ) from error


def generate_response(prompt, temperature, top_p):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": top_p,
            "num_predict": MAX_TOKENS
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=300)
    response.raise_for_status()
    data = response.json()

    total_duration = data.get("total_duration", 0)
    eval_duration = data.get("eval_duration", 0)
    eval_count = data.get("eval_count", 0)

    return {
        "response": data.get("response", "").strip(),
        "latency": total_duration / 1_000_000_000,
        "output_tokens": eval_count,
        "input_tokens": data.get("prompt_eval_count", 0),
        "tokens_per_second": (
            eval_count / (eval_duration / 1_000_000_000)
            if eval_duration > 0 else 0
        )
    }


def calculate_similarity(responses):
    if len(responses) < 2:
        return 1.0

    scores = [
        SequenceMatcher(None, first.lower(), second.lower()).ratio()
        for first, second in itertools.combinations(responses, 2)
    ]
    return mean(scores)


def save_raw_results(results):
    filename = os.path.join(OUTPUT_DIR, "generation_results.csv")
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print("\nRaw results saved:", filename)


def generate_summary(results):
    grouped = defaultdict(list)
    for result in results:
        grouped[(result["temperature"], result["top_p"])].append(result)

    summary = []
    for (temperature, top_p), records in grouped.items():
        prompt_groups = defaultdict(list)
        for record in records:
            prompt_groups[record["prompt_id"]].append(record["response"])

        consistency_scores = [
            calculate_similarity(responses)
            for responses in prompt_groups.values()
        ]

        summary.append({
            "temperature": temperature,
            "top_p": top_p,
            "average_latency_seconds": round(
                mean(r["latency_seconds"] for r in records), 4
            ),
            "average_output_tokens": round(
                mean(r["output_tokens"] for r in records), 2
            ),
            "average_tokens_per_second": round(
                mean(r["tokens_per_second"] for r in records), 2
            ),
            "average_response_length": round(
                mean(len(r["response"]) for r in records), 2
            ),
            "consistency_score": round(mean(consistency_scores), 4)
        })

    filename = os.path.join(OUTPUT_DIR, "generation_summary.csv")
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    print("\nSummary saved:", filename)
    print("\n========== EXPERIMENT SUMMARY ==========")
    for item in summary:
        print(item)


def run_experiment():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    check_ollama()

    raw_results = []
    total_tests = (
        len(TEMPERATURES) * len(TOP_P_VALUES) * len(PROMPTS) * REPEATS
    )
    current_test = 0

    print("\n================================")
    print("STARTING GENERATION EXPERIMENT")
    print("================================")
    print("Total tests:", total_tests)

    for temperature in TEMPERATURES:
        for top_p in TOP_P_VALUES:
            for prompt_index, prompt in enumerate(PROMPTS, start=1):
                for repeat in range(1, REPEATS + 1):
                    current_test += 1
                    print(f"\nTest {current_test}/{total_tests}")
                    print("Temperature:", temperature)
                    print("Top-p:", top_p)
                    print("Prompt:", prompt_index)
                    print("Repeat:", repeat)

                    result = generate_response(prompt, temperature, top_p)
                    print("Response:", result["response"])
                    print("Latency:", round(result["latency"], 3), "sec")
                    print("Output tokens:", result["output_tokens"])
                    print("Tokens/sec:", round(result["tokens_per_second"], 2))

                    raw_results.append({
                        "temperature": temperature,
                        "top_p": top_p,
                        "max_tokens": MAX_TOKENS,
                        "prompt_id": prompt_index,
                        "repeat": repeat,
                        "prompt": prompt,
                        "response": result["response"],
                        "latency_seconds": result["latency"],
                        "input_tokens": result["input_tokens"],
                        "output_tokens": result["output_tokens"],
                        "tokens_per_second": result["tokens_per_second"]
                    })

    if not raw_results:
        raise RuntimeError("No experiment results were collected.")

    save_raw_results(raw_results)
    generate_summary(raw_results)

    print("\n================================")
    print("EXPERIMENT COMPLETED")
    print("================================")
    print("Results saved inside:", OUTPUT_DIR)


if __name__ == "__main__":
    started_at = datetime.now()
    try:
        run_experiment()
    except Exception as error:
        print("\nEXPERIMENT ERROR:", error)
    finally:
        print("\nStarted at:", started_at)
        print("Finished at:", datetime.now())
