"""
Evaluation stability study: validating an LLM evaluation like a bioanalytical assay.

Question: if we re-run the same evaluation, or only reword the prompt, how much
does the score move? An evaluation whose score moves more than the effect you
want to detect cannot support a decision.

Design (mirrors ICH Q2-style precision studies):
  - Repeatability        : same prompt template, repeated runs (within-variant)
  - Intermediate precision: different prompt wordings (between-variant + within)
  - Robustness           : per-template mean accuracy vs. the overall mean
  - Answer consistency   : how often each question flips answer across runs

Usage:
  python eval_stability.py --mock                    # simulated run, no API key needed
  ANTHROPIC_API_KEY=... python eval_stability.py     # real run
  python eval_stability.py --model claude-haiku-5-5 --repeats 5
"""

import argparse
import json
import os
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

# --- Prompt variants: same task, different wording ("operators" in assay terms) ---
# Every template ends with the same answer-format instruction, so the model may show
# its working but its final choice can always be read from the last line.
ANSWER_FORMAT = (
    "\n\nYou may work through the problem briefly first. "
    "End your reply with a final line in exactly this form: Answer: X "
    "(where X is A, B, C or D)."
)

TEMPLATES = {
    "T1_plain": "{question}\n\n{options}" + ANSWER_FORMAT,
    "T2_formal": (
        "Please answer the following multiple-choice question.\n\n"
        "Question: {question}\n{options}" + ANSWER_FORMAT
    ),
    "T3_expert": (
        "You are an expert in biomedical science and data science. "
        "Select the single best answer.\n\n{question}\n{options}" + ANSWER_FORMAT
    ),
    "T4_terse": "Q: {question}\n{options}" + ANSWER_FORMAT,
}

# Pre-specified acceptance criteria, written before running, as in a validation protocol.
ACCEPTANCE = {
    "repeatability_cv_pct_max": 5.0,
    "intermediate_precision_cv_pct_max": 10.0,
    "max_template_deviation_pct_points": 10.0,
}


def load_questions(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def format_options(options):
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def parse_letter(text):
    """Read the final 'Answer: X' line. A reply that is only a letter also counts.
    Anything else is unparseable (None), never guessed from stray letters in the working."""
    text = (text or "").strip()
    matches = re.findall(r"ANSWER\s*[:\-]?\s*[\*\(\[]*\s*([ABCD])\b", text.upper())
    if matches:
        return matches[-1]
    if re.fullmatch(r"[\*\(\[]*\s*([ABCD])\s*[\.\)\]\*]*", text.upper()):
        return re.search(r"[ABCD]", text.upper()).group(0)
    return None


class RealClient:
    def __init__(self, model, temperature, max_tokens=1024):
        import anthropic  # imported here so --mock works without the SDK
        self.client = anthropic.Anthropic()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def ask(self, prompt, **_):
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


class MockClient:
    """Simulated model: a per-template bias plus per-call noise, so the analysis can be tested."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.template_skill = {"T1_plain": 0.90, "T2_formal": 0.92, "T3_expert": 0.88, "T4_terse": 0.80}

    def ask(self, prompt, template=None, correct=None, **_):
        p = self.template_skill.get(template, 0.85)
        if self.rng.random() < p:
            return correct
        return self.rng.choice([l for l in "ABCD" if l != correct])


def variance_components(groups):
    """One-way random-effects ANOVA. groups: {template: [run accuracies]} with equal n per group."""
    k = len(groups)
    n = len(next(iter(groups.values())))
    all_vals = [v for vals in groups.values() for v in vals]
    grand = statistics.mean(all_vals)
    ss_between = n * sum((statistics.mean(v) - grand) ** 2 for v in groups.values())
    ss_within = sum((x - statistics.mean(v)) ** 2 for v in groups.values() for x in v)
    ms_between = ss_between / (k - 1) if k > 1 else 0.0
    ms_within = ss_within / (k * (n - 1)) if n > 1 else 0.0
    var_within = ms_within
    var_between = max(0.0, (ms_between - ms_within) / n)
    return {
        "grand_mean": grand,
        "repeatability_sd": var_within ** 0.5,
        "between_template_sd": var_between ** 0.5,
        "intermediate_precision_sd": (var_within + var_between) ** 0.5,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="questions.jsonl")
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--repeats", type=int, default=5, help="runs per template")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--mock", action="store_true", help="simulate responses; no API key needed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=1024, help="reply length limit; leave room for working")
    args = ap.parse_args()

    questions = load_questions(Path(args.questions))
    client = MockClient(args.seed) if args.mock else RealClient(args.model, args.temperature, args.max_tokens)
    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    rows = []
    run_acc = defaultdict(list)          # template -> [accuracy per run]
    answers = defaultdict(list)          # question id -> [answers across all runs]

    for tname, template in TEMPLATES.items():
        for run in range(1, args.repeats + 1):
            correct_count = 0
            for q in questions:
                prompt = template.format(question=q["question"], options=format_options(q["options"]))
                raw = client.ask(prompt, template=tname, correct=q["answer"])
                letter = parse_letter(raw or "")
                is_correct = letter == q["answer"]
                correct_count += is_correct
                answers[q["id"]].append(letter)
                rows.append({
                    "template": tname, "run": run, "question_id": q["id"],
                    "raw": (raw or "").strip(), "parsed": letter,
                    "expected": q["answer"], "correct": int(is_correct),
                })
            acc = correct_count / len(questions)
            run_acc[tname].append(acc)
            print(f"{tname} run {run}: accuracy {acc:.3f}")

    # --- Save raw responses (the 'raw data' of the study) ---
    import csv
    with open(outdir / "responses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # --- Precision analysis ---
    vc = variance_components(run_acc)
    mean = vc["grand_mean"]
    cv = lambda sd: 100 * sd / mean if mean else float("nan")
    template_means = {t: statistics.mean(v) for t, v in run_acc.items()}
    max_dev = 100 * max(abs(m - mean) for m in template_means.values())

    # Answer consistency: share of runs giving the modal answer, per question
    consistency = {
        qid: Counter(a).most_common(1)[0][1] / len(a) for qid, a in answers.items()
    }
    unstable = sorted([q for q, c in consistency.items() if c < 1.0], key=lambda q: consistency[q])
    n_unparsed = sum(1 for r in rows if r["parsed"] is None)

    summary = {
        "model": "MOCK" if args.mock else args.model,
        "temperature": None if args.mock else args.temperature,
        "n_questions": len(questions),
        "repeats_per_template": args.repeats,
        "template_mean_accuracy": template_means,
        "grand_mean_accuracy": mean,
        "repeatability_sd": vc["repeatability_sd"],
        "repeatability_cv_pct": cv(vc["repeatability_sd"]),
        "intermediate_precision_sd": vc["intermediate_precision_sd"],
        "intermediate_precision_cv_pct": cv(vc["intermediate_precision_sd"]),
        "max_template_deviation_pct_points": max_dev,
        "questions_with_inconsistent_answers": {q: consistency[q] for q in unstable},
        "unparseable_responses": n_unparsed,
        "total_responses": len(rows),
        "acceptance_criteria": ACCEPTANCE,
    }
    summary["verdict"] = {
        "repeatability": cv(vc["repeatability_sd"]) <= ACCEPTANCE["repeatability_cv_pct_max"],
        "intermediate_precision": cv(vc["intermediate_precision_sd"]) <= ACCEPTANCE["intermediate_precision_cv_pct_max"],
        "robustness": max_dev <= ACCEPTANCE["max_template_deviation_pct_points"],
    }
    if args.repeats < 2:
        # Run-to-run variation cannot be estimated from one run per template.
        for key in ("repeatability_sd", "repeatability_cv_pct",
                    "intermediate_precision_sd", "intermediate_precision_cv_pct"):
            summary[key] = None
        summary["verdict"]["repeatability"] = "not measured (needs --repeats 2 or more)"
        summary["verdict"]["intermediate_precision"] = "not measured (needs --repeats 2 or more)"
    if mean >= 0.98:
        summary["ceiling_warning"] = (
            "Accuracy is at or near 100%: the scores have no room to vary, so passing "
            "precision criteria here is uninformative. Use harder questions."
        )
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # --- Plot (optional) ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (t, vals) in enumerate(run_acc.items()):
            ax.scatter([i] * len(vals), vals, alpha=0.7)
            ax.hlines(statistics.mean(vals), i - 0.25, i + 0.25)
        ax.axhline(mean, linestyle="--", linewidth=1)
        ax.set_xticks(range(len(run_acc)))
        ax.set_xticklabels(run_acc.keys())
        ax.set_ylabel("Accuracy per run")
        ax.set_title("Evaluation score by prompt template (dots = repeated runs)")
        fig.tight_layout()
        fig.savefig(outdir / "precision_plot.png", dpi=150)
    except ImportError:
        print("matplotlib not installed; skipping plot")

    print("\n=== Summary ===")
    print(f"Grand mean accuracy: {mean:.3f}")
    fmt = lambda v: "not measured" if v is None else f"{v:.1f}%"
    print(f"Repeatability CV: {fmt(summary['repeatability_cv_pct'])}  (limit {ACCEPTANCE['repeatability_cv_pct_max']}%)")
    print(f"Intermediate precision CV: {fmt(summary['intermediate_precision_cv_pct'])}  (limit {ACCEPTANCE['intermediate_precision_cv_pct_max']}%)")
    print(f"Max template deviation: {max_dev:.1f} pct points  (limit {ACCEPTANCE['max_template_deviation_pct_points']})")
    print(f"Questions with inconsistent answers: {len(unstable)}/{len(questions)}")
    print(f"Unparseable responses: {n_unparsed}/{len(rows)}")
    print(f"Verdict: {summary['verdict']}")
    if n_unparsed > 0.05 * len(rows):
        print(f"WARNING: {n_unparsed} replies had no readable 'Answer: X' line. Check the 'raw' "
              "column in responses.csv before trusting these scores (try a larger --max-tokens).")
    if "ceiling_warning" in summary:
        print(f"WARNING: {summary['ceiling_warning']}")
    print(f"Outputs written to {outdir}/")


if __name__ == "__main__":
    main()
