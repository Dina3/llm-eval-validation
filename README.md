# Is this LLM evaluation precise enough to trust?

**An assay-validation approach to LLM evaluation stability.**

In a regulated lab, no assay result is used for a decision until the method has been validated: is it repeatable, does it hold across analysts and days, does it survive small changes to the procedure? LLM evaluations are often reported as a single score from a single run. This project asks the question a QC scientist would ask first:

> If I run the same evaluation again, or only reword the prompt, how much does the score move?

If the score moves more than the difference you are trying to detect (between two models, or before and after a safety intervention), the evaluation cannot support that decision.

## Design

The study borrows the precision framework from bioanalytical method validation (ICH Q2):

| Assay validation term | What it means here |
|---|---|
| **Repeatability** | Same prompt template, same model, repeated runs |
| **Intermediate precision** | Variation across prompt wordings (the "analysts") plus run-to-run noise |
| **Robustness** | How far any one wording pulls the mean score away from the overall mean |
| **Acceptance criteria** | Limits written down *before* running, not chosen after seeing the data |

- **Test material:** 20 multiple-choice questions with a single correct answer, covering biomedical science, assay methods and data science (`questions.jsonl`).
- **"Operators":** 4 prompt templates that ask the same question in different wording (plain, formal, expert role, terse).
- **Replicates:** each template is run 5 times (configurable) at temperature 1.0.
- **Analysis:** one-way random-effects ANOVA splits the variance into within-template (repeatability) and between-template components. The script also reports how often each question changes its answer across runs.

### Pre-specified acceptance criteria

| Parameter | Limit |
|---|---|
| Repeatability CV | ≤ 5% |
| Intermediate precision CV | ≤ 10% |
| Maximum deviation of any template mean from the overall mean | ≤ 10 percentage points |

These limits are set in the script (`ACCEPTANCE`) and should be fixed before a real run.

## How to run

```bash
pip install -r requirements.txt

# Test the pipeline with simulated responses (no API key needed)
python eval_stability.py --mock

# Real run
export ANTHROPIC_API_KEY=your_key_here
python eval_stability.py --model claude-haiku-5-5 --repeats 5
```

Outputs go to `results/`:
- `responses.csv`: every raw response, parsed answer and score (the raw data)
- `summary.json`: precision statistics, inconsistent questions and pass/fail against the acceptance criteria
- `precision_plot.png`: accuracy per run, grouped by prompt template

## Results

*To be completed after the real run.* Report:
1. The grand mean accuracy, repeatability CV and intermediate precision CV.
2. Which acceptance criteria passed or failed.
3. Which questions changed answer across runs, and whether a pattern explains them.
4. The practical conclusion: the smallest difference between two models this evaluation could reliably detect.

## Why this matters for AI safety

Safety decisions, such as whether a model is released or whether an intervention worked, increasingly rest on evaluation scores. If those scores are not validated for precision and robustness, a reported improvement can be noise, and a reported failure can be an artefact of prompt wording. Treating evaluations as measurement methods that need validation is standard practice in drug development, and it transfers directly to LLM evaluation.

## Limitations and next steps

- 20 questions is a small panel; a real validation would use more.
- Only prompt wording is varied. Next: vary the grader model, answer-parsing rule and temperature.
- Next: apply the same design to a published safety evaluation and check whether its reported differences exceed its own measurement noise.
