# Is this LLM evaluation precise enough to trust?

**An assay-validation approach to LLM evaluation stability.**

In a regulated lab, no assay result is used for a decision until the method has been validated: is it repeatable, does it hold across analysts and days, does it survive small changes to the procedure? LLM evaluations are often reported as a single score from a single run. This project asks the question a QC scientist would ask first:

> If I run the same evaluation again, or change one setting, how much does the score move?

If the score moves more than the difference you are trying to detect (between two models, or before and after a safety intervention), the evaluation cannot support that decision.

**Headline finding:** on the same model and the same 20 questions, accuracy ranged from **0.8% to 100%** depending only on the reply-length limit (`max_tokens`), a setting that is rarely reported. Across all 416 replies that reached an answer, the model gave **no wrong answers**: every miss was a reply cut off before it finished. At an intermediate limit the evaluation also passed its precision criteria, so a passing precision check did not mean the evaluation was measuring the model's knowledge.

![Accuracy against reply-length limit](accuracy_vs_reply_limit.svg)

## Design

The study borrows the precision framework from bioanalytical method validation (ICH Q2):

| Assay validation term | What it means here |
|---|---|
| **Repeatability** | Same prompt template, same model, repeated runs |
| **Intermediate precision** | Variation across prompt wordings (the "analysts") plus run-to-run noise |
| **Robustness** | How far any one wording pulls the mean score away from the overall mean; and, here, how far the reply-length limit moves the score |
| **Acceptance criteria** | Limits written down *before* running, not chosen after seeing the data |

- **Model:** `claude-haiku-5-5`, temperature 1.0.
- **Test material:**
  - `questions.jsonl`: 20 recall-level multiple-choice questions on biomedical science, assay methods and data science.
  - `questions_hard.jsonl`: 20 harder questions, most needing a calculation or containing a deliberate trap. They cover ddPCR quantification and vector copy number, dilution series, CV, limit of detection, 4PL curves, flow gating, predictive values, odds ratio vs relative risk, multiple testing, and ML pitfalls such as patient-level leakage and fitting a scaler before the train/test split. Each answer was checked by calculation.
- **"Operators":** 4 prompt templates asking the same question in different wording (plain, formal, expert role, terse). Each asks the model to end with a line `Answer: X`.
- **Replicates:** 3–5 runs per template (stated per condition below).
- **Answer reading:** only the final `Answer: X` line, or a reply that is a single letter, is scored. A reply without one is counted as *unparseable* and scored wrong, and the count is reported. Letters are never guessed from the working.
- **Analysis:** one-way random-effects ANOVA splits variance into within-template (repeatability) and between-template components. The script also reports how often each question changes outcome across runs.

### Pre-specified acceptance criteria

| Parameter | Limit |
|---|---|
| Repeatability CV | ≤ 5% |
| Intermediate precision CV | ≤ 10% |
| Maximum deviation of any template mean from the overall mean | ≤ 10 percentage points |

## Results

### 1. Recall questions: ceiling effect

On `questions.jsonl` the model answered every question correctly in every run (400/400, letter-only answer format, 5 runs per template). All precision criteria "passed" with a CV of 0%, but this is uninformative: like testing an assay's precision with samples above its upper limit of quantification, every replicate reads the same because the scores have no room to vary.

### 2. Hard questions: the reply limit sets the score

The same 20 hard questions were run with the reply limit stepped from 50 to 1,024 tokens:

| Reply limit | Runs per template | Accuracy | Replies cut off before answering | Wrong answers | Repeatability CV | Intermediate precision CV | Verdict |
|---|---|---|---|---|---|---|---|
| 50 | 3 | 0.8% | 238/240 | 0 | 173% | 245% | Not interpretable (at the floor) |
| 100 | 3 | 5.8% | 226/240 | 0 | 35.0% | 77.4% | Fails |
| 200 | 3 | 43.3% | 136/240 | 0 | 20.0% | 22.6% | Fails; robustness exactly at its 10-point limit |
| 400 | 3 | 90.0% | 24/240 | 0 | 4.2% | 4.2% | Passes |
| 1,024 | 1 | 100% | 0/80 | 0 | not measured | not measured | Ceiling |

Three observations:

1. **No completed answer was wrong.** In every condition, correct answers plus cut-off replies add up to the total. The differences in score between conditions come entirely from whether the model finished its reply within the limit, not from what it knew.
2. **The precision verdict depends on the same setting.** At 200 tokens the evaluation fails both precision criteria, and 11 of 20 questions changed outcome between runs. At 400 tokens it passes both, yet 10% of replies are still cut off. Passing the precision criteria did not show that the evaluation measured the model's knowledge.
3. **CV is meaningless near zero.** At 50 tokens the CVs exceed 170% because the mean is close to 0, the same reason a CV is not reported for a sample below the limit of quantification.

### 3. A parsing failure, caught by the raw data

An earlier version of the script limited replies to 5 tokens and asked for a single letter. On the hard questions it scored 15%, which is below chance for four options and was identical for all four wordings. Inspecting the raw responses showed why: the model began working the problem ("Mean = (", "Precision =") and was cut off before giving a letter. The score reflected the script's cut-off rather than the model. The script now records every raw reply and warns when more than 5% of replies cannot be read.

### Practical conclusion

For this model and question set, any reported accuracy is uninterpretable unless the reply-length limit and the unparseable-reply rate are reported with it. Two evaluations of the same model could differ by up to 99 percentage points through this setting alone. A difference between two models smaller than the shift caused by such a setting cannot be attributed to the models.

## Why this matters for AI safety

Safety decisions, such as whether a model is released or whether an intervention worked, increasingly rest on evaluation scores. If those scores are not validated, a reported improvement can be a change in a protocol setting, and a reported failure can be an artefact of how answers are read. In drug development every assay parameter that can move a result is documented and controlled, and its effect is tested during validation. The same discipline transfers directly to LLM evaluation: record every setting, inspect the raw outputs, and test how far each setting moves the score before trusting a difference.

## How to run

```bash
python3 -m pip install -r requirements.txt

# Test the pipeline with simulated responses (no API key needed)
python3 eval_stability.py --mock

# Real runs
export ANTHROPIC_API_KEY=your_key_here
python3 eval_stability.py --questions questions_hard.jsonl --repeats 3 --max-tokens 200 --outdir results_tok200

# Draw the accuracy-vs-reply-limit curve from the results folders
python3 plot_curve.py results_tok50 results_tok100 results_tok200 results_tok400 results_hard_working
```

Each results folder contains:
- `responses.csv`: every raw response, parsed answer and score (the raw data)
- `summary.json`: precision statistics, inconsistent questions, unparseable count and pass/fail against the acceptance criteria
- `precision_plot.png`: accuracy per run, grouped by prompt template

## Limitations and next steps

- 20 questions per set is a small panel, and one model was tested.
- The 1,024-token condition was run once per template, so its precision was not measured.
- Unparseable replies are scored as wrong. An alternative is to report them separately as "no result", as an assay reports a failed run rather than a negative result.
- Next: run a smaller model at a generous reply limit, to find a condition where the model is genuinely wrong some of the time, and measure precision there.
- Next: apply the same design to a published safety evaluation, and check whether its reported differences exceed the effect of its own protocol settings.
