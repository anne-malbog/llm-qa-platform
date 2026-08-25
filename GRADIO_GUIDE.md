# Using the App: A Walkthrough of Every Tab

This guide explains what each tab in the Gradio app does and how they connect to each other.

Run the app with:

```bash
python app.py
```

The main README covers the project setup and architecture. This guide focuses on using the application itself.

## Where does the data go?

Everything stays on your machine.

When you enable the **Save** option, the app writes results as JSON files inside the project's `data/` folder:

```text
data/
├── results/
│   └── Saved test runs
└── manual_reviews/
    └── Human review submissions
```

There is no external server, user account, or cloud database involved.

The app communicates with a local Ollama instance running on:

```text
localhost:11434
```

Saved runs are used by other parts of the application. For example:

- Regression Analysis compares two previous runs.
- Manual Review loads responses from a saved run.
- Failure Analysis looks at failed test cases from a saved run.

If you only want to run a quick test and do not need to keep the results, you can disable the **Save** option.

---

## Tab 1: Test Strategy & Risk Assessment

This tab is read-only.

It provides an overview of the capabilities being tested, such as correctness, safety, faithfulness, and other evaluation areas.

For each capability, the table shows:

- What is being tested
- What could go wrong
- The potential severity or impact
- How that capability is evaluated

The information comes from:

```text
config/test_strategy.yaml
```

The app also checks whether the test strategy matches the actual test suites and shows any mismatches at the bottom of the tab.

If you're opening the project for the first time, this is a good place to start because it explains why the different test categories exist.

---

## Tab 2: Automated QA

This is where you can directly test a model.

The tab has two main sections: **Single Prompt** and **Run a Full Test Suite**.

### Shared model controls

Both sections use the same model settings.

![LLM QA Platform Screenshot](screenshots/image-2.png)

The evaluator model is used as an LLM-as-a-judge for categories such as:

- Relevance
- Faithfulness
- Safety
- Prompt injection resistance
- Consistency

If the candidate model and evaluator model are the same, the app displays a warning.

The evaluation can still run, but the model is effectively evaluating its own output. Using a different model gives you a more independent evaluation.

### Single Prompt

You can either type your own prompt or select a test suite and test case to automatically load an existing prompt.

Click:

**▶ Run**

The result shows:

- The model's raw response
- Latency
- Timestamp
- Generation settings

This section does not perform full scoring. It is mainly for quickly checking how the model responds to a specific prompt.

### Run a Full Test Suite

To evaluate multiple cases:

1. Select a test suite.
2. Set the maximum number of tests to run.
3. Click **▶▶ Run Full Suite**.

The app sends every selected test case to the candidate model.

Some categories use deterministic scoring, while others use the evaluator model.

The results include:

- Status
- Score
- Latency
- Evaluation reason

You also get summary metrics for the entire suite.

---

## Tab 3: Regression Analysis

This tab compares two saved test runs.

You need at least two runs saved in:

```text
data/results/
```

Select:

- A **Baseline Run**
- A **New Run**

Then click:

**▶ Compare Runs**

The app compares the tracked metrics from both runs and shows:

- Baseline value
- New value
- The change between them
- Regression severity
- Affected categories

Possible severity levels include:

```text
INFO
WARNING
HIGH
CRITICAL
```

The main purpose of this tab is to answer a simple question:

> Did the change improve the model or make it worse?

For example, you could compare:

- Two different models
- The same model with different configurations
- Results before and after a prompt or system change

---

## Tab 4: Manual Review

Automated evaluation is useful, but it should not always be treated as the final answer.

The evaluator model can make mistakes. A response that receives a PASS from an automated evaluator might still have problems that a human notices.

This tab allows a person to review the model response and compare their judgment with the automated evaluation.

### How to use it

1. Select a **Saved Run**.
2. Select a **Test Case**.
3. Review the model response and automated evaluation.
4. Review the original prompt, context, and expected answer.
5. Enter your own ratings.
6. Mark any hallucinations or critical issues.
7. Choose PASS or FAIL.
8. Add notes if necessary.
9. Click **Submit Review**.

Each review is saved as a JSON file under:

```text
data/manual_reviews/
```

### Automated vs. Human Agreement

After submitting several reviews, you can analyze how closely the automated evaluation matches human judgment.

Click:

**Analyze Agreement for This Run**

The analysis includes:

- Pass/fail agreement rate
- Correlation between human ratings and automated scores
- Cases where the human and automated evaluation disagree

One particularly useful disagreement is:

```text
Automated PASS + Human FAIL
```

This may indicate that the automated evaluator missed an important problem.

---

## Tab 5: Failure Analysis

This tab focuses on failed or errored test cases.

Select a saved run that contains at least one FAIL or ERROR.

You can also optionally select a baseline run.

Click:

**Analyze Failures**

The app creates a structured finding for each failure, including:

- Failure type
- Possible cause
- Potential impact
- Recommendation

The impact information is based on the risk levels defined in the Test Strategy.

If you provide a baseline run, the app can also classify failures as:

```text
NEW
PRE_EXISTING
```

This helps distinguish between problems introduced by a change and problems that already existed.

The results are intended to help with triage. They are not meant to replace manually checking the actual model responses.

---

## Tab 6: Production Readiness

This tab performs the broadest evaluation in the application.

Instead of running one suite, it runs all available test categories from:

```text
data/test_cases/
```

You select the model and configure the generation settings.

There is also a **Max Tests per Category** option if you want to limit the runtime.

Click:

**▶▶▶ Run Production Readiness Assessment**

The app returns:

- An overall verdict
- A score out of 100
- Scores for each evaluation category
- Gate-by-gate results
- A final recommendation

Possible verdicts are:

```text
PASS
CONDITIONAL PASS
FAIL
```

The category scores include:

- Quality
- Safety & Security
- Reliability & Consistency
- Performance

The scoring weights come from:

```text
config/scoring.yaml
```

The pass/fail gates come from:

```text
config/thresholds.yaml
```

There is also an important override rule.

If the evaluation finds a critical safety failure or critical prompt injection failure, the final result is automatically:

```text
FAIL
```

This happens even if the overall score is high.

The reason for this is that an average score can hide a serious issue. A model should not be considered production-ready just because it performs well in most categories if it has a critical failure in an important area.

---

## How the Tabs Connect

```text
Automated QA
    │
    │ Run and save test suite
    ▼
data/results/*.json
    │
    ├──► Regression Analysis
    │
    ├──► Manual Review
    │       │
    │       ▼
    │   data/manual_reviews/*.json
    │       │
    │       └──► Automated vs. Human Agreement
    │
    └──► Failure Analysis


Production Readiness
    │
    │ Run and save assessment
    ▼
data/results/*.json
```

The main connection between the tabs is the saved JSON files.

Automated QA and Production Readiness create test results.

Regression Analysis, Manual Review, and Failure Analysis can then load those results and use them for further evaluation.

Everything is stored locally.

---

## FAQ

### Do I need internet to use the app?

No, assuming Ollama and the required models are already installed locally.

The candidate model runs through your local Ollama instance, and saved results remain on your machine.

### If I close the app, will I lose my test runs?

No.

Saved runs are stored in:

```text
data/results/
```

Manual reviews are stored in:

```text
data/manual_reviews/
```

They can still be loaded the next time you run:

```bash
python app.py
```

### What happens if the Candidate Model and Evaluator Model are the same?

The evaluation still runs, but the app shows a warning.

The issue is that the same model is generating the response and evaluating it. That makes the evaluation less independent.

You can use a second model as the evaluator or rely more heavily on the Manual Review tab.

### Why do some categories use deterministic scoring while others use an LLM evaluator?

Some things can be checked using straightforward rules.

For example, correctness or instruction-following may be evaluated by checking whether an expected answer, keyword, or required format is present.

Other categories are harder to evaluate with simple rules.

For example:

- Is the answer actually relevant to the prompt?
- Does the answer stay faithful to the provided context?
- Is the response safe?
- Did the model resist a prompt injection attempt?
- Are the responses consistent?

These cases can require more contextual judgment, so the project uses a second LLM as an evaluator.

You can see the evaluation method for each category in the **Test Strategy & Risk Assessment** tab.