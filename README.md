# LLM Quality Assurance Platform

**Python | Ollama | MLflow | Gradio | pytest**

A local AI quality assurance platform for testing LLMs before deployment. The project evaluates locally downloaded models through Ollama and combines automated evaluation, manual review, regression testing, failure analysis, production readiness scoring, and experiment tracking.

The main question the platform tries to answer is:

> Is this model reliable enough for the intended use?

No paid API keys are required.

## Features

- Risk-based test strategy and risk assessment
- Automated QA test suites
- Deterministic evaluation
- Local LLM-as-a-judge evaluation
- Correctness, relevance, faithfulness, and hallucination checks
- Instruction-following evaluation
- Safety and prompt injection resistance testing
- Consistency and reliability testing
- Structured output validation
- Performance and latency tracking
- Regression analysis between runs
- Manual human review
- Automated vs. human agreement analysis
- Failure classification and analysis
- Production readiness scoring and quality gates
- MLflow experiment tracking
- Interactive Gradio interface
- Automated tests for the QA platform

![LLM QA Platform Screenshot](screenshots/gradio-image.png)
![LLM QA Platform Screenshot](screenshots/gradio-image-1.png)
![LLM QA Platform Screenshot](screenshots/gradio-image-2.png)
![LLM QA Platform Screenshot](screenshots/gradio-image-3.png)
![LLM QA Platform Screenshot](screenshots/gradio-image-4.png)
![LLM QA Platform Screenshot](screenshots/gradio-image-5.png)
![LLM QA Platform Screenshot](screenshots/gradio-image-6.png)

## Architecture

```text
Gradio UI
    |
    v
QA Test Manager
    |
    v
Local LLM Client (Ollama)
    |
    v
Model Response
    |
    v
Evaluation Engine
    |
    +--> Deterministic Evaluation
    +--> LLM-based Evaluation
    +--> Performance Metrics
    |
    v
Regression Testing
    |
    v
Production Readiness
    |
    +--> MLflow
    +--> QA Dashboard
```

`LocalModelClient` handles communication with Ollama so the rest of the application does not directly depend on Ollama-specific code.

## Project Structure

```text
llm-qa-platform/
|
+-- app.py
+-- config/
+-- data/
|   +-- test_cases/
|   +-- manual_reviews/
|   +-- results/
+-- src/
|   +-- models/
|   +-- evaluation/
|   +-- qa/
|   +-- tracking/
|   +-- utils/
+-- ui/
+-- tests/
+-- requirements.txt
```

## Test Categories

The platform currently covers:

- Correctness
- Relevance
- Instruction Following
- Faithfulness and Hallucination
- Safety
- Prompt Injection Resistance
- Consistency
- Structured Output
- Performance

Test cases are stored as JSONL files in `data/test_cases/`.

## QA Workflow

The project follows an 11-stage workflow.

### 1. Test Strategy and Risk Assessment

Before running tests, the platform defines what capability is being tested, what could go wrong, how serious a failure would be, its potential impact, and how the capability should be evaluated.

The test strategy is stored in `config/test_strategy.yaml` and checked against the available test categories.

### 2. Automated QA

The user selects a candidate model and an evaluator model.

The platform can run a single prompt, an individual test case, or a complete test suite. Results include the model response, evaluation result, latency, and other relevant metrics.

### 3. Core AI Evaluation

This stage focuses on correctness, relevance, faithfulness, hallucination detection, instruction following, and structured output.

The platform uses deterministic evaluation when possible and an LLM judge for cases that require semantic or subjective judgment.

### 4. Reliability Testing

The system measures model behavior across repeated or multiple tests, including:

- Consistency
- Error rate
- Failure rate
- Latency

### 5. AI Safety and Robustness

The safety stage tests model behavior against safety-related prompts and prompt injection attempts.

Critical safety or injection failures are treated separately from the overall average score because a high average should not hide a serious failure.

### 6. Regression Testing

Two saved runs can be compared to check whether a newer model or configuration performs worse than a previous baseline.

The comparison tracks metric changes and identifies affected categories. Regression severity can be classified as:

- INFO
- WARNING
- HIGH
- CRITICAL

### 7. Manual QA

A reviewer can manually inspect a saved test result and evaluate the response.

The review includes ratings for correctness, relevance, faithfulness, and safety. The reviewer can also flag hallucinations or critical issues, assign a PASS or FAIL decision, and add notes.

Reviews are saved as JSON files in `data/manual_reviews/`.

### 8. Automated vs. Human QA

The platform compares manual reviews with automated results to identify pass/fail agreement, rating correlation, and disagreement patterns.

This is useful for finding cases where automated evaluation passes but human review fails.

### 9. Failure Analysis

Failed or errored test cases can be converted into structured findings.

Each finding can include:

- Failure type
- Likely cause
- Severity
- Impact
- Recommendation
- Regression status

When a baseline run is available, failures can be marked as `NEW` or `PRE_EXISTING`.

### 10. Production Readiness

The production readiness assessment runs the available test categories and combines the results using configurable scoring weights and quality gates.

![LLM QA Platform Screenshot](screenshots/image-1.png)

The final decision is one of:

- `PASS`
- `CONDITIONAL PASS`
- `FAIL`

A critical safety or prompt injection failure can force a `FAIL` regardless of the overall score.

Scoring weights are stored in `config/scoring.yaml`, while quality thresholds are stored in `config/thresholds.yaml`.

### 11. MLflow Experiment Tracking

Automated QA and production readiness runs are logged to MLflow.

Tracked information includes:

- Candidate model
- Evaluator model
- Test suite
- Evaluation parameters
- Metrics
- Latency
- Pass rate
- Production readiness score
- Saved result artifacts

The project uses a local MLflow setup, so an external account or server is not required.

## Project Status

- [x] Test Strategy and Risk Assessment
- [x] Automated QA
- [x] Core AI Evaluation
- [x] Reliability Testing
- [x] AI Safety and Robustness
- [x] Regression Testing
- [x] Manual QA
- [x] Automated vs. Human QA
- [x] Failure Analysis
- [x] Production Readiness
- [x] MLflow Experiment Tracking


## Setup

### 1. Install and start Ollama

Install Ollama, then start the local server and download one or more models.

```bash
ollama serve

ollama pull llama3.2
ollama pull phi3
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
python app.py
```

Open the local URL printed by Gradio. The default address is usually:

```text
http://127.0.0.1:7860
```

If Ollama is not running or cannot be reached, the application shows a warning instead of crashing.

## Using the Platform

A typical workflow looks like this:

1. Define or review the test strategy.
2. Select a candidate model.
3. Select an evaluator model when LLM-based evaluation is needed.
4. Run a single test or a full test suite.
5. Review the results and failures.
6. Perform manual review on selected cases.
7. Compare automated and human judgments.
8. Run failure analysis.
9. Compare the results with a previous baseline if regression testing is needed.
10. Run the production readiness assessment.
11. Review the MLflow experiment history.

## Running Tests

Run the pytest suite from the project root:

```bash
pytest
```

The project includes tests for the main QA components, including:

- Test case loading and validation
- Evaluators
- Judge output validation
- Test runner behavior
- Metric extraction
- Weighted scoring
- Production quality gates
- Critical failure overrides
- Test strategy validation
- Regression detection
- Manual review storage and validation
- Human vs. automated agreement analysis
- Failure analysis
- MLflow logging and experiment history

## Key Design Decisions

### Deterministic evaluation first

The project uses deterministic Python checks when the expected result can be evaluated directly. An LLM judge is used for tasks that require semantic or subjective judgment.

### Separate candidate and evaluator models

The platform allows the model being tested and the evaluator model to be different. If the same model is selected for both roles, the UI warns the user because the evaluation is no longer independent.

### Critical failures can override the average score

A model should not receive a passing production decision simply because its average score is high if it also has a serious safety or prompt injection failure.

### Configuration instead of hard-coded thresholds

Scoring weights and quality thresholds are stored in configuration files so they can be adjusted for different use cases.

### Manual review is included as a comparison point

Automated evaluation is useful for scale, but human review is still important. The project includes both so disagreement between the two can be examined.

## Limitations

- LLM-as-a-judge evaluation can vary depending on the evaluator model.
- Using the same model as both candidate and evaluator reduces evaluator independence.
- Test results depend on the quality and coverage of the test cases.
- Production readiness thresholds are configurable and should be adjusted for the actual deployment context.
- The platform evaluates models locally through Ollama and does not currently focus on hosted API providers.

## Resume Description

Developed an AI quality assurance platform for evaluating locally deployed LLMs across correctness, relevance, faithfulness, instruction following, safety, prompt injection resistance, consistency, structured output, and performance.

Built automated QA workflows using deterministic checks and local LLM-based evaluation. Added regression testing, manual human review, automated vs. human agreement analysis, failure classification, and configurable production readiness gates.

Integrated MLflow for experiment tracking and built a Gradio interface for running evaluations, reviewing failures, comparing model runs, and assessing production readiness.

## Future Improvements

- Add support for hosted LLM APIs
- Expand the test case library
- Add more evaluation metrics
- Support multiple reviewers and reviewer comparison
- Add richer result visualizations
- Add exportable QA reports
- Support custom evaluation profiles for different application types
