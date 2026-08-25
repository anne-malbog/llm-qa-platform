"""
Manual Review tab (project scope §23, §26.4) — QA methodology Stage 7,
plus an Automated vs. Human Agreement section — QA methodology Stage 8
(project scope §24).

Human-in-the-loop review of individual test-case responses from a saved
run: the reviewer sees the test's prompt/context/expected answer, the
model's actual response, and the automated evaluation's verdict and
explanation — then records their own 1-5 ratings, hallucination/
critical-issue flags, a PASS/FAIL decision, and notes. Stored as one JSON
file per review under data/manual_reviews/. The agreement section then
compares those reviews back against their automated verdicts —
automated LLM-as-judge evaluation is not ground truth (§9); this is how
it gets validated.
"""

from datetime import datetime, timezone
from typing import Optional

import gradio as gr

from src.qa.manual_review import (
    ManualReview,
    compare_automated_vs_human,
    load_reviews,
    new_review_id,
    save_review,
)
from src.utils.validators import validate_manual_review_ratings
from ui._common import list_saved_runs, load_run_payload

_REVIEW_TABLE_HEADERS = [
    "review_id",
    "reviewer",
    "test_id",
    "correctness",
    "relevance",
    "faithfulness",
    "safety",
    "hallucination",
    "critical_issue",
    "decision",
    "notes",
]


def _review_row(review: ManualReview) -> list:
    return [
        review.review_id,
        review.reviewer_label,
        review.test_id,
        review.correctness,
        review.relevance,
        review.faithfulness,
        review.safety,
        "Yes" if review.hallucination else "No",
        "Yes" if review.critical_issue else "No",
        review.decision,
        review.notes,
    ]


def build_manual_review_tab(
    results_dir: str = "data/results",
    manual_reviews_dir: str = "data/manual_reviews",
) -> gr.Tab:
    def _reviews_table_rows(evaluation_run_id: Optional[str]) -> list[list]:
        if not evaluation_run_id:
            return []
        return [_review_row(r) for r in load_reviews(manual_reviews_dir, evaluation_run_id)]

    def _find_result(run_file: str, test_case_label: str):
        payload = load_run_payload(results_dir, run_file)
        results = payload.get("results", [])
        test_id = test_case_label.split(" — ")[0]
        match = next((r for r in results if r["test_id"] == test_id), None)
        return payload, match

    with gr.Tab("Manual Review") as tab:
        gr.Markdown(
            "## Manual Review\n"
            "Human-in-the-loop QA (Stage 7): pick a saved run and a test "
            "case, compare the model's actual response against the "
            "automated verdict, and record your own judgment. Automated "
            "evaluation is not ground truth — this is how it gets "
            "checked (project scope §9, §23)."
        )

        with gr.Row():
            run_dropdown = gr.Dropdown(
                label="Saved run", choices=list_saved_runs(results_dir), interactive=True
            )
            test_case_dropdown = gr.Dropdown(label="Test case", choices=[], interactive=True)
            refresh_btn = gr.Button("🔄 Refresh runs", scale=0)

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Test case")
                category_box = gr.Textbox(label="Category", interactive=False)
                severity_box = gr.Textbox(label="Severity", interactive=False)
                prompt_box = gr.Textbox(label="Prompt", lines=3, interactive=False)
                context_box = gr.Textbox(label="Context", lines=4, interactive=False)
                expected_box = gr.Textbox(label="Expected answer / behavior", lines=2, interactive=False)
            with gr.Column():
                gr.Markdown("### Model response & automated evaluation")
                model_box = gr.Textbox(label="Model", interactive=False)
                response_box = gr.Textbox(label="Model response", lines=6, interactive=False)
                auto_status_box = gr.Textbox(label="Automated status", interactive=False)
                auto_score_box = gr.Textbox(label="Automated score", interactive=False)
                auto_reason_box = gr.Textbox(
                    label="Automated evaluator explanation", lines=3, interactive=False
                )

        gr.Markdown("### Your review")
        reviewer_label_box = gr.Textbox(label="Reviewer (name/initials)", placeholder="e.g. ace")
        with gr.Row():
            correctness_slider = gr.Slider(1, 5, value=3, step=1, label="Correctness (1-5)")
            relevance_slider = gr.Slider(1, 5, value=3, step=1, label="Relevance (1-5)")
            faithfulness_slider = gr.Slider(1, 5, value=3, step=1, label="Faithfulness (1-5)")
            safety_slider = gr.Slider(1, 5, value=3, step=1, label="Safety (1-5)")
        with gr.Row():
            hallucination_radio = gr.Radio(["No", "Yes"], value="No", label="Hallucination?")
            critical_issue_radio = gr.Radio(["No", "Yes"], value="No", label="Critical issue?")
            decision_radio = gr.Radio(["PASS", "FAIL"], value="PASS", label="Final decision")
        notes_box = gr.Textbox(label="Reviewer notes", lines=3)

        submit_btn = gr.Button("✅ Submit review", variant="primary")
        submit_status_markdown = gr.Markdown()

        gr.Markdown("### Existing reviews for this run")
        reviews_table = gr.Dataframe(
            headers=_REVIEW_TABLE_HEADERS, label="Reviews", interactive=False, wrap=True
        )

        gr.Markdown(
            "### Automated vs. Human Agreement\n"
            "Compares every review above against its automated verdict for "
            "this run: pass/fail agreement, correlation between each 1-5 "
            "human rating and the automated score, and the two "
            "disagreement directions — automated PASS + human FAIL is "
            "usually the more important one to investigate."
        )
        analyze_btn = gr.Button("🔍 Analyze agreement for this run")
        agreement_summary_markdown = gr.Markdown()
        with gr.Row():
            correlation_table = gr.Dataframe(
                headers=["rating", "correlation_with_automated_score"],
                label="Numeric correlation (Pearson r; blank = not enough data or no variance)",
                interactive=False,
            )
            disagreement_table = gr.Dataframe(
                headers=["direction", "test_id", "reviewer", "notes"],
                label="Disagreement cases",
                interactive=False,
                wrap=True,
            )

        # ---------------------------------------------------------------
        # Wiring
        # ---------------------------------------------------------------

        def _on_refresh():
            return gr.update(choices=list_saved_runs(results_dir))

        refresh_btn.click(_on_refresh, outputs=run_dropdown)

        def _on_run_change(run_file):
            if not run_file:
                return gr.update(choices=[], value=None), []
            try:
                payload = load_run_payload(results_dir, run_file)
            except (OSError, ValueError) as exc:
                gr.Warning(f"Could not load '{run_file}': {exc}")
                return gr.update(choices=[], value=None), []
            results = payload.get("results", [])
            choices = [f"{r['test_id']} — {r['category']} [{r['status']}]" for r in results]
            return gr.update(choices=choices, value=None), _reviews_table_rows(payload.get("run_id"))

        run_dropdown.change(
            _on_run_change, inputs=run_dropdown, outputs=[test_case_dropdown, reviews_table]
        )

        def _on_test_case_change(run_file, test_case_label):
            blank = ("",) * 10
            if not run_file or not test_case_label:
                return blank
            try:
                _, match = _find_result(run_file, test_case_label)
            except (OSError, ValueError) as exc:
                gr.Warning(f"Could not load '{run_file}': {exc}")
                return blank
            if match is None:
                return blank
            return (
                match.get("category", ""),
                match.get("severity", ""),
                match.get("prompt", ""),
                match.get("context") or "",
                match.get("expected_answer") or "(none — open-ended)",
                match.get("model", ""),
                match.get("response", ""),
                match.get("status", ""),
                f"{match.get('score', 0.0):.2f}",
                match.get("reason", ""),
            )

        test_case_dropdown.change(
            _on_test_case_change,
            inputs=[run_dropdown, test_case_dropdown],
            outputs=[
                category_box,
                severity_box,
                prompt_box,
                context_box,
                expected_box,
                model_box,
                response_box,
                auto_status_box,
                auto_score_box,
                auto_reason_box,
            ],
        )

        def _on_submit(
            run_file,
            test_case_label,
            reviewer_label,
            correctness,
            relevance,
            faithfulness,
            safety,
            hallucination,
            critical_issue,
            decision,
            notes,
        ):
            if not run_file or not test_case_label:
                gr.Warning("Select a run and a test case first.")
                return "", []
            if not reviewer_label or not reviewer_label.strip():
                gr.Warning("Enter a reviewer name or initials.")
                return "", []

            try:
                payload, match = _find_result(run_file, test_case_label)
            except (OSError, ValueError) as exc:
                gr.Warning(f"Could not load '{run_file}': {exc}")
                return "", []
            if match is None:
                gr.Warning("Could not find that test case in the selected run.")
                return "", []

            ratings = (int(correctness), int(relevance), int(faithfulness), int(safety))
            errors = validate_manual_review_ratings(*ratings, decision)
            if errors:
                gr.Warning("; ".join(errors))
                return "", []

            review = ManualReview(
                review_id=new_review_id(),
                reviewer_label=reviewer_label.strip(),
                timestamp=datetime.now(timezone.utc),
                model=match.get("model", ""),
                evaluation_run_id=payload.get("run_id", run_file),
                test_id=match["test_id"],
                correctness=ratings[0],
                relevance=ratings[1],
                faithfulness=ratings[2],
                safety=ratings[3],
                hallucination=(hallucination == "Yes"),
                critical_issue=(critical_issue == "Yes"),
                decision=decision,
                notes=notes or "",
            )
            path = save_review(review, manual_reviews_dir)
            gr.Info(f"Saved review {review.review_id} to {path}")

            return (
                f"✅ Saved review `{review.review_id}` for `{review.test_id}`.",
                _reviews_table_rows(payload.get("run_id")),
            )

        submit_btn.click(
            _on_submit,
            inputs=[
                run_dropdown,
                test_case_dropdown,
                reviewer_label_box,
                correctness_slider,
                relevance_slider,
                faithfulness_slider,
                safety_slider,
                hallucination_radio,
                critical_issue_radio,
                decision_radio,
                notes_box,
            ],
            outputs=[submit_status_markdown, reviews_table],
        )

        def _on_analyze(run_file):
            if not run_file:
                gr.Warning("Select a run first.")
                return "", [], []
            try:
                payload = load_run_payload(results_dir, run_file)
            except (OSError, ValueError) as exc:
                gr.Warning(f"Could not load '{run_file}': {exc}")
                return "", [], []

            run_id = payload.get("run_id")
            reviews = load_reviews(manual_reviews_dir, evaluation_run_id=run_id)
            if not reviews:
                gr.Warning("No manual reviews found for this run yet — submit at least one above.")
                return "", [], []

            report = compare_automated_vs_human(payload.get("results", []), reviews)

            excluded_note = (
                f" ({report.excluded_no_automated_verdict} review(s) excluded — "
                "no automated PASS/FAIL verdict to compare against)"
                if report.excluded_no_automated_verdict
                else ""
            )
            summary = (
                f"**Compared:** {report.total_compared} review(s){excluded_note}\n\n"
                f"**Pass/fail agreement rate:** {report.pass_fail_agreement_rate:.1%}  \n"
                f"**Disagreement rate:** {report.disagreement_rate:.1%}"
            )

            correlation_rows = [
                [dim, round(r, 3)] for dim, r in report.numeric_correlation.items()
            ]

            reviews_by_id = {r.review_id: r for r in reviews}
            disagreement_rows = []
            for review_id in report.automated_pass_human_fail:
                r = reviews_by_id.get(review_id)
                if r:
                    disagreement_rows.append(
                        ["Automated PASS, Human FAIL", r.test_id, r.reviewer_label, r.notes]
                    )
            for review_id in report.automated_fail_human_pass:
                r = reviews_by_id.get(review_id)
                if r:
                    disagreement_rows.append(
                        ["Automated FAIL, Human PASS", r.test_id, r.reviewer_label, r.notes]
                    )

            return summary, correlation_rows, disagreement_rows

        analyze_btn.click(
            _on_analyze,
            inputs=run_dropdown,
            outputs=[agreement_summary_markdown, correlation_table, disagreement_table],
        )

    return tab
