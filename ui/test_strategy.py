"""
Test Strategy & Risk Assessment tab - QA methodology Stage 1.

Read-only view of config/test_strategy.yaml: for every capability under
test, what can go wrong, how severe, what's the impact, and how it's
evaluated - decided before any test suite runs, not derived after the
fact. Also cross-checks the risk assessment against the actual shipped
test suites so the two can't silently drift apart.
"""

from pathlib import Path

import gradio as gr

from src.qa.test_runner import list_test_suites, load_test_suite
from src.qa.test_strategy import check_test_strategy_coverage, load_test_strategy


def build_test_strategy_tab(
    test_strategy_path: str = "config/test_strategy.yaml",
    test_suites_dir: str = "data/test_cases",
) -> gr.Tab:
    with gr.Tab("Test Strategy & Risk Assessment") as tab:
        gr.Markdown(
            "## Test Strategy & Risk Assessment\n"
            "Before running anything: what capability is under test, what "
            "can go wrong, how severe that failure is, what the impact "
            f"would be, and how it's evaluated. Defined in "
            f"`{test_strategy_path}` - edit that file to change this, no "
            "code required."
        )

        try:
            entries = load_test_strategy(test_strategy_path)
        except (FileNotFoundError, ValueError) as exc:
            gr.Markdown(f"⚠️ Could not load test strategy: {exc}")
            return tab

        table_rows = [
            [
                e.capability,
                e.severity,
                e.description.strip(),
                "\n".join(f"• {m}" for m in e.failure_modes),
                e.impact.strip(),
                e.evaluation_method.strip(),
            ]
            for e in entries
        ]
        gr.Dataframe(
            headers=["Capability", "Severity", "Description", "Failure Modes", "Impact", "Evaluation Method"],
            value=table_rows,
            label=f"{len(entries)} capabilities assessed",
            interactive=False,
            wrap=True,
        )

        # Cross-check against the categories that actually appear in the
        # shipped test suites (not just filenames), so the strategy can't
        # silently drift from what's actually tested.
        suite_categories: set[str] = set()
        coverage_error = None
        try:
            for suite_name in list_test_suites(test_suites_dir):
                cases = load_test_suite(
                    Path(test_suites_dir) / f"{suite_name}.jsonl", include_disabled=True
                )
                suite_categories.update(c.category for c in cases)
        except (FileNotFoundError, ValueError) as exc:
            coverage_error = str(exc)

        if coverage_error:
            gr.Markdown(f"⚠️ Could not check test-suite coverage: {coverage_error}")
        else:
            warnings = check_test_strategy_coverage(entries, sorted(suite_categories))
            if warnings:
                gr.Markdown("### ⚠️ Coverage gaps\n" + "\n".join(f"- {w}" for w in warnings))
            else:
                gr.Markdown(
                    f"✅ Every test suite category has a risk assessment entry, and vice versa "
                    f"({len(entries)} capabilities assessed, {len(suite_categories)} suite "
                    "categories covered)."
                )

    return tab
