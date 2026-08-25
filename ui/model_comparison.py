"""
Model Comparison tab (project scope section 26.5, section 18).

Side-by-side comparison of local models: quality, safety, consistency,
latency, production score, and a transparent recommendation of trade-offs.
"""

import gradio as gr


def build_model_comparison_tab() -> gr.Tab:
    """TODO (Phase 9): render a comparison table across models evaluated
    with the same test suite, sourced from MLflow run history.
    """
    with gr.Tab("Model Comparison") as tab:
        gr.Markdown("_Not yet implemented._")
    return tab
