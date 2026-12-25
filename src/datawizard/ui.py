"""Optional Gradio interface reusing the dataset, LCEL, and agent components."""

import html
import json
from functools import wraps

import pandas as pd
from openai import APIError

from .config import Settings
from .datasets import DatasetStore
from .modeling import evaluate


# Translate expected callback failures into short messages without provider payloads.
def display_errors(callback):
    """Keep user errors readable and API credentials out of Gradio error messages."""

    # Preserve callback signatures while converting known failures to UI notifications.
    @wraps(callback)
    def wrapped(*args, **kwargs):
        """Execute a callback or raise a sanitized Gradio error."""
        import gradio as gr

        try:
            return callback(*args, **kwargs)
        except APIError as exc:
            body = exc.body if isinstance(exc.body, dict) else {}
            error = body.get("error", body)
            code = error.get("code") if isinstance(error, dict) else None
            if code in ("credit_balance_exhausted", "insufficient_quota"):
                message = "API credit is exhausted. Check the API organization's credit balance."
            else:
                message = (
                    f"Model request failed ({type(exc).__name__}). Check API access and quota."
                )
            raise gr.Error(message) from None
        except (ValueError, OSError, TypeError, RuntimeError, KeyError) as exc:
            raise gr.Error(str(exc)) from None

    return wrapped


class UIController:
    # Create one dataset store for the running local interface without starting a model.
    def __init__(self, data_dir=None):
        """Prepare configuration and shared CSV access for serialized UI callbacks."""
        self.settings = Settings.from_env(data_dir)
        self.store = DatasetStore(self.settings.data_dir)

    # Refresh the dataset choices while preserving the user's current selection.
    @display_errors
    def refresh(self, selected):
        """Return current CSV choices without loading a language model."""
        import gradio as gr

        names = self.store.list_files()
        selected = selected if selected in names else next(iter(names), None)
        return gr.Dropdown(choices=names, value=selected)

    # Return metadata and a bounded preview, plus the selected pandas report.
    @display_errors
    def inspect(self, file_name, method):
        """Inspect an existing CSV through DatasetStore's read-only API."""
        if not file_name:
            return {}, pd.DataFrame(), "Add CSV files to data/, then refresh the dataset list."
        summary = self.store.summary(file_name)
        preview = self.store.load(file_name).iloc[:5, :60].copy()
        report = (
            f"{summary['rows']:,} rows · {summary['columns']} columns · "
            "Preview: first 5 rows, up to 60 columns."
            if method == "summary"
            else self.store.inspect(file_name, method)
        )
        return summary, preview, report

    # Require explicit task and target choices before running a local baseline.
    @display_errors
    def evaluate(self, file_name, target, task):
        """Compute holdout metrics with the existing scikit-learn evaluation pipeline."""
        if not file_name:
            raise ValueError("Select a CSV dataset first.")
        if not target or not target.strip():
            raise ValueError("Enter the target column before evaluation.")
        return evaluate(self.store, file_name, target.strip(), task)

    # Run an LCEL summary or either agent mode and expose actual tool observations.
    @display_errors
    def ask(self, file_name, mode, question):
        """Start an independent LLM request using server-side configuration."""
        if not question or not question.strip() or len(question) > 4000:
            raise ValueError("Enter a question between 1 and 4,000 characters.")
        if mode not in ("LCEL summary", "AgentExecutor", "Manual tool loop"):
            raise ValueError("Select a supported execution mode.")
        if mode == "LCEL summary" and not file_name:
            raise ValueError("Select a CSV dataset for the metadata summary.")
        model = self.settings.create_model()
        if mode == "LCEL summary":
            from .chains import create_summary_chain

            answer = create_summary_chain(model, self.store).invoke(
                {"file_name": file_name, "question": question.strip()}
            )
            return answer, []
        from .agents import run_executor, run_manual
        from .tools import build_tools

        run = run_executor if mode == "AgentExecutor" else run_manual
        if file_name:
            question = f"Selected dataset: {file_name}\nUser question: {question.strip()}"
        result = run(model, build_tools(self.store), question, self.settings.max_iterations)
        answer = result["answer"]
        if not isinstance(answer, str):
            answer = json.dumps(answer, ensure_ascii=False, indent=2)
        return answer, result["steps"]


# Assemble the browser layout entirely in Python using Gradio Blocks.
def build_app(data_dir=None):
    """Create the local testing interface with the existing domain logic."""
    import gradio as gr

    controller = UIController(data_dir)
    names = controller.store.list_files()
    configured = bool(controller.settings.api_key and controller.settings.model)
    model_name = html.escape(controller.settings.model or "Not configured")
    with gr.Blocks(title="DataWizard · Local workspace", analytics_enabled=False) as app:
        gr.HTML(
            '<div id="hero"><span class="eyebrow">DATAWIZARD / LOCAL WORKSPACE</span>'
            "<h1>Explore your data. Understand every step.</h1>"
            "<p>Inspect a CSV, measure a baseline, or watch an agent use its tools.</p></div>"
        )
        with gr.Row():
            dataset = gr.Dropdown(
                names,
                value=next(iter(names), None),
                label="Dataset",
                scale=4,
                info="CSV files in your configured data directory.",
            )
            refresh = gr.Button("Refresh datasets", scale=1)
        with gr.Tabs():
            with gr.Tab("Inspect data"):
                gr.Markdown("### Know your dataset\nRead-only inspection. No API key required.")
                with gr.Row():
                    method = gr.Dropdown(
                        ["summary", *sorted(DatasetStore.METHODS)],
                        value="summary",
                        label="Inspection method",
                        scale=3,
                    )
                    inspect = gr.Button("Inspect dataset", variant="primary", scale=1)
                report = gr.Textbox(label="Inspection report", lines=5, interactive=False)
                preview = gr.Dataframe(label="First 5 rows · up to 60 columns", interactive=False)
                with gr.Accordion("Column metadata and missing values", open=False):
                    metadata = gr.JSON(label="Dataset metadata")
            with gr.Tab("Evaluate a model"):
                gr.Markdown(
                    "### Measure a local baseline\n"
                    "Random forest · 80/20 holdout split · fixed seed 42. No API key required."
                )
                with gr.Row():
                    target = gr.Textbox(
                        label="Target column",
                        placeholder="For the sample datasets, enter: target",
                    )
                    task = gr.Radio(
                        ["classification", "regression"],
                        value="classification",
                        label="Task",
                    )
                evaluate_button = gr.Button("Run evaluation", variant="primary")
                scores = gr.JSON(label="Measured results")
                gr.Markdown(
                    "Choose the target explicitly. These are holdout baseline scores. "
                    "Review identifier columns and potential data leakage before interpreting them."
                )
            with gr.Tab("Try LCEL & agents"):
                gr.Markdown(
                    "### Ask, execute, observe\n"
                    "Choose a fixed metadata pipeline or an agent that selects tools."
                )
                gr.HTML(
                    '<div class="model-status"><strong>Model configuration: '
                    + ("present" if configured else "incomplete")
                    + f"</strong> · {model_name}<br>"
                    "Configuration is not a connection or quota check. Credentials stay in .env.</div>"
                )
                mode = gr.Radio(
                    ["LCEL summary", "AgentExecutor", "Manual tool loop"],
                    value="LCEL summary",
                    label="Execution mode",
                )
                question = gr.Textbox(
                    label="Your question",
                    lines=3,
                    max_lines=6,
                    value="Describe the selected dataset's structure and missing values.",
                    placeholder="Ask a question about the available datasets…",
                )
                gr.Examples(
                    examples=[
                        ["Describe the selected dataset's structure and missing values."],
                        ["List the available datasets and describe their columns."],
                        [
                            "Evaluate classification on classification-dataset.csv with target column target."
                        ],
                    ],
                    inputs=question,
                )
                ask_button = gr.Button("Run question", variant="primary")
                answer = gr.Textbox(label="Answer", lines=8, interactive=False)
                steps = gr.JSON(label="Executed tool calls and results")
                gr.Markdown(
                    "LLM requests send your question and relevant metadata or tool results to the "
                    "provider and may incur API charges. Each run starts a new conversation; "
                    "the dataset cache is shared while this local server runs. "
                    "An LCEL summary returns no agent tool trace."
                )
        gr.Markdown(
            "**Getting started:** put CSV files in `data/`, refresh, and inspect a dataset."
        )
        options = {"concurrency_id": "datawizard", "concurrency_limit": 1}
        refresh.click(controller.refresh, dataset, dataset, api_name="refresh", **options)
        inspect.click(
            controller.inspect,
            [dataset, method],
            [metadata, preview, report],
            api_name="inspect",
            **options,
        )
        dataset.change(
            controller.inspect,
            [dataset, method],
            [metadata, preview, report],
            api_name=False,
            **options,
        )
        app.load(
            controller.inspect,
            [dataset, method],
            [metadata, preview, report],
            api_name=False,
            **options,
        )
        evaluate_button.click(
            controller.evaluate,
            [dataset, target, task],
            scores,
            api_name="evaluate",
            **options,
        )
        ask_button.click(
            controller.ask,
            [dataset, mode, question],
            [answer, steps],
            api_name="ask",
            **options,
        )
    return app


# Launch Gradio on loopback without creating a public sharing link.
def serve(data_dir=None, port=7860):
    """Start the optional interface; keep dependencies lazy for ordinary CLI commands."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ValueError(
            "Install the interface with: python -m pip install -r requirements-ui.txt"
        ) from exc
    app = build_app(data_dir)
    app.queue(default_concurrency_limit=1, max_size=16).launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        show_error=False,
        theme=gr.themes.Soft(font=["system-ui", "sans-serif"], primary_hue="teal"),
        css="""
        .gradio-container { max-width: 1180px !important; }
        #hero { padding: 30px 4px 24px; }
        #hero .eyebrow { color: #0f766e; font-size: 13px; font-weight: 700; letter-spacing: .12em; }
        #hero h1 { font-size: clamp(26px, 4vw, 40px); line-height: 1.15; margin: 14px 0; }
        #hero p { font-size: 17px; color: #526574; }
        .model-status { padding: 14px 18px; border-radius: 10px; background: #edf7f5; color: #244b47; }
        """,
    )
    return 0
