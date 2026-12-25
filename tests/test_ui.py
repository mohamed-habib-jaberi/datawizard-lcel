"""Offline checks for the optional Gradio interface and its domain integration."""

import httpx
import pandas as pd
import pytest
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from openai import RateLimitError

pytest.importorskip("gradio")
import gradio as gr

from datawizard.config import Settings
from datawizard.ui import UIController, build_app


# Build isolated sample data for UI inspection and local evaluation.
@pytest.fixture
def controller(tmp_path):
    """Create a UI controller backed by a temporary classification CSV."""
    pd.DataFrame({"feature": range(60), "label": [0, 1] * 30}).to_csv(
        tmp_path / "sample.csv", index=False
    )
    return UIController(str(tmp_path))


# Verify bounded previews and reuse of the existing CSV access rules.
def test_ui_inspection_and_path_restrictions(controller):
    """Check real metadata, captured pandas output, and rejected external paths."""
    summary, preview, report = controller.inspect("sample.csv", "summary")
    assert summary["rows"] == 60
    assert preview.shape == (5, 2)
    assert "60 rows" in report
    assert "Data columns" in controller.inspect("sample.csv", "info")[2]
    with pytest.raises(gr.Error, match="configured data directory"):
        controller.inspect("../outside.csv", "summary")
    assert controller.inspect(None, "summary")[0] == {}


# Verify that the UI requires an explicit target and returns measured scores.
def test_ui_local_evaluation(controller):
    """Exercise the actual preprocessing and random-forest pipeline through the callback."""
    with pytest.raises(gr.Error, match="target column"):
        controller.evaluate("sample.csv", "", "classification")
    result = controller.evaluate("sample.csv", "label", "classification")
    assert result["train_rows"] == 48
    assert result["test_rows"] == 12
    assert "accuracy" in result["metrics"]


class ToolModel(FakeMessagesListChatModel):
    # Accept the agent's tool binding while keeping model responses scripted.
    def bind_tools(self, tools, **kwargs):
        """Return this fake model without making provider requests."""
        return self


# Verify both real agent loops through the UI using scripted model responses.
@pytest.mark.parametrize("mode", ["AgentExecutor", "Manual tool loop"])
def test_ui_agent_tool_trace(controller, monkeypatch, mode):
    """Check that tool observations and the final answer reach the UI outputs."""
    model = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "list_csv_files", "args": {}, "id": "ui-call"}],
            ),
            AIMessage(content="Found sample.csv."),
        ]
    )
    monkeypatch.setattr(Settings, "create_model", lambda self: model)
    answer, steps = controller.ask("sample.csv", mode, "List the available datasets.")
    assert answer == "Found sample.csv."
    assert steps[0]["result"] == ["sample.csv"]


# Verify that the LCEL callback receives real CSV metadata before generation.
def test_ui_lcel_summary(controller, monkeypatch):
    """Check the pipeline output contract with a scripted text model."""
    monkeypatch.setattr(Settings, "create_model", lambda self: FakeListLLM(responses=["60 rows."]))
    assert controller.ask("sample.csv", "LCEL summary", "Describe the data.") == ("60 rows.", [])


# Verify that provider failures cannot expose sensitive payloads in the UI toast.
def test_ui_quota_error_is_sanitized(controller, monkeypatch):
    """Convert a realistic quota exception into a short actionable message."""

    # Simulate the provider rejecting an inference request with a private error body.
    def fail(self):
        """Raise a quota error without calling the real API."""
        raise RateLimitError(
            "PRIVATE_PROVIDER_PAYLOAD",
            response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com")),
            body={"error": {"code": "credit_balance_exhausted"}},
        )

    monkeypatch.setattr(Settings, "create_model", fail)
    with pytest.raises(gr.Error, match="API credit is exhausted") as error:
        controller.ask("sample.csv", "LCEL summary", "Describe the data.")
    assert "PRIVATE_PROVIDER_PAYLOAD" not in str(error.value)


# Verify that the actual Gradio layout registers the expected action endpoints.
def test_ui_builds_without_initializing_model(controller, monkeypatch):
    """Build the interface offline and check the callable browser actions."""
    monkeypatch.setattr(Settings, "create_model", lambda self: pytest.fail("Unexpected model call"))
    app = build_app(str(controller.store.root))
    assert app.title == "DataWizard · Local workspace"
    names = {dependency.get("api_name") for dependency in app.config["dependencies"]}
    assert {"refresh", "inspect", "evaluate", "ask"} <= names
