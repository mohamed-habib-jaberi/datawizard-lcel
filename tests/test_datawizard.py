import json

import numpy as np
import pandas as pd
import pytest
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from datawizard.agents import run_executor, run_manual
from datawizard.chains import create_summary_chain
from datawizard.cli import main
from datawizard.config import Settings
from datawizard.datasets import DatasetStore
from datawizard.modeling import evaluate
from datawizard.tools import build_tools


# Create a temporary CSV fixture with mixed types and missing values.
@pytest.fixture
def store(tmp_path):
    """Create a temporary mixed-type CSV with missing features for isolated dataset and modeling tests."""
    frame = pd.DataFrame(
        {
            "age": [float(i) if i % 9 else np.nan for i in range(60)],
            "group": ["A", "B", None] * 20,
            "label": ["yes", "no"] * 30,
            "price": np.arange(60) * 2.5,
        }
    )
    frame.to_csv(tmp_path / "sample.csv", index=False)
    return DatasetStore(tmp_path)


# Check that dataset paths and symlinks cannot escape the data directory.
def test_store_bounds_paths_and_symlinks(store, tmp_path):
    """Verify that traversal, absolute external paths, and escaping symlinks cannot expose outside CSVs."""
    outside = tmp_path.parent / "outside.csv"
    outside.write_text("x\n1\n")
    with pytest.raises(ValueError):
        store.load("../outside.csv")
    with pytest.raises(ValueError):
        store.load(str(outside))
    (tmp_path / "link.csv").symlink_to(outside)
    with pytest.raises(ValueError):
        store.load("link.csv")
    assert store.list_files() == ["sample.csv"]


# Check cache reuse and automatic refresh after a CSV changes.
def test_cache_reloads_changed_file(store):
    """Verify that repeated reads reuse the cache and changed files refresh the stored DataFrame."""
    first = store.load("sample.csv")
    assert store.load("sample.csv") is first
    pd.DataFrame({"new": [1, 2]}).to_csv(store.root / "sample.csv", index=False)
    assert store.summary("sample.csv")["column_names"] == ["new"]
    assert store.load("sample.csv") is not first


# Check inspection output and rejection of unsupported DataFrame methods.
def test_inspection_is_read_only_and_info_is_captured(store):
    """Check captured pandas reports and reject DataFrame methods outside the inspection allowlist."""
    assert "Data columns" in store.inspect("sample.csv", "info")
    for method in ("to_csv", "drop", "__class__"):
        with pytest.raises(ValueError):
            store.inspect("sample.csv", method)
    assert "age" in store.inspect("sample.csv", "missing_values")
    assert store.summary("sample.csv")["missing_values"]["age"] > 0


# Check that oversized CSVs and datasets without rows are rejected.
def test_file_limits_and_empty_data(tmp_path):
    """Check that oversized files and CSVs without data rows are rejected."""
    (tmp_path / "big.csv").write_text("x\n12345\n")
    with pytest.raises(ValueError):
        DatasetStore(tmp_path, max_bytes=3).load("big.csv")
    (tmp_path / "empty.csv").write_text("x,y\n")
    with pytest.raises(ValueError):
        DatasetStore(tmp_path).load("empty.csv")


# Check reproducible evaluation with mixed features and missing values.
@pytest.mark.parametrize(
    "task,target,metric",
    [
        ("classification", "label", "accuracy"),
        ("regression", "price", "mean_squared_error"),
    ],
)
def test_evaluation_preprocesses_features_and_is_reproducible(store, task, target, metric):
    """Verify repeatable metrics and split sizes when modeling mixed features with missing values."""
    result = evaluate(store, "sample.csv", target, task)
    assert result == evaluate(store, "sample.csv", target, task)
    assert metric in result["metrics"]
    assert result["train_rows"] == 48
    assert result["test_rows"] == 12
    if task == "classification":
        assert 0 <= result["metrics"]["accuracy"] <= 1


# Check that modeling rejects missing or invalid target values.
def test_modeling_requires_valid_explicit_target(store):
    """Reject missing targets, nonnumeric regression targets, and targets containing missing values."""
    with pytest.raises(ValueError, match="Unknown target"):
        evaluate(store, "sample.csv", "unknown", "classification")
    with pytest.raises(ValueError, match="finite numeric"):
        evaluate(store, "sample.csv", "label", "regression")
    with pytest.raises(ValueError, match="missing"):
        evaluate(store, "sample.csv", "age", "regression")


# Check that tools share dataset state and report invalid requests.
def test_tools_share_store_and_return_errors(store):
    """Verify that the tool collection uses the dataset store and reports invalid inspection requests."""
    tools = {t.name: t for t in build_tools(store)}
    assert len(tools) == 6
    assert tools["list_csv_files"].invoke({}) == ["sample.csv"]
    tools["preload_datasets"].invoke({"file_names": ["sample.csv"]})
    result = tools["get_dataset_summaries"].invoke({"file_names": ["sample.csv"]})
    assert result[0]["rows"] == 60
    invalid = tools["call_dataframe_method"].invoke({"file_name": "sample.csv", "method": "to_csv"})
    assert "error" in invalid


class ToolModel(FakeMessagesListChatModel):
    # Simulate tool binding without sending requests to a model provider.
    def bind_tools(self, tools, **kwargs):
        """Accept tool binding in the scripted test model without making provider requests."""
        return self


# Prepare a scripted tool call followed by the final model answer.
def responses():
    """Provide a scripted file-list tool request followed by a final answer for agent-loop tests."""
    return [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "list_csv_files", "args": {}, "id": "call-1", "type": "tool_call"},
            ],
        ),
        AIMessage(content="Found sample.csv."),
    ]


# Check that both agent modes execute the scripted tool call.
@pytest.mark.parametrize("run", [run_executor, run_manual])
def test_real_tool_loop_with_scripted_model(store, run):
    """Verify that each orchestration mode executes the requested tool and returns its observed result."""
    result = run(ToolModel(responses=responses()), build_tools(store), "List files")
    assert result["answer"] == "Found sample.csv."
    assert result["steps"][0]["result"] == ["sample.csv"]


# Check that manual tool results keep the original call identifier.
def test_manual_returns_matching_tool_call_id(store):
    """Verify that the manual loop pairs the observation with the original tool-call identifier."""

    class InspectModel(ToolModel):
        # Inspect the tool response before returning the next scripted message.
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            """Inspect the returned tool message before producing the next scripted model response."""
            if self.i == 1:
                assert messages[-1].tool_call_id == "call-1"
                assert json.loads(messages[-1].content) == ["sample.csv"]
            return super()._generate(messages, stop, run_manager, **kwargs)

    run_manual(InspectModel(responses=responses()), build_tools(store), "List")


# Check unknown-tool errors and enforcement of the manual iteration limit.
def test_manual_handles_unknown_tools_and_iteration_cap(store):
    """Check that unknown tools return errors and unfinished manual loops stop at the configured limit."""
    bad = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "unknown",
                "args": {},
                "id": "bad",
                "type": "tool_call",
            }
        ],
    )
    result = run_manual(
        ToolModel(responses=[bad, AIMessage(content="Unavailable")]), build_tools(store), "Try tool"
    )
    assert "error" in result["steps"][0]["result"]
    with pytest.raises(RuntimeError, match="MAX_ITERATIONS"):
        run_manual(ToolModel(responses=[bad]), build_tools(store), "Try tool", 2)


# Check that the LCEL prompt contains metadata from the actual CSV.
def test_lcel_receives_real_metadata(store):
    """Verify that the LCEL model input includes metadata read from the actual test CSV."""

    class ContextModel(FakeListLLM):
        # Inspect the dataset metadata in the prompt before returning scripted text.
        def _call(self, prompt, **kwargs):
            """Check the prepared prompt for expected dataset metadata before returning scripted text."""
            assert "sample.csv" in prompt
            assert '"rows": 60' in prompt
            assert '"column_names"' in prompt
            return super()._call(prompt, **kwargs)

    chain = create_summary_chain(ContextModel(responses=["A dataset with 60 rows."]), store)
    assert (
        chain.invoke({"file_name": "sample.csv", "question": "Describe"})
        == "A dataset with 60 rows."
    )


# Check offline CLI inspection and errors for missing model settings.
def test_cli_offline_and_missing_key(store, monkeypatch, capsys):
    """Verify offline CLI inspection and a clear failure when required model settings are absent."""
    assert main(["--data-dir", str(store.root), "inspect", "sample.csv"]) == 0
    assert json.loads(capsys.readouterr().out)["rows"] == 60
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_MODEL", "")
    assert main(["--data-dir", str(store.root), "ask", "List"]) == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err


# Check that an invalid agent iteration limit is rejected.
def test_iteration_configuration(monkeypatch):
    """Reject an agent iteration limit outside the supported configuration range."""
    monkeypatch.setenv("MAX_ITERATIONS", "0")
    with pytest.raises(ValueError):
        Settings.from_env()
