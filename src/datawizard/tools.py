"""Six data analysis tools bound to a shared DatasetStore."""

from langchain_core.tools import tool

from .datasets import DatasetStore
from .modeling import evaluate


# Create the six LangChain tools around a shared dataset store.
def build_tools(store: DatasetStore):
    """Create six LangChain tools that share the supplied dataset store and its cache."""

    # Execute a dataset operation and turn expected errors into tool results.
    def run(fn, *args):
        """Execute a data operation and convert expected input or file errors into tool-readable results."""
        try:
            return fn(*args)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            return {"error": str(exc)}

    # Expose the available CSV filenames to the agent.
    @tool
    def list_csv_files() -> list[str]:
        """List CSV file names inside the configured data directory."""
        return store.list_files()

    # Load the requested CSVs into the shared cache.
    @tool
    def preload_datasets(file_names: list[str]) -> dict:
        """Load named CSV files into the process-local cache and return their row counts."""
        return run(store.preload, file_names)

    # Return metadata summaries for the requested CSVs.
    @tool
    def get_dataset_summaries(file_names: list[str]) -> list[dict]:
        """Return shapes, columns, types, missing counts, and unique counts for named CSV files."""
        return [run(store.summary, name) for name in file_names]

    # Expose a bounded read-only DataFrame inspection to the agent.
    @tool
    def call_dataframe_method(file_name: str, method: str) -> str | dict:
        """Inspect a CSV with head, tail, describe, info, or missing_values. Read-only, bounded output."""
        return run(store.inspect, file_name, method)

    # Evaluate classification with the selected target and return accuracy.
    @tool
    def evaluate_classification_dataset(file_name: str, target_column: str) -> dict:
        """Evaluate random forest classification with a user-specified target; return holdout accuracy."""
        return run(evaluate, store, file_name, target_column, "classification")

    # Evaluate regression with the selected target and return R2 and MSE.
    @tool
    def evaluate_regression_dataset(file_name: str, target_column: str) -> dict:
        """Evaluate random forest regression with a user-specified numeric target; return R² and MSE."""
        return run(evaluate, store, file_name, target_column, "regression")

    return [
        list_csv_files,
        preload_datasets,
        get_dataset_summaries,
        call_dataframe_method,
        evaluate_classification_dataset,
        evaluate_regression_dataset,
    ]
