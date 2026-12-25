"""Dataset discovery, process-local caching, and bounded read-only inspection."""

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd


class DatasetStore:
    METHODS = frozenset({"head", "tail", "describe", "info", "missing_values"})

    # Set the CSV directory, file size limit, and empty dataset cache.
    def __init__(self, data_dir: Path, max_bytes: int = 25_000_000):
        """Set the allowed CSV directory and size limit, and create an empty process-local cache."""
        self.root = data_dir.resolve()
        self.max_bytes = max_bytes
        self._cache = {}

    # Resolve a CSV path and ensure it stays inside the data directory.
    def path_for(self, file_name: str) -> Path:
        """Resolve a CSV path and reject files outside the configured directory, including symlinks."""
        path = (self.root / file_name).resolve()
        if path.parent != self.root or path.suffix.lower() != ".csv":
            raise ValueError("Use a CSV file directly inside the configured data directory.")
        return path

    # List the CSV files available directly inside the data directory.
    def list_files(self) -> list[str]:
        """Return sorted CSV filenames directly inside the allowed directory, excluding external links."""
        if not self.root.exists():
            return []
        return sorted(
            p.name
            for p in self.root.glob("*.csv")
            if p.is_file() and p.resolve().parent == self.root
        )

    # Load a CSV and refresh its cached DataFrame when the file changes.
    def load(self, file_name: str) -> pd.DataFrame:
        """Read a size-checked CSV, reusing cached data until its file size or modification time changes."""
        path = self.path_for(file_name)
        stat = path.stat()
        if stat.st_size > self.max_bytes:
            raise ValueError("CSV exceeds the 25 MB input limit.")
        fingerprint = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get(path)
        if cached is None or cached[0] != fingerprint:
            frame = pd.read_csv(path)
            if frame.empty:
                raise ValueError("CSV has no data rows.")
            self._cache[path] = (fingerprint, frame)
        return self._cache[path][1]

    # Cache the requested datasets and report their row counts.
    def preload(self, file_names: list[str]) -> dict:
        """Load each requested CSV into the shared cache and return its row count."""
        return {name: {"rows": len(self.load(name))} for name in file_names}

    # Collect dataset dimensions, column types, and missing-value counts.
    def summary(self, file_name: str) -> dict:
        """Return bounded column metadata, missing counts, and distinct counts for a dataset."""
        df = self.load(file_name)
        cols = list(df.columns[:60])
        return {
            "file_name": file_name,
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": cols,
            "data_types": {c: str(df[c].dtype) for c in cols},
            "missing_values": {c: int(df[c].isna().sum()) for c in cols},
            "unique_values": {c: int(df[c].nunique()) for c in cols},
            "columns_truncated": len(df.columns) > len(cols),
        }

    # Run an allowed read-only inspection and limit the output length.
    def inspect(self, file_name: str, method: str = "head") -> str:
        """Run an allowed read-only inspection and return a size-limited textual result."""
        if method not in self.METHODS:
            raise ValueError(f"Allowed methods: {', '.join(sorted(self.METHODS))}.")
        df = self.load(file_name)
        if method == "info":
            buffer = StringIO()
            df.info(buf=buffer)
            result = buffer.getvalue()
        elif method == "missing_values":
            result = df.isna().sum().to_string()
        elif method == "describe":
            result = df.describe(include="all").to_string()
        else:
            result = getattr(df, method)(5).to_string(index=False)
        # Values and names may be untrusted CSV content; prompts treat them as data.
        return result if len(result) <= 12000 else result[:12000] + "\n[Output truncated]"

    # Validate the dataset and separate features from the target column.
    def training_data(self, file_name: str, target: str):
        """Validate the target and feature data, then return separate feature and target copies."""
        df = self.load(file_name)
        if target not in df:
            raise ValueError(f"Unknown target column: {target}.")
        if df[target].isna().any():
            raise ValueError("Target contains missing values; clean it before evaluation.")
        X, y = df.drop(columns=[target]).copy(), df[target].copy()
        if X.shape[1] == 0 or len(df) < 10:
            raise ValueError("Evaluation needs at least one feature and 10 rows.")
        numeric = X.select_dtypes(include="number").columns
        if np.isinf(X[numeric].to_numpy(dtype=float)).any():
            raise ValueError("Features contain infinite values.")
        return X, y
