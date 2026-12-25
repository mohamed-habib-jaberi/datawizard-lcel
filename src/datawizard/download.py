"""Download the two public example datasets used by DataWizard."""

import os
import tempfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

URLS = {
    "regression-dataset.csv": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/N0CceRlquaf9q85PK759WQ/regression-dataset.csv",
    "classification-dataset.csv": "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/7J73m6Nsz-vmojwab91gMA/classification-dataset.csv",
}


# Download and validate sample CSVs while preserving existing files.
def download_samples(data_dir: Path) -> dict:
    """Download and validate the public CSV samples, retaining existing files and reporting status."""
    data_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, url in URLS.items():
        target = data_dir / name
        if target.exists():
            status[name] = "already exists; not overwritten"
            continue
        with urlopen(url, timeout=60) as response:
            content = response.read(25_000_001)
        if len(content) > 25_000_000:
            raise ValueError("Sample download exceeds 25 MB.")
        fd, temporary = tempfile.mkstemp(dir=data_dir, suffix=".csv")
        try:
            with os.fdopen(fd, "wb") as output:
                output.write(content)
            frame = pd.read_csv(temporary)
            if frame.empty:
                raise ValueError(f"Downloaded sample is empty: {name}")
            os.replace(temporary, target)
            status[name] = {"rows": len(frame), "columns": len(frame.columns)}
        finally:
            Path(temporary).unlink(missing_ok=True)
    return status
