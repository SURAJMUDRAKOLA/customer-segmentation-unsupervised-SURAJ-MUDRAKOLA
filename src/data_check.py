from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

try:
    from .utils import safe_write_text
except ImportError:
    from utils import safe_write_text


def write_dataset_report(data_path: str, output_path: str) -> None:
    df = pd.read_csv(data_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = ["--- SHAPE ---", str(df.shape), "", "--- HEAD ---", df.head(3).to_string(), ""]

    info_buffer = io.StringIO()
    df.info(buf=info_buffer)
    lines.extend(["--- INFO ---", info_buffer.getvalue().strip(), "", "--- NULL COUNTS ---"])
    lines.append(df.isnull().sum().to_string())
    lines.extend(["", "--- UNIQUE VALUES (CATEGORICAL) ---"])

    for col in df.select_dtypes(include=["object"]).columns:
        lines.append(f"{col}: {df[col].nunique()} unique values")

    safe_write_text("\n".join(lines), target)
