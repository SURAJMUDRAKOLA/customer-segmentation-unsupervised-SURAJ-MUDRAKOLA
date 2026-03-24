from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_parent(path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _warn_locked_file(target: Path) -> None:
    print(f"Warning: could not overwrite locked file, keeping existing output: {target}")


def safe_write_dataframe(df: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    target = ensure_parent(path)
    try:
        df.to_csv(target, index=False, **kwargs)
    except PermissionError:
        if target.exists():
            _warn_locked_file(target)
        else:
            raise
    return target


def safe_write_json(payload: dict, path: str | Path) -> Path:
    target = ensure_parent(path)
    try:
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except PermissionError:
        if target.exists():
            _warn_locked_file(target)
        else:
            raise
    return target


def safe_write_text(text: str, path: str | Path) -> Path:
    target = ensure_parent(path)
    try:
        target.write_text(text, encoding="utf-8")
    except PermissionError:
        if target.exists():
            _warn_locked_file(target)
        else:
            raise
    return target


def safe_save_plot(path: str | Path, dpi: int = 200, **kwargs) -> Path:
    target = ensure_parent(path)
    try:
        plt.savefig(target, dpi=dpi, **kwargs)
    except PermissionError:
        if target.exists():
            _warn_locked_file(target)
        else:
            raise
    return target


def apply_pca_and_visualize(
    df: pd.DataFrame,
    feature_cols: list[str],
    cluster_col: str,
    plot_path: str | Path,
    sample_size: int = 50000,
    title: str | None = None,
) -> pd.DataFrame:
    """
    Apply PCA and save a 2D cluster visualization.
    """
    print(f"Applying PCA for {cluster_col}...")

    if len(df) > sample_size:
        sampled = df.sample(n=sample_size, random_state=42).copy()
    else:
        sampled = df.copy()

    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(sampled[feature_cols])
    sampled["PCA1"] = components[:, 0]
    sampled["PCA2"] = components[:, 1]

    ensure_parent(plot_path)
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        data=sampled,
        x="PCA1",
        y="PCA2",
        hue=cluster_col,
        palette="tab10",
        alpha=0.65,
        s=28,
        linewidth=0,
    )
    plt.title(title or f"PCA Projection for {cluster_col}")
    plt.xlabel(f"PCA1 ({pca.explained_variance_ratio_[0]:.2%} variance)")
    plt.ylabel(f"PCA2 ({pca.explained_variance_ratio_[1]:.2%} variance)")
    plt.tight_layout()
    safe_save_plot(plot_path, dpi=200)
    plt.close()

    return sampled
