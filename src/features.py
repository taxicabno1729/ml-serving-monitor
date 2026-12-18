"""Feature encoding: one-hot categoricals + standardised numeric columns.

Everything needed to reproduce the encoding (category levels, means, stds) is
fitted on the training split and stored in the model artifact, so serving and
training always agree on column order and scaling.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@dataclass
class Encoder:
    categories: dict[str, list[str]]
    means: np.ndarray
    stds: np.ndarray
    feature_names: list[str]

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Encoder":
        categories = {
            c: sorted(df[c].astype(str).unique().tolist()) for c in CATEGORICAL_FEATURES
        }
        design = cls._design(df, categories)
        means = design.mean(axis=0)
        stds = design.std(axis=0, ddof=0)
        stds = np.where(stds == 0, 1.0, stds)
        names = cls._names(categories)
        return cls(categories=categories, means=means, stds=stds, feature_names=names)

    @staticmethod
    def _names(categories: dict[str, list[str]]) -> list[str]:
        names: list[str] = []
        for col in CATEGORICAL_FEATURES:
            names.extend([f"{col}={lvl}" for lvl in categories[col]])
        names.extend(NUMERIC_FEATURES)
        return names

    @staticmethod
    def _design(df: pd.DataFrame, categories: dict[str, list[str]]) -> np.ndarray:
        cols: list[np.ndarray] = []
        for col in CATEGORICAL_FEATURES:
            vals = df[col].astype(str).to_numpy()
            for lvl in categories[col]:
                cols.append((vals == lvl).astype(float))
        for col in NUMERIC_FEATURES:
            cols.append(df[col].astype(float).to_numpy())
        return np.column_stack(cols)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        design = self._design(df, self.categories)
        return (design - self.means) / self.stds

    def transform_records(self, records: list[dict]) -> np.ndarray:
        return self.transform(pd.DataFrame(records))
