import pandas as pd
import numpy as np
from typing import List, Optional

class MLFeatureEngineer:
    @staticmethod
    def extract_date_features(df: pd.DataFrame, date_cols: List[str]) -> pd.DataFrame:
        """
        Extends datetime columns into multiple features (year, month, day, dayofweek, is_weekend).
        """
        df_out = df.copy()
        for col in date_cols:
            if col in df_out.columns:
                try:
                    df_out[col] = pd.to_datetime(df_out[col])
                    df_out[f"{col}_year"] = df_out[col].dt.year
                    df_out[f"{col}_month"] = df_out[col].dt.month
                    df_out[f"{col}_day"] = df_out[col].dt.day
                    df_out[f"{col}_dayofweek"] = df_out[col].dt.dayofweek
                    df_out[f"{col}_is_weekend"] = df_out[col].dt.dayofweek.isin([5, 6]).astype(int)
                    # Drop original date column
                    df_out = df_out.drop(columns=[col])
                except Exception:
                    # If conversion fails, keep original
                    pass
        return df_out

    @staticmethod
    def create_polynomial_features(df: pd.DataFrame, cols: List[str], degree: int = 2) -> pd.DataFrame:
        """
        Create polynomial features for selected numerical columns (squares/cubes).
        """
        df_out = df.copy()
        for col in cols:
            if col in df_out.columns and pd.api.types.is_numeric_dtype(df_out[col]):
                for d in range(2, degree + 1):
                    df_out[f"{col}_pow_{d}"] = df_out[col] ** d
        return df_out

    @staticmethod
    def create_interaction_features(df: pd.DataFrame, col_pairs: List[tuple]) -> pd.DataFrame:
        """
        Create interaction features (multiplication/division) for column pairs.
        """
        df_out = df.copy()
        for col1, col2 in col_pairs:
            if col1 in df_out.columns and col2 in df_out.columns:
                if pd.api.types.is_numeric_dtype(df_out[col1]) and pd.api.types.is_numeric_dtype(df_out[col2]):
                    # Multiplication
                    df_out[f"{col1}_x_{col2}"] = df_out[col1] * df_out[col2]
                    # Division (avoiding divide by zero)
                    epsilon = 1e-6
                    df_out[f"{col1}_div_{col2}"] = df_out[col1] / (df_out[col2] + epsilon)
        return df_out

    @staticmethod
    def apply_log_transform(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
        """
        Apply log(x + 1) transform to reduce skewness of numerical columns.
        """
        df_out = df.copy()
        for col in cols:
            if col in df_out.columns and pd.api.types.is_numeric_dtype(df_out[col]):
                # Make sure values are >= 0 for log1p
                min_val = df_out[col].min()
                if min_val < 0:
                    shifted = df_out[col] - min_val + 1
                    df_out[f"{col}_log"] = np.log1p(shifted)
                else:
                    df_out[f"{col}_log"] = np.log1p(df_out[col])
        return df_out

    @staticmethod
    def apply_binning(df: pd.DataFrame, col: str, bins: int = 5, strategy: str = "uniform") -> pd.DataFrame:
        """
        Bin continuous numerical columns into categorical ranges.
        Strategy: "uniform" (equal width), "quantile" (equal frequency)
        """
        df_out = df.copy()
        if col in df_out.columns and pd.api.types.is_numeric_dtype(df_out[col]):
            try:
                if strategy == "uniform":
                    df_out[f"{col}_binned"] = pd.cut(df_out[col], bins=bins, labels=False)
                elif strategy == "quantile":
                    df_out[f"{col}_binned"] = pd.qcut(df_out[col], q=bins, labels=False, duplicates="drop")
            except Exception:
                pass
        return df_out
