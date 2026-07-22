import os
import pandas as pd
import numpy as np
import json
from typing import Dict, Any, Tuple, List, Optional
from backend.app.core.config import settings
from backend.app.ml.preprocessing.preprocessing import MLPreprocessor

class DatasetService:
    @staticmethod
    def load_df(filepath: str) -> pd.DataFrame:
        if filepath.endswith(".csv"):
            return pd.read_csv(filepath)
        elif filepath.endswith((".xlsx", ".xls")):
            return pd.read_excel(filepath)
        elif filepath.endswith(".parquet"):
            return pd.read_parquet(filepath)
        else:
            raise ValueError("Unsupported file format. Use CSV, Excel, or Parquet.")

    @staticmethod
    def analyze_dataset(filepath: str) -> Dict[str, Any]:
        """
        Analyze dataset and return a JSON-serializable statistics summary.
        """
        df = DatasetService.load_df(filepath)
        rows, cols = df.shape
        mem_usage = int(df.memory_usage(deep=True).sum())
        
        missing_counts = df.isnull().sum().to_dict()
        missing_pcts = (df.isnull().sum() / rows * 100).round(2).to_dict()
        duplicates = int(df.duplicated().sum())

        # Auto-detect column types
        col_types = {}
        numerical_cols = []
        categorical_cols = []
        date_cols = []
        boolean_cols = []
        id_cols = []
        
        for col in df.columns:
            dtype = str(df[col].dtype)
            unique_count = df[col].nunique()
            
            # Simple heuristics for ID columns
            is_id = False
            if col.lower() in ["id", "uuid", "index", "pk"] or (unique_count == rows and "int" in dtype):
                is_id = True
                id_cols.append(col)
                
            if is_id:
                col_types[col] = "id"
            elif unique_count == 2 or dtype == "bool":
                boolean_cols.append(col)
                col_types[col] = "boolean"
            elif np.issubdtype(df[col].dtype, np.number):
                numerical_cols.append(col)
                col_types[col] = "numeric"
            elif "datetime" in dtype or col.lower().endswith(("_date", "_dt", "_time")):
                date_cols.append(col)
                col_types[col] = "datetime"
            else:
                categorical_cols.append(col)
                col_types[col] = "categorical"

        column_details = []
        for col in df.columns:
            unique_vals = df[col].dropna().unique().tolist()[:10]
            # Convert values to serializable types
            unique_vals = [x if isinstance(x, (int, float, str, bool)) else str(x) for x in unique_vals]
            
            details = {
                "name": col,
                "type": col_types[col],
                "missing": int(missing_counts[col]),
                "missing_pct": float(missing_pcts[col]),
                "unique_count": int(df[col].nunique()),
                "sample_values": unique_vals
            }
            # Numeric summaries
            if col_types[col] == "numeric":
                details.update({
                    "mean": float(df[col].mean()) if not df[col].dropna().empty else None,
                    "std": float(df[col].std()) if not df[col].dropna().empty else None,
                    "min": float(df[col].min()) if not df[col].dropna().empty else None,
                    "max": float(df[col].max()) if not df[col].dropna().empty else None,
                    "median": float(df[col].median()) if not df[col].dropna().empty else None,
                })
            column_details.append(details)

        # Health score assessment (0-100)
        health_deductions = 0
        health_warnings = []
        
        # Missing values impact
        total_cells = rows * cols
        total_missing = sum(missing_counts.values())
        missing_ratio = total_missing / total_cells if total_cells > 0 else 0
        if missing_ratio > 0.05:
            deduction = min(25, int(missing_ratio * 100))
            health_deductions += deduction
            health_warnings.append(f"Missing values represent {missing_ratio*100:.1f}% of total cells. (-{deduction} pts)")

        # Duplicates impact
        dup_ratio = duplicates / rows if rows > 0 else 0
        if dup_ratio > 0.02:
            deduction = min(20, int(dup_ratio * 100))
            health_deductions += deduction
            health_warnings.append(f"Duplicate rows represent {dup_ratio*100:.1f}% of the dataset. (-{deduction} pts)")

        # High cardinality and constant columns
        const_cols = [col for col in df.columns if df[col].nunique() <= 1 and rows > 1]
        if const_cols:
            deduction = min(15, len(const_cols) * 5)
            health_deductions += deduction
            health_warnings.append(f"Constant columns detected: {', '.join(const_cols)}. These carry zero information. (-{deduction} pts)")

        high_card_cols = [col for col in categorical_cols if df[col].nunique() > 100 and df[col].nunique() / rows > 0.3]
        if high_card_cols:
            deduction = min(15, len(high_card_cols) * 5)
            health_deductions += deduction
            health_warnings.append(f"High cardinality categorical columns: {', '.join(high_card_cols)}. Can lead to overfitting. (-{deduction} pts)")

        health_score = max(0.0, 100.0 - health_deductions)

        # Auto-recommend pipeline task type
        recommended_task = "clustering"
        target_candidate = None
        # Heuristics: if there is an ID column and multiple numeric/categorical features, check cardinality
        # If any target is selected, classify based on categories
        for col in df.columns:
            if col.lower() in ["target", "label", "class", "clicked", "churn", "price"]:
                target_candidate = col
                break

        if target_candidate:
            unique_target_count = df[target_candidate].nunique()
            if np.issubdtype(df[target_candidate].dtype, np.number) and unique_target_count > 15:
                recommended_task = "regression"
            else:
                recommended_task = "classification"
        else:
            # Fallback based on column distributions
            if len(numerical_cols) >= 2:
                recommended_task = "clustering"
            else:
                recommended_task = "classification"

        summary = {
            "rows": rows,
            "columns": cols,
            "memory_usage": mem_usage,
            "duplicates": duplicates,
            "column_types": {
                "numeric": numerical_cols,
                "categorical": categorical_cols,
                "datetime": date_cols,
                "boolean": boolean_cols,
                "id": id_cols
            },
            "columns_detail": column_details,
            "health": {
                "score": health_score,
                "warnings": health_warnings
            },
            "recommendation": {
                "task": recommended_task,
                "target_column": target_candidate
            }
        }
        return summary
