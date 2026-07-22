import os
import pandas as pd
from typing import Dict, Any, List, Optional
from backend.app.core.config import settings
from backend.app.ml.preprocessing.preprocessing import MLPreprocessor
from backend.app.ml.feature_engineering.feature_engineering import MLFeatureEngineer

class PreprocessingService:
    @staticmethod
    def preprocess_dataset(
        input_filepath: str,
        output_filename: str,
        null_method: Optional[str] = None,
        outlier_method: Optional[str] = None,
        encoding_method: Optional[str] = None,
        scaling_method: Optional[str] = None,
        date_cols: Optional[List[str]] = None,
        poly_cols: Optional[List[str]] = None,
        poly_degree: int = 2,
        log_cols: Optional[List[str]] = None,
        drop_cols: Optional[List[str]] = None,
        target_column: Optional[str] = None,
        correlation_threshold: Optional[float] = None,
        interaction_cols: Optional[List[str]] = None,
        bin_cols: Optional[List[str]] = None,
        bin_strategy: str = "uniform",
        bin_count: int = 5
    ) -> Dict[str, Any]:
        """
        Orchestrate cleaning, transformations, and feature engineering.
        Saves the processed dataset in storage/datasets and returns metadata.
        """
        if not os.path.exists(input_filepath):
            raise FileNotFoundError(f"Source file not found: {input_filepath}")

        # Load raw data
        if input_filepath.endswith(".csv"):
            df = pd.read_csv(input_filepath)
        elif input_filepath.endswith((".xlsx", ".xls")):
            df = pd.read_excel(input_filepath)
        elif input_filepath.endswith(".parquet"):
            df = pd.read_parquet(input_filepath)
        else:
            raise ValueError("Unsupported format.")

        initial_shape = df.shape

        # 1. Drop requested columns
        if drop_cols:
            df = df.drop(columns=[col for col in drop_cols if col in df.columns], errors="ignore")

        # 2. Impute nulls
        if null_method:
            df = MLPreprocessor.handle_missing_values(df, null_method)

        # 3. Date engineering
        if date_cols:
            df = MLFeatureEngineer.extract_date_features(df, date_cols)

        # 4. Outlier removal
        if outlier_method:
            df = MLPreprocessor.remove_outliers(df, outlier_method)

        # 5. Polynomial features
        if poly_cols:
            df = MLFeatureEngineer.create_polynomial_features(df, poly_cols, poly_degree)

        # 6. Interaction Features
        if interaction_cols and len(interaction_cols) > 1:
            pairs = []
            for i in range(len(interaction_cols)):
                for j in range(i + 1, len(interaction_cols)):
                    pairs.append((interaction_cols[i], interaction_cols[j]))
            df = MLFeatureEngineer.create_interaction_features(df, pairs)

        # 7. Apply Binning
        if bin_cols:
            for col in bin_cols:
                df = MLFeatureEngineer.apply_binning(df, col, bin_count, bin_strategy)

        # 8. Log transforms
        if log_cols:
            df = MLFeatureEngineer.apply_log_transform(df, log_cols)

        # 9. Correlation analysis and drop candidates
        dropped_corr_cols = []
        if correlation_threshold:
            dropped_corr_cols, _ = MLPreprocessor.detect_highly_correlated_features(
                df, target_column=target_column, threshold=correlation_threshold
            )
            if dropped_corr_cols:
                df = df.drop(columns=dropped_corr_cols)

        # 10. Encoding categorical variables
        encoders = {}
        if encoding_method:
            feature_cols = df.columns
            if target_column and target_column in df.columns:
                feature_cols = [c for c in df.columns if c != target_column]
            
            encoded_features, encoders = MLPreprocessor.encode_categorical(df[feature_cols], encoding_method)
            
            # Put target back if exists
            if target_column and target_column in df.columns:
                encoded_features[target_column] = df[target_column]
            df = encoded_features

        # 11. Feature Scaling
        scaler = None
        if scaling_method:
            exclude = [target_column] if target_column else []
            df, scaler = MLPreprocessor.scale_features(df, scaling_method, exclude_cols=exclude)

        # Ensure directory and save output dataset
        output_filepath = os.path.join(settings.DATASET_DIR, output_filename)
        df.to_csv(output_filepath, index=False)

        return {
            "success": True,
            "initial_shape": list(initial_shape),
            "final_shape": list(df.shape),
            "output_filepath": output_filepath,
            "output_filename": output_filename,
            "imputed_nulls": bool(null_method),
            "removed_outliers": bool(outlier_method),
            "encoded_categorical": bool(encoding_method),
            "scaled_features": bool(scaling_method),
            "dropped_correlation_cols": dropped_corr_cols,
            "feature_columns": df.columns.tolist()
        }
