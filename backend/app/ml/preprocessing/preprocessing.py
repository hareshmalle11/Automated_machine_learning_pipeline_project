import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Any, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, RobustScaler, MaxAbsScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer

class MLPreprocessor:
    @staticmethod
    def handle_missing_values(df: pd.DataFrame, method: str) -> pd.DataFrame:
        """
        Handle missing values.
        Methods: "Fill with Mean", "Fill with Median", "Fill with Mode", "Drop Rows", "Drop Columns", "Constant Value", "KNN Imputer"
        """
        df_clean = df.copy()
        num_cols = df_clean.select_dtypes(include=np.number).columns
        cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
        
        if method == "Fill with Mean":
            for col in num_cols:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
        elif method == "Fill with Median":
            for col in num_cols:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        elif method == "Fill with Mode":
            for col in df_clean.columns:
                if df_clean[col].mode().size > 0:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
        elif method == "Drop Rows":
            df_clean = df_clean.dropna()
        elif method == "Drop Columns":
            df_clean = df_clean.dropna(axis=1)
        elif method == "Constant Value":
            for col in num_cols:
                df_clean[col] = df_clean[col].fillna(0)
            for col in cat_cols:
                df_clean[col] = df_clean[col].fillna("Missing")
        elif method == "KNN Imputer":
            if len(num_cols) > 0:
                knn = KNNImputer(n_neighbors=5)
                df_clean[num_cols] = knn.fit_transform(df_clean[num_cols])
            # Mode fallback for categoricals
            for col in cat_cols:
                if df_clean[col].mode().size > 0:
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
            
        return df_clean

    @staticmethod
    def detect_outliers_iqr(df: pd.DataFrame) -> pd.Series:
        """
        Returns boolean series where True indicates outlier row using IQR method.
        """
        df_numeric = df.select_dtypes(include=np.number)
        if df_numeric.empty:
            return pd.Series(False, index=df.index)
            
        Q1 = df_numeric.quantile(0.25)
        Q3 = df_numeric.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        mask = ((df_numeric < lower_bound) | (df_numeric > upper_bound)).any(axis=1)
        return mask

    @staticmethod
    def detect_outliers_isolation_forest(df: pd.DataFrame, contamination: float = 0.05) -> pd.Series:
        """
        Returns boolean series where True indicates outlier row using Isolation Forest.
        """
        df_numeric = df.select_dtypes(include=np.number).dropna()
        if df_numeric.empty:
            return pd.Series(False, index=df.index)
            
        iso = IsolationForest(contamination=contamination, random_state=42)
        preds = iso.fit_predict(df_numeric)
        
        # Isolation Forest outputs -1 for outliers
        mask = pd.Series(False, index=df.index)
        mask.loc[df_numeric.index] = (preds == -1)
        return mask

    @staticmethod
    def remove_outliers(df: pd.DataFrame, method: str = "IQR") -> pd.DataFrame:
        """
        Remove outliers from dataframe or winsorize features.
        Methods: "IQR", "Isolation Forest", "Winsorize"
        """
        df_clean = df.copy()
        
        if method == "Winsorize":
            df_numeric = df_clean.select_dtypes(include=np.number)
            for col in df_numeric.columns:
                q25 = df_numeric[col].quantile(0.25)
                q75 = df_numeric[col].quantile(0.75)
                iqr = q75 - q25
                lower = q25 - 1.5 * iqr
                upper = q75 + 1.5 * iqr
                df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
            return df_clean
            
        if method == "Isolation Forest":
            mask = MLPreprocessor.detect_outliers_isolation_forest(df_clean)
        else:
            mask = MLPreprocessor.detect_outliers_iqr(df_clean)
            
        return df_clean[~mask].copy()

    @staticmethod
    def encode_categorical(df: pd.DataFrame, method: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Encode categorical columns.
        Methods:
        - "Remove Category" -> drops categorical columns
        - "Convert All into Numerical" -> Label encodes them
        - "One-Hot Encoding" -> gets dummies
        """
        df_clean = df.copy()
        cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
        encoders = {}

        if method == "Remove Category":
            df_clean = df_clean.drop(columns=cat_cols)
        elif method == "Convert All into Numerical":
            for col in cat_cols:
                # Handle Rare Category grouping to avoid too many categories
                if df_clean[col].nunique() > 15:
                    freq = df_clean[col].value_counts(normalize=True)
                    rare_cats = freq[freq < 0.02].index
                    df_clean[col] = df_clean[col].replace(rare_cats, 'Rare_Category')
                
                if df_clean[col].nunique() <= 50:
                    le = LabelEncoder()
                    df_clean[col] = le.fit_transform(df_clean[col].astype(str))
                    encoders[col] = le
                else:
                    # Drop extreme high cardinality columns
                    df_clean = df_clean.drop(columns=[col])
        elif method == "One-Hot Encoding":
            for col in cat_cols:
                # Group rare categories
                if df_clean[col].nunique() > 15:
                    freq = df_clean[col].value_counts(normalize=True)
                    rare_cats = freq[freq < 0.02].index
                    df_clean[col] = df_clean[col].replace(rare_cats, 'Rare_Category')
                    
            df_clean = pd.get_dummies(df_clean, columns=cat_cols, drop_first=False)
            
        return df_clean, encoders

    @staticmethod
    def scale_features(df: pd.DataFrame, method: str, exclude_cols: List[str] = None) -> Tuple[pd.DataFrame, Any]:
        """
        Scale numerical columns.
        Methods: "Standard", "MinMax", "Normalize", "Robust", "MaxAbs"
        """
        df_scaled = df.copy()
        
        exclude_cols = exclude_cols or []
        num_cols = [col for col in df_scaled.select_dtypes(include="number").columns if col not in exclude_cols]
        
        if not num_cols:
            return df_scaled, None

        if method == "Standard":
            scaler = StandardScaler()
        elif method == "MinMax":
            scaler = MinMaxScaler()
        elif method == "Normalize":
            scaler = Normalizer()
        elif method == "Robust":
            scaler = RobustScaler()
        elif method == "MaxAbs":
            scaler = MaxAbsScaler()
        else:
            raise ValueError(f"Unsupported scaling method: {method}")

        df_scaled[num_cols] = scaler.fit_transform(df_scaled[num_cols])
        return df_scaled, scaler

    @staticmethod
    def detect_highly_correlated_features(
        df: pd.DataFrame, 
        target_column: Optional[str] = None, 
        threshold: float = 0.85
    ) -> Tuple[List[str], List[Tuple[str, str, float]]]:
        """
        Identify features with high correlation and return candidates to drop.
        """
        if target_column and target_column in df.columns:
            feature_df = df.drop(columns=[target_column], errors="ignore")
        else:
            feature_df = df.copy()

        num_df = feature_df.select_dtypes(include=["number"])
        if num_df.shape[1] < 2:
            return [], []

        corr_matrix = num_df.corr()
        to_drop = set()
        correlated_pairs = []
        cols = corr_matrix.columns

        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                col1 = cols[i]
                col2 = cols[j]
                corr_val = corr_matrix.iloc[i, j]
                if abs(corr_val) >= threshold:
                    correlated_pairs.append((col1, col2, float(corr_val)))
                    to_drop.add(col2)

        return list(to_drop), correlated_pairs
