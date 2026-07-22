import io
import base64
import matplotlib
matplotlib.use("Agg")  # Use non-interactive backend to prevent GUI thread conflicts on servers
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Optional, List
from sklearn.decomposition import PCA

class VisualizationService:
    @staticmethod
    def _fig_to_base64(fig) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return img_str

    @staticmethod
    def plot_histogram(df: pd.DataFrame, col: str) -> Optional[str]:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            return None
        
        fig, ax = plt.subplots(figsize=(8, 5))
        # Use dark theme styled color
        sns.histplot(df[col].dropna(), bins=30, ax=ax, color="#6366f1", kde=True)
        ax.set_title(f"Distribution: {col}", color="#f3f4f6")
        ax.tick_params(colors="#9ca3af")
        ax.yaxis.label.set_color("#9ca3af")
        ax.xaxis.label.set_color("#9ca3af")
        
        # Transparent background for sleek integration
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_color("#374151")
            
        return VisualizationService._fig_to_base64(fig)

    @staticmethod
    def plot_boxplot(df: pd.DataFrame, col: str) -> Optional[str]:
        if col not in df.columns or not pd.api.types.is_numeric_dtype(df[col]):
            return None
        
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.boxplot(y=df[col], ax=ax, color="#10b981")
        ax.set_title(f"Outlier Check: {col}", color="#f3f4f6")
        ax.tick_params(colors="#9ca3af")
        ax.yaxis.label.set_color("#9ca3af")
        
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_color("#374151")
            
        return VisualizationService._fig_to_base64(fig)

    @staticmethod
    def plot_scatter(df: pd.DataFrame, col_x: str, col_y: str) -> Optional[str]:
        if col_x not in df.columns or col_y not in df.columns:
            return None
        
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df[col_x], df[col_y], alpha=0.6, color="#f59e0b", s=40)
        ax.set_title(f"{col_y} vs {col_x}", color="#f3f4f6")
        ax.set_xlabel(col_x, color="#9ca3af")
        ax.set_ylabel(col_y, color="#9ca3af")
        ax.tick_params(colors="#9ca3af")
        ax.grid(True, color="#374151", alpha=0.3)
        
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_color("#374151")
            
        return VisualizationService._fig_to_base64(fig)

    @staticmethod
    def plot_correlation_heatmap(df: pd.DataFrame, target_col: Optional[str] = None) -> Optional[str]:
        num_df = df.select_dtypes(include=["number"])
        if num_df.shape[1] < 2:
            return None
            
        # Limit features if too many to keep readable
        if num_df.shape[1] > 15:
            if target_col and target_col in num_df.columns:
                corr_target = num_df.corr()[target_col].abs().sort_values(ascending=False)
                top_features = corr_target.head(15).index
                num_df = num_df[top_features]
            else:
                num_df = num_df.iloc[:, :15]

        fig, ax = plt.subplots(figsize=(10, 8))
        corr_matrix = num_df.corr()
        
        sns.heatmap(
            corr_matrix, 
            annot=True, 
            fmt=".2f", 
            cmap="coolwarm", 
            ax=ax, 
            annot_kws={"size": 8},
            cbar_kws={"shrink": 0.8}
        )
        ax.set_title("Correlation Heatmap Matrix", color="#f3f4f6")
        ax.tick_params(colors="#9ca3af")
        
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        
        return VisualizationService._fig_to_base64(fig)

    @staticmethod
    def plot_clusters_pca(df: pd.DataFrame, labels: np.ndarray) -> Optional[str]:
        # Check numerical columns
        num_df = df.select_dtypes(include=["number"]).dropna()
        if num_df.shape[1] < 2:
            return None
            
        # Fit PCA
        pca = PCA(n_components=2)
        projected = pca.fit_transform(num_df)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        scatter = ax.scatter(
            projected[:, 0], 
            projected[:, 1], 
            c=labels, 
            cmap="viridis", 
            alpha=0.8, 
            s=50
        )
        
        ax.set_title("PCA Cluster Projection (2D)", color="#f3f4f6")
        ax.set_xlabel("Principal Component 1", color="#9ca3af")
        ax.set_ylabel("Principal Component 2", color="#9ca3af")
        ax.tick_params(colors="#9ca3af")
        ax.grid(True, color="#374151", alpha=0.3)
        
        # Legend
        legend = ax.legend(*scatter.legend_elements(), title="Clusters", loc="best")
        legend.get_title().set_color("#f3f4f6")
        for text in legend.get_texts():
            text.set_color("#9ca3af")
            
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_color("#374151")
            
        return VisualizationService._fig_to_base64(fig)
