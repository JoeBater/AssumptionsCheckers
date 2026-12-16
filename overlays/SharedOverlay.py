import pandas as pd
import numpy as np
from collections import Counter

import matplotlib.pyplot as plt

from .ScalingOverlay import ScalingOverlay
from ._common import MissingnessAwareOverlay, is_text, split_numeric, vif_drop_set


class SharedOverlay(MissingnessAwareOverlay):
    def __init__(self, df, target, visualize=False, missingness_threshold=0.5, suppress_missing_warnings=False):
        super().__init__(
            df, target, visualize,
            missingness_threshold=missingness_threshold,
            suppress_missing_warnings=suppress_missing_warnings,
        )

    # =======================================
    # Individual checks
    # =======================================
    

    def check_multicollinearity(self, threshold=10):
        """Check multicollinearity using VIF, only if 2+ predictors.
        Returns diagnostics and minimal drop set recommendation.
        """
        X = self.features

        if X.isna().any().any():
            return {
                "has_multicollinearity": None,
                "details": None,
                "notes": "Missing data — multicollinearity check skipped.",
                "recommendation": "Missing values detected, downstream classifiers like XGBoost or CatBoost may tolerate missingness natively. Consider whether imputation is necessary based on your modeling choice."
            }
        
        X, excluded = split_numeric(X)  # VIF only for numeric predictors
        excluded_note = f" Non-numeric columns excluded: {excluded}." if excluded else ""

        # Checks for infinite values in the dataset.  Returns a summary of affected columns and counts.
        inf_mask = np.isinf(X)
        inf_counts = inf_mask.sum()

        flagged = inf_counts[inf_counts > 0]
        if not flagged.empty:
            return {
                "has_multicollinearity": None,
                "has_infinite": True,
                "columns": flagged.index.tolist(),
                "total": int(flagged.sum()),
                "notes": f"Infinite values detected in {len(flagged)} column(s).",
                "recommendation": "Replace or remove infinite values before running numeric diagnostics."
            }


        if X.shape[1] < 2:
            return {
                "has_multicollinearity": False,
                "details": None,
                "notes": f"Fewer than two numeric predictors ({X.shape[1]}) — multicollinearity check not applicable." + excluded_note,
                "recommendation": None,
                "excluded_columns": excluded
            }

        vif_data, drop_set = vif_drop_set(X, threshold)

        recommendation = (
            f"High or perfect multicollinearity detected. "
            f"Consider removing these features: {drop_set}" if drop_set else None
        )
        return {
            "has_multicollinearity": len(drop_set) > 0,
            "details": vif_data.to_dict(orient="records"),
            "notes": (
                "Perfect or high multicollinearity detected." if drop_set
                else "No severe multicollinearity."
            ) + excluded_note,
            "recommendation": recommendation,
            "drop_set": drop_set,
            "excluded_columns": excluded
        }

    def check_tree_suitability(self):
        X = self.features
        n_samples, n_features = X.shape

        issues = []

        if n_samples < 50:
            issues.append("Very small dataset — tree-based models may overfit.")
        categorical = [col for col in X.columns if is_text(X[col]) or isinstance(X[col].dtype, pd.CategoricalDtype)]
        if any(X[col].nunique() > n_samples * 0.5 for col in categorical):
            issues.append("High-cardinality categorical features may cause overfitting.")
        if n_features > n_samples:
            issues.append("More features than samples — trees may struggle.")

        return {
            "tree_suitability": len(issues) == 0,
            "notes": " ".join(issues) if issues else "No dataset characteristics preclude tree-based models."
        }

    def check_class_imbalance(self, threshold=0.2):
        """
        Checks for class imbalance in the target variable y.

        Parameters:
        - y: array-like target labels
        - threshold: float, ratio below which imbalance is flagged
        - plot: bool, whether to show a class distribution plot

        Returns:
        - dict with imbalance flag, class counts, and imbalance ratio
        """
        labels = self.df[self.target]
        # NaN != NaN, so Counter would count every missing label as its own class
        missing_labels = int(labels.isna().sum())
        y = labels.dropna().to_numpy()

        class_counts = Counter(y)
        total = sum(class_counts.values())
        ratios = {cls: count / total for cls, count in class_counts.items()}
        
        # Find minority/majority ratio
        sorted_ratios = sorted(ratios.values())
        imbalance_ratio = sorted_ratios[0] / sorted_ratios[-1] if len(sorted_ratios) > 1 else 1.0
        is_imbalanced = imbalance_ratio < threshold

        if self.visualize:
            pd.Series(class_counts).sort_index().plot(kind='bar', color='skyblue')
            plt.title("Class Distribution")
            plt.xlabel("Class")
            plt.ylabel("Count")
            plt.tight_layout()
            plt.show()

        result = {
            "is_imbalanced": is_imbalanced,
            "class_counts": dict(class_counts),
            "imbalance_ratio": round(imbalance_ratio, 3),
            "threshold": threshold
        }
        if missing_labels:
            result["missing_labels"] = missing_labels
            result["notes"] = f"{missing_labels} rows with a missing target label were excluded."
        return result
    
    def check_scaling(self, threshold=10.0):
        """
        Comprehensive scaling check using both ranges and standard deviations.
        Includes scaling method recommendations when scaling is needed.

        Parameters:
        - threshold: float, ratio above which scaling inconsistency is flagged

        Returns:
        - dict with scaling flag, ratios, feature details, recommendations, and notes
        """
        X = self.features
        X_numeric = X.select_dtypes(include=[np.number])
        
        if X_numeric.empty:
            return {
                "scaling_needed": False,
                "notes": "No numeric features found — scaling not applicable."
            }

        # Handle missing values
        if X_numeric.isnull().any().any():
            return {
                "scaling_needed": None,
                "notes": "Missing values detected — scaling check skipped.",
                "recommendation": "Impute or remove missing values before checking scaling."
            }

        # Handle infinite values
        if np.isinf(X_numeric.values).any():
            return {
                "scaling_needed": None,
                "notes": "Infinite values detected — scaling check skipped.",
                "recommendation": "Replace or remove infinite values before checking scaling."
            }
        
        # Compute statistics
        feature_ranges = X_numeric.max() - X_numeric.min()
        feature_stds = X_numeric.std()
        
        # Filter out zero variance features
        nonzero_stds = feature_stds[feature_stds > 0]
        nonzero_ranges = feature_ranges[feature_ranges > 0]

        if nonzero_stds.empty:
            return {
                "scaling_needed": False,
                "notes": "All features have zero variance — scaling not applicable."
            }

        # Calculate ratios
        std_ratio = nonzero_stds.max() / nonzero_stds.min()
        range_ratio = nonzero_ranges.max() / nonzero_ranges.min() if not nonzero_ranges.empty else 1.0
        
        # Determine if scaling is needed
        scaling_needed = std_ratio > threshold or range_ratio > threshold
        
        # Get feature names for detailed reporting
        max_std_feature = nonzero_stds.idxmax()
        min_std_feature = nonzero_stds.idxmin()
        
        # Build notes
        notes = (
            f"Feature '{max_std_feature}' has a standard deviation {std_ratio:.1f}× larger than '{min_std_feature}'. "
        )
        
        if scaling_needed:
            # Get scaling method recommendation from ScalingOverlay
            scaling_overlay = ScalingOverlay(X, threshold=int(threshold))
            scaler_recommendation = scaling_overlay.recommend_scaler()
            
            notes += (
                "Scaling is recommended to align feature influence. "
                f"Recommended scaler: {scaler_recommendation['recommended_scaler']}. "
                f"{scaler_recommendation['rationale']}"
            )
        else:
            notes += "Feature scales are reasonably aligned — scaling optional."

        # Visualization if requested
        if self.visualize:
            fig, ax = plt.subplots(1, 2, figsize=(12, 5))
            
            ax[0].bar(range(len(feature_ranges)), feature_ranges.values, color='teal')
            ax[0].set_title("Feature Ranges")
            ax[0].set_xlabel("Feature Index")
            ax[0].set_ylabel("Range")
            ax[0].set_xticks(range(len(feature_ranges)))
            ax[0].set_xticklabels(feature_ranges.index, rotation=45, ha='right')

            ax[1].bar(range(len(feature_stds)), feature_stds.values, color='orange')
            ax[1].set_title("Feature Standard Deviations")
            ax[1].set_xlabel("Feature Index")
            ax[1].set_ylabel("Std Dev")
            ax[1].set_xticks(range(len(feature_stds)))
            ax[1].set_xticklabels(feature_stds.index, rotation=45, ha='right')

            plt.tight_layout()
            plt.show()

        return {
            "scaling_needed": scaling_needed,
            "std_ratio": round(std_ratio, 2),
            "range_ratio": round(range_ratio, 2),
            "max_std_feature": max_std_feature,
            "min_std_feature": min_std_feature,
            "threshold": threshold,
            "notes": notes
        }


    




