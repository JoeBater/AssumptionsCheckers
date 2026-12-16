import statsmodels.api as sm
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy.stats import shapiro

from ._common import DEFAULT_MISSING_TOKENS, MissingnessAwareOverlay, split_numeric, vif_drop_set


class RegressionOverlay(MissingnessAwareOverlay):
    def __init__(self, df, target, visualize=False, custom_missing_values=None, missingness_threshold=0.5, suppress_missing_warnings=False):
        super().__init__(
            df, target, visualize,  # visualize not used currently
            missingness_threshold=missingness_threshold,
            suppress_missing_warnings=suppress_missing_warnings,
            missing_tokens=custom_missing_values or DEFAULT_MISSING_TOKENS,
        )

    def _fit_ols(self):
        """Fit OLS on numeric predictors; OLS cannot take non-numeric columns.

        Returns (model, note, excluded columns). The model is None when no non-constant numeric
        predictor remains.
        """
        df_to_use = self.working_df
        X, excluded = split_numeric(df_to_use.drop(columns=[self.target]))
        note = f" Non-numeric columns excluded: {excluded}." if excluded else ""
        if (X.nunique() > 1).sum() == 0:
            return None, " No non-constant numeric predictors, so the test cannot run." + note, excluded
        model = sm.OLS(df_to_use[self.target], sm.add_constant(X)).fit()
        return model, note, excluded

    # =======================================
    # Individual checks
    # =======================================
    def check_linearity(self):
        if self.too_much_missing("Linearity test"):
            return {
                "linearity": None,
                "p_value": None,
                "notes": "Linearity test not performed due to excessive missing data."
            }

        model, excluded_note, excluded = self._fit_ols()
        if model is None:
            return {"linearity": None, "p_value": None, "notes": "Linearity test skipped." + excluded_note,
                    "excluded_columns": excluded}
        reset_test = linear_reset(model, power=2, use_f=True)

        return {
            "linearity": reset_test.pvalue >= 0.05,
            "p_value": reset_test.pvalue,
            "notes": (
                "Linearity assumption holds." if reset_test.pvalue >= 0.05
                else "Non-linearity detected."
            ) + excluded_note,
            "excluded_columns": excluded
        }

    def check_residual_normality(self):
        if self.too_much_missing("Residual normality test"):
            return {
                "normality": None,
                "p_value": None,
                "notes": "Residual normality test not performed due to excessive missing data.",
                "data_used": "None"
            }

        model, excluded_note, excluded = self._fit_ols()
        if model is None:
            return {"normality": None, "p_value": None, "notes": "Residual normality test skipped." + excluded_note,
                    "data_used": self.data_used, "excluded_columns": excluded}
        stat, p_value = shapiro(model.resid)

        return {
            "normality": p_value >= 0.05,
            "p_value": p_value,
            "notes": (
                "Residuals appear normal." if p_value >= 0.05
                else "Residuals deviate from normality."
            ) + excluded_note,
            "data_used": self.data_used,
            "excluded_columns": excluded
        }

    def check_multicollinearity(self, threshold=10):
        """
        Check multicollinearity using VIF, only if 2+ predictors.
        Returns diagnostics and minimal drop set recommendation.
        """
        if self.too_much_missing("Multicollinearity check"):
            return {
                "has_multicollinearity": None,
                "details": None,
                "notes": "Multicollinearity check not performed due to excessive missing data.",
                "recommendation": None,
                "drop_set": None
            }

        X, excluded = split_numeric(self.working_df.drop(columns=[self.target]))  # VIF only for numeric predictors
        excluded_note = f" Non-numeric columns excluded: {excluded}." if excluded else ""

        if X.shape[1] < 2:
            return {
                "has_multicollinearity": False,
                "details": None,
                "notes": f"Not enough predictors ({X.shape[1]}) — multicollinearity check not applicable." + excluded_note,
                "recommendation": None,
                "excluded_columns": excluded
            }

        vif_data, drop_set = vif_drop_set(X, threshold)

        recommendation = []
        if drop_set:
            recommendation.append(
                f"High multicollinearity detected. Consider removing these features: {drop_set}"
            )
            recommendation.append(
                "Alternatively, use Ridge regression to mitigate multicollinearity without dropping predictors."
            )
            if X.shape[1] >= 10:
                recommendation.append(
                    "If you suspect some predictors are irrelevant, Lasso regression can perform automatic feature selection."
                )

        return {
            "has_multicollinearity": len(drop_set) > 0,
            "details": vif_data.to_dict(orient="records"),
            "notes": (
                "Perfect or high multicollinearity detected" if drop_set
                else "No severe multicollinearity."
            ) + excluded_note,
            "recommendation": " ".join(recommendation) if recommendation else "No action needed.",
            "drop_set": drop_set,
            "excluded_columns": excluded
        }

    def check_heteroscedasticity(self):
        """Check heteroscedasticity using Breusch-Pagan test."""
        if self.too_much_missing("Heteroscedasticity test"):
            return {
                "homoscedasticity": None,
                "p_value": None,
                "notes": "Heteroscedasticity test not performed due to excessive missing data."
            }

        model, excluded_note, excluded = self._fit_ols()
        if model is None:
            return {"homoscedasticity": None, "p_value": None, "notes": "Heteroscedasticity test skipped." + excluded_note,
                    "excluded_columns": excluded}
        lm_stat, lm_pvalue, f_stat, f_pvalue = het_breuschpagan(model.resid, model.model.exog)

        return {
            "homoscedasticity": lm_pvalue >= 0.05,
            "p_value": lm_pvalue,
            "notes": (
                "Residuals are homoscedastic." if lm_pvalue >= 0.05 else "Residuals are heteroscedastic."
            ) + excluded_note,
            "excluded_columns": excluded
        }
