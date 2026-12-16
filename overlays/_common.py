import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

DEFAULT_MISSING_TOKENS = ["na", "NA", "NaN", "missing", "?", ".", "-999", "-9999"]


def is_text(series):
    """True for object, pandas 3 "str" and StringDtype columns."""
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def missing_token_mask(series, tokens):
    """True where a value is a missing-value placeholder.

    Tokens match as stripped text, and numeric tokens also match by value,
    so "-999" catches the string "-999" as well as the numbers -999 and -999.0.
    """
    text_tokens = {str(t).strip() for t in tokens}
    numeric_tokens = set(pd.to_numeric(pd.Series(sorted(text_tokens)), errors="coerce").dropna())
    values = series.astype(object)  # sidesteps categorical and nullable dtypes
    present = values.notna()
    mask = present & values.astype(str).str.strip().isin(text_tokens)
    if numeric_tokens:
        mask |= present & pd.to_numeric(values, errors="coerce").isin(numeric_tokens)
    return mask


def has_leading_zeros(series):
    """True if any value is a code like "01234", whose zeros are lost if it's read as a number."""
    return bool(series.dropna().astype(str).str.match(r"\s*[+-]?0\d").any())


def nullable_to_numpy(series):
    """Convert a pandas nullable numeric column (Int64, Float64) to its numpy equivalent.

    Its values otherwise reach numpy, statsmodels and scikit-learn as objects, which they reject.
    Other columns, including nullable booleans, are returned unchanged.
    """
    dtype = series.dtype
    if (isinstance(dtype, np.dtype) or not hasattr(dtype, "numpy_dtype")
            or not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)):
        return series
    if series.isna().any():  # numpy integers can't hold NaN
        return pd.Series(series.to_numpy(dtype=float, na_value=np.nan), index=series.index, name=series.name)
    return series.astype(dtype.numpy_dtype)


class MissingnessAwareOverlay:
    """Base for overlays whose checks run on the complete-case subset of the data."""

    def __init__(self, df, target, visualize=False, missingness_threshold=0.5,
                 suppress_missing_warnings=False, missing_tokens=None):
        self.df = df
        self.target = target
        self.visualize = visualize
        self.missingness_threshold = missingness_threshold  # proportion of rows
        self.report = {}

        # Replace placeholder tokens (e.g. "?") with NaN; the checkers pass in their own copy
        if missing_tokens:
            self._replace_missing_tokens(missing_tokens)

        # After token replacement, because pd.to_numeric returns nullable dtypes for string columns
        for col in self.df.columns:
            series = self.df[col]
            converted = nullable_to_numpy(series)
            if converted is not series:
                self.df[col] = converted

        self.cell_missing_frac = self.df.isnull().mean().mean()  # proportion of cells
        self.df_no_missing = self.df.dropna()
        self.row_missing_frac = (len(self.df) - len(self.df_no_missing)) / len(self.df) if len(self.df) else 0.0
        if self.row_missing_frac > 0:
            self.report["missing_data"] = (
                f"Warning: {self.row_missing_frac:.1%} of rows contain missing values. "
                + "\nTests will run on unmissing subset. Results may not generalize. "
                + "\nConsider imputation or removing rows/columns with excessive missingness."
            )
            # Only print if not suppressed (for when we handle missingness centrally)
            if not suppress_missing_warnings:
                print(self.report["missing_data"])

    def _replace_missing_tokens(self, tokens):
        for col in self.df.columns:
            is_token = missing_token_mask(self.df[col], tokens)
            if not is_token.any():
                continue
            cleaned = self.df[col].mask(is_token)
            if is_text(cleaned) and not has_leading_zeros(cleaned):
                # A numeric column read as text because of placeholders: restore its numeric dtype
                try:
                    cleaned = pd.to_numeric(cleaned)
                except (ValueError, TypeError):
                    pass
            self.df[col] = cleaned

    @property
    def features(self):
        """All columns except the target; the whole frame when there is no target (clustering)."""
        return self.df if self.target is None else self.df.drop(columns=[self.target])

    @property
    def working_df(self):
        """The complete-case subset when missingness exists, otherwise the full frame."""
        return self.df_no_missing if self.row_missing_frac > 0 else self.df

    @property
    def data_used(self):
        return "Unmissing subset" if self.row_missing_frac > 0 else "Full dataset"

    def too_much_missing(self, check_name):
        """Record an error and return True if too many rows are incomplete to run check_name."""
        if self.row_missing_frac <= self.missingness_threshold:
            return False
        self.report["missing_data"] = (
            f"Error: {self.row_missing_frac:.1%} of rows have missing values, above the "
            f"{self.missingness_threshold:.0%} threshold. \n{check_name} cannot proceed."
        )
        return True


def split_numeric(X):
    """Return (numeric columns of X, names of excluded columns); booleans count as non-numeric."""
    excluded = [col for col in X.columns
                if not pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col])]
    return X.drop(columns=excluded), excluded


def _vif_table(X):
    # variance_inflation_factor regresses on the other exog columns as given, so it needs an
    # explicit intercept; without one, any feature with a non-zero mean gets a huge VIF.
    exog = sm.add_constant(X, has_constant="add").values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vifs = []
        for i in range(1, exog.shape[1]):  # column 0 is the intercept
            try:
                vifs.append(variance_inflation_factor(exog, i))
            except (np.linalg.LinAlgError, ValueError):
                vifs.append(float("inf"))
    return pd.DataFrame({"feature": X.columns.tolist(), "VIF": pd.to_numeric(vifs, errors="coerce")})


def vif_drop_set(X, threshold=10):
    """Compute VIFs, greedily dropping the highest until none exceeds threshold.

    Returns the final VIF table and the list of dropped features.
    """
    vif_data = _vif_table(X)
    too_high = vif_data[vif_data["VIF"] > threshold]

    drop_set = []
    remaining = X
    while not too_high.empty and remaining.shape[1] > 1:
        to_drop = too_high.loc[too_high["VIF"].idxmax(), "feature"]
        drop_set.append(to_drop)
        remaining = remaining.drop(columns=[to_drop])
        vif_data = _vif_table(remaining)
        too_high = vif_data[vif_data["VIF"] > threshold]

    return vif_data, drop_set
