import numpy as np
import pandas as pd
import pytest

from assumptions.RegressionAssumptionsChecker import RegressionAssumptionsChecker


def test_categorical_column_is_excluded_from_ols_checks(regression_df, rng):
    df = regression_df.copy()
    df["cat"] = rng.choice(["u", "v"], len(df))
    checker = RegressionAssumptionsChecker(df, "t", algorithm="LinearRegression")
    results = checker.check_assumptions()
    assert results["linearity"]["linearity"] is not None
    assert "cat" in results["linearity"]["notes"]


def test_checker_does_not_modify_caller_df(regression_df):
    df = regression_df.copy()
    df["tag"] = ["NA"] + ["ok"] * (len(df) - 1)
    original = df.copy()
    RegressionAssumptionsChecker(df, "t")
    pd.testing.assert_frame_equal(df, original)


@pytest.mark.parametrize("algorithm", [
    None, "LinearRegression", "KNeighborsRegressor", "RandomForestRegressor",
])
def test_end_to_end_smoke(regression_df, algorithm, capsys):
    checker = RegressionAssumptionsChecker(regression_df, "t", algorithm=algorithm)
    checker.check_assumptions()
    checker.report_assumptions()
    assert "Assumption Diagnostics Report" in capsys.readouterr().out


@pytest.mark.parametrize("algorithm, required", [
    ("LinearRegression", False), ("Ridge", True), ("Lasso", True), ("ElasticNet", True),
])
def test_scaling_requirement_per_linear_model(regression_df, algorithm, required):
    results = RegressionAssumptionsChecker(regression_df, "t", algorithm=algorithm).check_assumptions()
    assert results["scaling"]["required_for_model"] is required


def test_heteroscedasticity_is_conditional_not_unsuitable(regression_df, rng):
    df = regression_df.copy()
    df["t"] = df["p"] + rng.normal(size=len(df)) * (0.1 + df["q"] - df["q"].min())  # variance grows with q
    results = RegressionAssumptionsChecker(df, "t", algorithm="LinearRegression").check_assumptions()
    assert not results["homoscedasticity"]["homoscedasticity"]
    assert results["status"] == "conditionally_permissible"
    assert "robust" in results["reason"]


@pytest.fixture
def mostly_missing_df(regression_df):
    df = regression_df.copy()
    df.loc[:119, "p"] = float("nan")  # 60% of rows incomplete, above the 0.5 threshold
    return df


def test_skipped_checks_are_unknown_not_violations(mostly_missing_df, capsys):
    checker = RegressionAssumptionsChecker(mostly_missing_df, "t", algorithm="LinearRegression")
    results = checker.check_assumptions()
    assert results["status"] == "unknown"
    checker.report_assumptions()
    assert "homoscedasticity: skipped" in capsys.readouterr().out


def test_skipped_checks_do_not_penalise_recommendations(mostly_missing_df):
    checker = RegressionAssumptionsChecker(mostly_missing_df, "t")
    results = checker.check_assumptions()
    assert results["multicollinearity"]["has_multicollinearity"] is None
    lr = next(r for r in checker.report["recommendations"] if r["algorithm"] == "LinearRegression")
    assert lr["suitability"] == "medium"


def test_missing_percentage_is_formatted_as_percent(mostly_missing_df):
    checker = RegressionAssumptionsChecker(mostly_missing_df, "t")
    assert "60.0% of rows contain missing values" in checker.regression_overlay.report["missing_data"]


def test_no_algorithm_prints_note(regression_df, capsys):
    RegressionAssumptionsChecker(regression_df, "t").check_assumptions()
    assert "No algorithm specified" in capsys.readouterr().out


def test_placeholder_in_numeric_column_restores_numeric_dtype(regression_df):
    df = regression_df.copy()
    df["p"] = df["p"].astype(str)  # as read from a CSV containing "?"
    df.loc[0, "p"] = "?"
    checker = RegressionAssumptionsChecker(df, "t", algorithm="LinearRegression")
    results = checker.check_assumptions()
    assert pd.api.types.is_float_dtype(checker.df["p"])
    assert "excluded" not in results["linearity"]["notes"]


def test_all_non_numeric_predictors_skip_ols_checks(rng):
    df = pd.DataFrame({"a": rng.choice(["u", "v"], 50), "b": rng.choice(["x", "y"], 50), "t": rng.normal(size=50)})
    results = RegressionAssumptionsChecker(df, "t", algorithm="LinearRegression").check_assumptions()
    for check, key in [("linearity", "linearity"), ("homoscedasticity", "homoscedasticity"), ("normality", "normality")]:
        assert results[check][key] is None
    assert results["status"] == "unknown"


def test_export_json_keeps_booleans(regression_df):
    import json
    checker = RegressionAssumptionsChecker(regression_df, "t", algorithm="LinearRegression")
    checker.check_assumptions()
    exported = json.loads(checker.export_report("json"))["assumptions"]
    assert isinstance(exported["linearity"]["linearity"], bool)
    assert exported["scaling"]["required_for_model"] is False


@pytest.mark.parametrize("with_missing", [False, True])
def test_nullable_dtypes_match_numpy_dtypes(regression_df, with_missing):
    df = regression_df.copy()
    df["n"] = range(len(df))
    if with_missing:
        df.loc[:9, "p"] = float("nan")
    expected = RegressionAssumptionsChecker(df, "t", algorithm="LinearRegression").check_assumptions()
    results = RegressionAssumptionsChecker(df.convert_dtypes(), "t", algorithm="LinearRegression").check_assumptions()
    assert results["linearity"]["p_value"] == pytest.approx(expected["linearity"]["p_value"])
    assert results["status"] == expected["status"]


def test_placeholder_does_not_turn_zip_codes_into_numbers(regression_df):
    df = regression_df.copy()
    df["zip"] = [f"0{1000 + i % 90}" for i in range(len(df))]
    df.loc[0, "zip"] = "?"
    checker = RegressionAssumptionsChecker(df, "t", algorithm="LinearRegression")
    results = checker.check_assumptions()
    assert checker.df["zip"].iloc[1] == "01001"
    assert pd.isna(checker.df["zip"].iloc[0])
    assert "zip" in results["linearity"]["notes"]  # excluded as non-numeric


def test_zero_and_decimals_still_convert_to_numbers(regression_df):
    df = regression_df.copy()
    df["q"] = ["?", "0", "0.5", "-0.25"] * (len(df) // 4)
    checker = RegressionAssumptionsChecker(df, "t")
    assert pd.api.types.is_float_dtype(checker.df["q"])


REGRESSORS = ["LinearRegression", "Ridge", "Lasso", "ElasticNet", "SVR", "KNeighborsRegressor",
              "DecisionTreeRegressor", "RandomForestRegressor", "GradientBoostingRegressor"]


def _ranking(df):
    checker = RegressionAssumptionsChecker(df, "t")
    checker.check_assumptions()
    return {r["algorithm"]: r for r in checker.report["recommendations"]}


def _single(df, algorithm):
    return RegressionAssumptionsChecker(df, "t", algorithm=algorithm).check_assumptions()


def _linear_df(seed=0, n=500):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"p": rng.normal(size=n), "q": rng.normal(size=n)})
    df["t"] = df["p"] + df["q"] + rng.normal(size=n)
    return df


def _curved_df(n=500):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"p": rng.uniform(-2, 2, n), "q": rng.normal(size=n)})
    df["t"] = df["p"] ** 2 + rng.normal(size=n) * 2
    return df


def test_feature_scale_is_a_preprocessing_step_not_a_weakness():
    df = _linear_df()
    rescaled = df.assign(q=df["q"] * 1000)
    before, after = _ranking(df), _ranking(rescaled)
    assert {a: r["suitability"] for a, r in before.items()} == {a: r["suitability"] for a, r in after.items()}
    for algorithm in ("KNeighborsRegressor", "SVR", "Ridge"):
        assert any("Standardise" in step for step in after[algorithm]["preprocessing"])
    assert after["LinearRegression"]["preprocessing"] == []


def test_untested_models_are_plausible_not_high():
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(size=(500, 3)), columns=["p", "q", "t"])  # nothing to predict
    ranking = _ranking(noise)
    for algorithm in ("RandomForestRegressor", "GradientBoostingRegressor", "SVR", "KNeighborsRegressor"):
        assert ranking[algorithm]["suitability"] == "plausible"


def test_report_says_ratings_are_not_predicted_accuracy(capsys):
    checker = RegressionAssumptionsChecker(_linear_df(), "t")
    checker.check_assumptions()
    checker.report_assumptions()
    assert "not predicted accuracy" in capsys.readouterr().out


def test_linear_model_is_high_when_its_assumptions_hold():
    assert _ranking(_linear_df())["LinearRegression"]["suitability"] == "high"


def test_excluded_categorical_column_makes_linear_verdict_conditional():
    df = _linear_df()
    df["cat"] = np.random.default_rng(1).choice(["u", "v", "w"], len(df))
    results = _single(df, "LinearRegression")
    assert results["status"] == "conditionally_permissible"
    assert "cat" in results["reason"]
    assert results["linearity"]["excluded_columns"] == ["cat"]
    assert any("cat" in step for step in results["preprocessing"])
    ranking = _ranking(df)
    for algorithm in ("LinearRegression", "Ridge", "Lasso", "ElasticNet"):
        assert ranking[algorithm]["suitability"] == "medium"
    # Trees were not judged on the OLS checks, but scikit-learn still needs the column encoded
    assert ranking["RandomForestRegressor"]["suitability"] == "plausible"
    assert any("cat" in step for step in ranking["RandomForestRegressor"]["preprocessing"])


@pytest.mark.parametrize("algorithm", ["LinearRegression", "Ridge", "Lasso", "ElasticNet"])
def test_nonlinear_data_is_not_suitable_for_linear_models(algorithm):
    results = _single(_curved_df(), algorithm)
    assert results["status"] == "conditionally_unsuitable"
    assert "Non-linear" in results["reason"]


def test_collinearity_does_not_rescue_ridge_on_nonlinear_data():
    df = _curved_df()
    df["p2"] = df["p"] + np.random.default_rng(1).normal(scale=0.01, size=len(df))
    assert _ranking(df)["Ridge"]["suitability"] == "low"


def test_ridge_is_high_for_linear_collinear_data():
    df = _linear_df()
    df["p2"] = df["p"] + np.random.default_rng(1).normal(scale=0.01, size=len(df))
    ranking = _ranking(df)
    assert ranking["Ridge"]["suitability"] == "high"
    assert ranking["LinearRegression"]["suitability"] == "medium"


@pytest.mark.parametrize("algorithm", ["LinearRegression", "Ridge", "Lasso", "ElasticNet"])
def test_heteroscedasticity_text_does_not_claim_unbiased_estimates(regression_df, rng, algorithm):
    df = regression_df.copy()
    df["t"] = df["p"] + rng.normal(size=len(df)) * (0.1 + df["q"] - df["q"].min())
    results = _single(df, algorithm)
    text = " ".join([results["reason"], *results["advice"]])
    assert "heteroscedastic" in text
    assert "unbiased" not in text
    assert ("robust standard errors" in text) is (algorithm == "LinearRegression")


@pytest.mark.parametrize("make", [_linear_df, _curved_df])
def test_single_algorithm_status_matches_the_ranking(make):
    ranking = _ranking(make())
    assert set(ranking) == set(REGRESSORS)
    for algorithm, entry in ranking.items():
        results = _single(make(), algorithm)
        assert (results["status"], results["reason"]) == (entry["status"], entry["reason"])
