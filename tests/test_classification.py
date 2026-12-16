import numpy as np
import pandas as pd
import pytest

from assumptions.ClassificationAssumptionsChecker import ClassificationAssumptionsChecker
from overlays.ClassificationOverlay import ClassificationOverlay


def _recommendation(checker, algorithm):
    return next(r for r in checker.report["recommendations"] if r["algorithm"] == algorithm)


def test_independent_features_do_not_penalise_logistic_regression(classification_df):
    checker = ClassificationAssumptionsChecker(classification_df, "t")
    checker.check_assumptions()
    lr = _recommendation(checker, "LogisticRegression")
    assert lr["suitability"] == "plausible"
    assert "Multicollinearity" not in lr["reason"]


def test_separability_with_missing_rows_matches_complete_case(classification_df):
    with_missing = classification_df.copy()
    with_missing.loc[::4, "p"] = np.nan
    complete = with_missing.dropna().reset_index(drop=True)

    got = ClassificationOverlay(with_missing, "t", suppress_missing_warnings=True).check_separability()
    expected = ClassificationOverlay(complete, "t", suppress_missing_warnings=True).check_separability()
    assert got["overlap_score"] == expected["overlap_score"]


def test_checker_does_not_modify_caller_df(classification_df):
    df = classification_df.copy()
    df["tag"] = ["NA"] + ["ok"] * (len(df) - 1)
    original = df.copy()
    ClassificationAssumptionsChecker(df, "t")
    pd.testing.assert_frame_equal(df, original)


def test_collinear_features_flag_logistic_regression(classification_df, rng):
    df = classification_df.copy()
    df["p2"] = df["p"] * 2 + rng.normal(scale=0.01, size=len(df))
    checker = ClassificationAssumptionsChecker(df, "t")
    results = checker.check_assumptions()
    assert results["multicollinearity"]["has_multicollinearity"] is True
    assert _recommendation(checker, "LogisticRegression")["suitability"] == "medium"


def test_skipped_multicollinearity_is_unknown_not_a_violation(classification_df):
    df = classification_df.copy()
    df.loc[:9, "q"] = np.nan  # a few missing values make the VIF check skip
    checker = ClassificationAssumptionsChecker(df, "t")
    results = checker.check_assumptions()
    assert results["multicollinearity"]["has_multicollinearity"] is None
    lr = _recommendation(checker, "LogisticRegression")
    assert lr["suitability"] == "medium"
    assert "skipped" in lr["reason"]


def test_no_algorithm_prints_note_and_recommends(classification_df, capsys):
    checker = ClassificationAssumptionsChecker(classification_df, "t")
    checker.check_assumptions()
    assert "No algorithm specified" in capsys.readouterr().out
    assert "recommendations" in checker.report


def test_logistic_regression_runs_targeted_checks(classification_df):
    checker = ClassificationAssumptionsChecker(classification_df, "t", algorithm="LogisticRegression")
    results = checker.check_assumptions()
    assert results["status"] == "plausible"
    assert results["scaling_issues"]["required_for_model"] is True
    assert {"multicollinearity", "separability", "redundancy"} <= results.keys()
    assert "recommendations" not in checker.report


@pytest.mark.parametrize("algorithm, required", [
    ("SVC", True), ("KNeighborsClassifier", True),
    ("DecisionTreeClassifier", False), ("RandomForestClassifier", False), ("GradientBoostingClassifier", False),
])
def test_each_algorithm_reports_status_and_scaling(classification_df, algorithm, required, capsys):
    checker = ClassificationAssumptionsChecker(classification_df, "t", algorithm=algorithm)
    results = checker.check_assumptions()
    checker.report_assumptions()
    assert results["status"] in {"plausible", "conditionally_permissible"}
    assert results["scaling_issues"]["required_for_model"] is required
    assert "Assumption Diagnostics Report" in capsys.readouterr().out


def test_unknown_algorithm_fails_softly(classification_df, capsys):
    checker = ClassificationAssumptionsChecker(classification_df, "t", algorithm="XGBClassifier")
    results = checker.check_assumptions()
    assert results["status"] == "unknown"
    assert "LogisticRegression" in capsys.readouterr().out  # help listing


def test_gradient_boosting_imbalance_advice_uses_sample_weight(classification_df):
    df = classification_df.copy()
    df["t"] = 0
    df.loc[:9, "t"] = 1  # 5% minority class
    checker = ClassificationAssumptionsChecker(df, "t", algorithm="GradientBoostingClassifier")
    reason = checker.check_assumptions()["reason"]
    assert "sample_weight" in reason
    assert "scale_pos_weight" not in reason


def test_skipped_separability_reports_complete_fraction(classification_df):
    df = classification_df.copy()
    df.loc[:119, "p"] = np.nan  # 60% of rows incomplete
    result = ClassificationOverlay(df, "t", suppress_missing_warnings=True).check_separability()
    assert result["projected_overlap"] is None
    assert "Only 40.0% of rows are complete" in result["notes"]


def test_vif_uses_an_intercept(rng):
    from overlays.SharedOverlay import SharedOverlay
    df = pd.DataFrame({"a": rng.normal(100, 1, 300), "b": rng.normal(50, 1, 300), "t": rng.integers(0, 2, 300)})
    result = SharedOverlay(df, "t").check_multicollinearity()
    assert result["has_multicollinearity"] is False
    assert all(r["VIF"] < 2 for r in result["details"])


def test_separability_is_scale_invariant(classification_df):
    rescaled = classification_df.copy()
    rescaled["q"] *= 1000
    original = ClassificationOverlay(classification_df.copy(), "t").check_separability()
    scaled = ClassificationOverlay(rescaled, "t").check_separability()
    assert scaled["overlap_score"] == pytest.approx(original["overlap_score"])


def test_separability_excludes_non_numeric_columns(classification_df, rng):
    df = classification_df.copy()
    df["colour"] = rng.choice(["red", "blue"], len(df))
    result = ClassificationOverlay(df, "t").check_separability()
    assert result["projected_overlap"] is not None
    assert result["excluded_columns"] == ["colour"]


def test_category_and_string_columns_are_excluded_from_vif(classification_df, rng):
    from overlays.SharedOverlay import SharedOverlay
    df = classification_df.copy()
    df["c"] = pd.Categorical(rng.choice(["u", "v"], len(df)))
    df["s"] = pd.array(rng.choice(["x", "y"], len(df)), dtype="string")
    result = SharedOverlay(df, "t").check_multicollinearity()
    assert result["has_multicollinearity"] is False
    assert "['c', 's']" in result["notes"]


def test_missing_target_labels_are_not_classes(classification_df):
    from overlays.SharedOverlay import SharedOverlay
    df = classification_df.copy()
    df["t"] = df["t"].astype(float)
    df.loc[:9, "t"] = np.nan
    result = SharedOverlay(df, "t").check_class_imbalance()
    assert sorted(result["class_counts"]) == [0.0, 1.0]
    assert result["missing_labels"] == 10
    assert result["is_imbalanced"] is False


def test_single_class_target_skips_separability(classification_df):
    df = classification_df.copy()
    df["t"] = 1
    result = ClassificationOverlay(df, "t").check_separability()
    assert result["projected_overlap"] is None
    assert "1 class" in result["notes"]


def test_export_json_keeps_native_types(classification_df):
    import json
    checker = ClassificationAssumptionsChecker(classification_df, "t", algorithm="RandomForestClassifier")
    checker.check_assumptions()
    exported = json.loads(checker.export_report("json"))["assumptions"]
    assert exported["class_imbalance"]["is_imbalanced"] is False
    assert exported["tree_suitability"]["tree_suitability"] is True
    assert set(exported["class_imbalance"]["class_counts"]) == {"0", "1"}


@pytest.mark.parametrize("with_missing", [False, True])
def test_nullable_dtypes_match_numpy_dtypes(classification_df, with_missing):
    df = classification_df.copy()
    df["n"] = range(len(df))
    if with_missing:
        df.loc[:9, "p"] = np.nan
    expected = ClassificationAssumptionsChecker(df, "t").check_assumptions()
    results = ClassificationAssumptionsChecker(df.convert_dtypes(), "t").check_assumptions()
    assert results["separability"]["overlap_score"] == expected["separability"]["overlap_score"]
    assert results["class_imbalance"]["class_counts"] == expected["class_imbalance"]["class_counts"]


def test_placeholder_does_not_turn_zip_codes_into_numbers(classification_df):
    df = classification_df.copy()
    df["zip"] = [f"0{1000 + i % 90}" for i in range(len(df))]
    df.loc[0, "zip"] = "?"
    checker = ClassificationAssumptionsChecker(df, "t")
    results = checker.check_assumptions()
    assert checker.df["zip"].iloc[1] == "01001"
    assert results["separability"]["excluded_columns"] == ["zip"]


CLASSIFIERS = ["LogisticRegression", "SVC", "KNeighborsClassifier", "DecisionTreeClassifier",
               "RandomForestClassifier", "GradientBoostingClassifier"]


def _ranking(df):
    checker = ClassificationAssumptionsChecker(df, "t")
    checker.check_assumptions()
    return {r["algorithm"]: r for r in checker.report["recommendations"]}


def _hidden_direction_df(n=500):
    """Classes split cleanly on x9, which PCA's first two components leave out."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 3)) @ rng.normal(size=(3, 9)) + 0.2 * rng.normal(size=(n, 9))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(9)])
    df["x9"] = y * 4 + 0.5 * rng.normal(size=n)
    df["t"] = y
    return df


def test_projected_overlap_is_not_evidence_against_a_linear_model():
    from sklearn.linear_model import LogisticRegression
    df = _hidden_direction_df()
    assert LogisticRegression().fit(df.drop(columns="t"), df["t"]).score(df.drop(columns="t"), df["t"]) > 0.99
    results = ClassificationAssumptionsChecker(df, "t", algorithm="LogisticRegression").check_assumptions()
    separability = results["separability"]
    assert separability["projected_overlap"] is True
    assert "separable" not in separability
    assert 0 < separability["variance_kept"] < 1
    assert "underfit" not in results["reason"]
    assert "all features" in separability["notes"]


def test_projected_overlap_does_not_change_svc_rating(classification_df):
    separated = classification_df.copy()
    separated["p"] = separated["t"] * 50 + separated["p"]
    separated["q"] = separated["t"] * 50 + separated["q"]
    overlapping = _hidden_direction_df()
    for df in (separated, overlapping):
        assert _ranking(df)["SVC"]["suitability"] == "plausible"


def test_untested_classifiers_are_plausible_not_high(classification_df):
    assert all(r["suitability"] in {"plausible", "medium"} for r in _ranking(classification_df).values())


def test_feature_scale_is_a_preprocessing_step_not_a_weakness(classification_df):
    rescaled = classification_df.assign(q=classification_df["q"] * 1000)
    before, after = _ranking(classification_df), _ranking(rescaled)
    assert {a: r["suitability"] for a, r in before.items()} == {a: r["suitability"] for a, r in after.items()}
    assert any("Standardise" in step for step in after["KNeighborsClassifier"]["preprocessing"])


def test_small_dataset_lowers_tree_models(classification_df):
    ranking = _ranking(classification_df.head(30))
    assert ranking["RandomForestClassifier"]["suitability"] == "medium"


def test_excluded_categorical_column_makes_logistic_verdict_conditional(classification_df, rng):
    df = classification_df.copy()
    df["colour"] = rng.choice(["red", "blue"], len(df))
    results = ClassificationAssumptionsChecker(df, "t", algorithm="LogisticRegression").check_assumptions()
    assert results["status"] == "conditionally_permissible"
    assert "colour" in results["reason"]
    assert results["multicollinearity"]["excluded_columns"] == ["colour"]


def test_recommend_models_runs_checks_when_needed(classification_df, rng):
    df = classification_df.copy()
    df["p2"] = df["p"] * 2 + rng.normal(scale=0.01, size=len(df))
    checker = ClassificationAssumptionsChecker(df, "t")
    checker.recommend_models()
    assert checker.results["multicollinearity"]["has_multicollinearity"] is True
    assert "Multicollinearity" in _recommendation(checker, "LogisticRegression")["reason"]


def test_single_algorithm_status_matches_the_ranking(classification_df):
    ranking = _ranking(classification_df)
    assert set(ranking) == set(CLASSIFIERS)
    for algorithm, entry in ranking.items():
        results = ClassificationAssumptionsChecker(classification_df, "t", algorithm=algorithm).check_assumptions()
        assert (results["status"], results["reason"]) == (entry["status"], entry["reason"])
