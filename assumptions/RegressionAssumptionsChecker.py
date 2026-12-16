from overlays.SharedOverlay import SharedOverlay
from overlays.RegressionOverlay import RegressionOverlay
from assumptions._common import NO_ALGORITHM_NOTE, BaseAssumptionsChecker, verdict

REGULARISED_MODELS = {
    "Ridge": "L2 regularisation stabilises correlated coefficients",
    "Lasso": "L1 regularisation selects features, and may pick arbitrarily among correlated ones",
    "ElasticNet": "Combines L1 and L2 regularisation, which balances selection with correlated features",
}
LINEAR_MODELS = ["LinearRegression", *REGULARISED_MODELS]
SCALE_SENSITIVE_MODELS = ["SVR", "KNeighborsRegressor"]
TREE_MODELS = ["RandomForestRegressor", "GradientBoostingRegressor", "DecisionTreeRegressor"]

LINEAR_CHECKS = ["linearity", "multicollinearity", "homoscedasticity", "scaling", "normality"]
RELEVANT_CHECKS = {
    **{a: LINEAR_CHECKS for a in LINEAR_MODELS},
    **{a: ["scaling"] for a in SCALE_SENSITIVE_MODELS},
    **{a: ["tree_suitability", "scaling"] for a in TREE_MODELS},
}


class RegressionAssumptionsChecker(BaseAssumptionsChecker):
    CHECKS = [*LINEAR_CHECKS, "tree_suitability"]

    def __init__(self, df, target, algorithm=None, visualize=False, missingness_threshold=0.5):
        """
        Initialize the checker with data, target variable, and model parameters.
        """
        super().__init__(df, target, algorithm)
        # RegressionOverlay normalises missing tokens, so build it before SharedOverlay
        self.regression_overlay = RegressionOverlay(self.df, target, visualize, missingness_threshold=missingness_threshold, suppress_missing_warnings=True)
        self.overlay = SharedOverlay(self.df, target, visualize, missingness_threshold=missingness_threshold, suppress_missing_warnings=True)

        # Generate consolidated missingness analysis
        self.missingness_analysis = self._generate_missingness_analysis()

    def _run_check(self, name):
        return {
            "linearity": self.regression_overlay.check_linearity,
            "multicollinearity": self.regression_overlay.check_multicollinearity,
            "homoscedasticity": self.regression_overlay.check_heteroscedasticity,
            "normality": self.regression_overlay.check_residual_normality,
            "scaling": self.overlay.check_scaling,
            "tree_suitability": self.overlay.check_tree_suitability,
        }[name]()

    # =======================================
    # Orchestrator
    # =======================================
    def check_assumptions(self):
        """Run the checks relevant to the algorithm, or run them all and rank every model."""
        self.results = {}
        self.report["assumptions"] = self.results

        if self.algorithm is None:
            print(NO_ALGORITHM_NOTE)
            self.recommend_models()
            return self.results

        if self.algorithm not in RELEVANT_CHECKS:
            self.results["status"] = "unknown"
            self.results["reason"] = f"Algorithm {self.algorithm} not recognized."
            self.help_algorithms()
            return self.results

        self._run_checks(RELEVANT_CHECKS[self.algorithm])
        scaling = self.results["scaling"]
        scaling["required_for_model"] = self.algorithm in REGULARISED_MODELS or self.algorithm in SCALE_SENSITIVE_MODELS
        if self.algorithm == "LinearRegression":
            scaling["notes"] += " Scaling is optional for ordinary least squares: predictions are unaffected by rescaling."
        elif self.algorithm in REGULARISED_MODELS:
            scaling["notes"] += " Scaling is required for this algorithm: its penalty is scale-sensitive."
        elif self.algorithm in SCALE_SENSITIVE_MODELS:
            scaling["notes"] += " Scaling is required for this algorithm."
        else:
            scaling["notes"] += " Scaling is optional for this algorithm."

        entry = self._assess(self.algorithm)
        self.results.update(status=entry["status"], reason=entry["reason"],
                            preprocessing=entry["preprocessing"], advice=entry["notes"])
        return self.results

    # =======================================
    # Assessment, shared by single-algorithm checks and the ranking
    # =======================================
    def _assess(self, algorithm):
        """Rate one algorithm from the checks relevant to it."""
        if algorithm in LINEAR_MODELS:
            return self._assess_linear(algorithm)
        if algorithm in SCALE_SENSITIVE_MODELS:
            return self._assess_scale_sensitive(algorithm)
        return self._assess_tree(algorithm)

    def _assess_linear(self, algorithm):
        is_ols = algorithm == "LinearRegression"
        is_linear = verdict(self.results["linearity"], "linearity")
        is_collinear = verdict(self.results["multicollinearity"], "has_multicollinearity")
        is_homoscedastic = verdict(self.results["homoscedasticity"], "homoscedasticity")

        concerns, notes = [], []
        if is_linear is False:
            concerns.append("Non-linear relationship detected: add transformed or interaction features, "
                            "or use a nonlinear model.")
        if is_ols:
            if is_homoscedastic is False:
                concerns.append("Residuals are heteroscedastic, so the usual standard errors and p-values are "
                                "unreliable. Consider heteroscedasticity-robust standard errors (e.g. HC3), "
                                "transforming the target (e.g. log), or weighted least squares.")
                notes.append("Heteroscedasticity doesn't by itself bias the coefficients, but other problems, "
                             "such as omitted variables, can")
            if is_collinear:
                concerns.append("Multicollinearity detected: coefficients are unstable, so consider Ridge "
                                "or dropping correlated features.")
        else:
            notes.append(REGULARISED_MODELS[algorithm])
            if is_homoscedastic is False:
                notes.append("Residuals are heteroscedastic, so the noisiest observations have too much influence: "
                             "consider transforming the target (e.g. log) or passing sample_weight to fit()")
                notes.append("The penalty biases coefficients by design, so don't read them as exact effects")

        # OLS relies on all three checks; regularised models mainly need linearity
        needed = {"Linearity": is_linear}
        if is_ols:
            needed.update(Homoscedasticity=is_homoscedastic, Multicollinearity=is_collinear)
        skipped = [name for name, value in needed.items() if value is None]

        conditions = []
        excluded = self._non_numeric_features
        if excluded:
            conditions.append(f"The checks left out non-numeric columns {excluded}, so this verdict is "
                              "conditional: encode them and check again.")
        if skipped:
            conditions.append(f"Not checked: {', '.join(skipped).lower()} (see the check notes and data "
                              "quality summary), so suitability could not be fully assessed.")

        if is_linear is False:
            suitability = "low"
        elif concerns or conditions:
            suitability = "medium"
        elif is_ols:
            suitability = "high"
            concerns.append("Linearity and homoscedasticity hold, with no severe multicollinearity.")
        elif algorithm == "Ridge" and is_collinear:
            suitability = "high"
            concerns.append("The relationship looks linear and features are collinear, which is what Ridge is for.")
        else:
            suitability = "plausible"
            concerns.append("The relationship looks linear, but no check shows that this penalty would help.")

        return self._entry(algorithm, suitability, " ".join(concerns + conditions), notes,
                           self._preprocessing(None if is_ols else self.results["scaling"]),
                           unknown=bool(skipped) and not concerns)

    def _assess_scale_sensitive(self, algorithm):
        if algorithm == "SVR":
            reason = "Kernels can model nonlinear patterns; no check here tests whether one fits this data."
            notes = ["Tune C, epsilon and the kernel"]
        else:
            reason = ("Makes no assumption about the relationship's form; no check here tests whether "
                      "near neighbours have similar targets.")
            notes = ["Tune n_neighbors", "Loses accuracy with many irrelevant features"]
        return self._entry(algorithm, "plausible", reason, notes, self._preprocessing(self.results["scaling"]))

    def _assess_tree(self, algorithm):
        tree_check = self.results["tree_suitability"]
        notes = {
            "RandomForestRegressor": ["Handles nonlinearity and correlated features",
                                      "Cannot extrapolate beyond the training range"],
            "GradientBoostingRegressor": ["Handles nonlinearity", "Needs hyperparameter tuning"],
            "DecisionTreeRegressor": ["Easy to interpret"],
        }[algorithm]
        if not tree_check["tree_suitability"]:
            suitability, reason = "medium", tree_check["notes"]
        elif algorithm == "DecisionTreeRegressor":
            suitability, reason = "medium", "Prone to overfitting; useful as a simple baseline."
        else:
            suitability = "plausible"
            reason = ("Doesn't assume linearity or homoscedasticity, and nothing found rules it out; "
                      "no check here tests how well it would predict.")
        return self._entry(algorithm, suitability, reason, notes, self._preprocessing())

    def recommend_models(self):
        """
        Rank every regression algorithm by suitability, running any checks that haven't run yet.
        Returns a list of dicts with algorithm, suitability, status, preprocessing, reason and notes.
        """
        self._run_checks()
        return self._rank_recommendations([
            self._assess(a) for a in [*LINEAR_MODELS, *TREE_MODELS, *SCALE_SENSITIVE_MODELS]
        ])

    def help_algorithms(self):
        print('RegressionAssumptionsChecker')
        print('Checks linearity, multicollinearity, heteroscedasticity assumptions for the algorithms:')
        print(', '.join(LINEAR_MODELS))
        print('Checks scaling for:')
        print(', '.join(SCALE_SENSITIVE_MODELS))
        print('Checks tree-suitability for:')
        print(', '.join(TREE_MODELS))
        print("Use 'None' to run all checks and make recommendations")
