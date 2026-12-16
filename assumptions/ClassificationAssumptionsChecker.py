from overlays.SharedOverlay import SharedOverlay
from overlays.ClassificationOverlay import ClassificationOverlay
from assumptions._common import NO_ALGORITHM_NOTE, BaseAssumptionsChecker, verdict

LINEAR_MODELS = ["LogisticRegression"]
SCALE_SENSITIVE_MODELS = ["SVC", "KNeighborsClassifier"]
TREE_MODELS = ["RandomForestClassifier", "GradientBoostingClassifier", "DecisionTreeClassifier"]

RELEVANT_CHECKS = {
    "LogisticRegression": ["multicollinearity", "class_imbalance", "scaling_issues", "redundancy", "separability"],
    "SVC": ["class_imbalance", "scaling_issues", "separability"],
    "KNeighborsClassifier": ["class_imbalance", "scaling_issues"],
    **{a: ["tree_suitability", "class_imbalance", "scaling_issues"] for a in TREE_MODELS},
}

CLASS_WEIGHT_ADVICE = "Use class_weight='balanced' to compensate for class imbalance."
IMBALANCE_ADVICE = {
    "LogisticRegression": CLASS_WEIGHT_ADVICE,
    "SVC": CLASS_WEIGHT_ADVICE,
    "DecisionTreeClassifier": CLASS_WEIGHT_ADVICE,
    "RandomForestClassifier": CLASS_WEIGHT_ADVICE,
    "GradientBoostingClassifier": "Pass sample_weight=compute_sample_weight('balanced', y) to fit() to compensate for class imbalance.",
    "KNeighborsClassifier": "KNN has no class weighting; consider resampling (e.g. SMOTE or undersampling) for class imbalance.",
}

class ClassificationAssumptionsChecker(BaseAssumptionsChecker):
    CHECKS = ["multicollinearity", "class_imbalance", "scaling_issues", "redundancy", "separability",
              "tree_suitability"]

    def __init__(self, df, target, algorithm=None, visualize=False):
        super().__init__(df, target, algorithm)

        # Suppress individual overlay missingness warnings by setting to False temporarily
        # We'll generate a consolidated missingness report instead.
        # ClassificationOverlay normalises missing tokens, so build it before SharedOverlay.
        self.classification_overlay = ClassificationOverlay(self.df, target, visualize, suppress_missing_warnings=True)
        self.overlay = SharedOverlay(self.df, target, visualize, suppress_missing_warnings=True)

        # Generate consolidated missingness analysis
        self.missingness_analysis = self._generate_missingness_analysis()


    @property
    def assumption_results(self):
        """Backwards-compatible alias for self.results."""
        return self.results

    def _run_check(self, name):
        return {
            "multicollinearity": self.overlay.check_multicollinearity,
            "class_imbalance": self.overlay.check_class_imbalance,
            "scaling_issues": self.overlay.check_scaling,
            "redundancy": self.classification_overlay.check_redundancy,
            "separability": self.classification_overlay.check_separability,
            "tree_suitability": self.overlay.check_tree_suitability,
        }[name]()

    def check_assumptions(self):
        """Run the checks relevant to the algorithm, or run them all and rank every model."""
        results = self.results = {}
        self.report["assumptions"] = results

        if self.algorithm is None:
            print(NO_ALGORITHM_NOTE)
            self.recommend_models()
            return results

        if self.algorithm not in RELEVANT_CHECKS:
            results["status"] = "unknown"
            results["reason"] = f"Algorithm {self.algorithm} not recognized."
            self.help_algorithms()
            return results

        self._run_checks(RELEVANT_CHECKS[self.algorithm])
        scaling = results["scaling_issues"]
        scaling["required_for_model"] = self.algorithm not in TREE_MODELS
        if self.algorithm in LINEAR_MODELS:
            scaling["notes"] += " Scaling is required for this algorithm: its penalty is scale-sensitive."
        elif self.algorithm in SCALE_SENSITIVE_MODELS:
            scaling["notes"] += " Scaling is required for this algorithm."
        else:
            scaling["notes"] += " Scaling is optional for this algorithm."

        entry = self._assess(self.algorithm)
        results.update(status=entry["status"], reason=entry["reason"],
                       preprocessing=entry["preprocessing"], advice=entry["notes"])
        return results

    def help_algorithms(self):
        print('ClassificationAssumptionsChecker')
        print('Checks multicollinearity, class imbalance, scaling, redundancy and projected class overlap for:')
        print(', '.join(LINEAR_MODELS))
        print('Checks scaling and class imbalance (plus projected class overlap for SVC) for:')
        print(', '.join(SCALE_SENSITIVE_MODELS))
        print('Checks tree-suitability and class imbalance for:')
        print(', '.join(TREE_MODELS))
        print("Use 'None' to run all checks and make recommendations")

    # =======================================
    # Assessment, shared by single-algorithm checks and the ranking
    # =======================================
    def _assess(self, algorithm):
        """Rate one algorithm from the checks relevant to it.

        No check tests a classifier's own assumptions, so "plausible" is the highest rating here.
        """
        unknown = False
        if algorithm in LINEAR_MODELS:
            suitability, reason, notes = self._assess_logistic()
            unknown = verdict(self.results["multicollinearity"], "has_multicollinearity") is None
        elif algorithm in SCALE_SENSITIVE_MODELS:
            suitability, reason, notes = self._assess_scale_sensitive(algorithm)
        else:
            suitability, reason, notes = self._assess_tree(algorithm)

        if verdict(self.results["class_imbalance"], "is_imbalanced"):
            reason += " " + IMBALANCE_ADVICE[algorithm]
        scaling = None if algorithm in TREE_MODELS else self.results["scaling_issues"]
        return self._entry(algorithm, suitability, reason, notes, self._preprocessing(scaling), unknown)

    def _overlap_notes(self):
        """A 2D projection can't show whether a model will work, so overlap never affects a rating."""
        if verdict(self.results["separability"], "projected_overlap"):
            return ["Classes overlap in a 2D projection, but may still separate using all features"]
        return []

    def _assess_logistic(self):
        is_collinear = verdict(self.results["multicollinearity"], "has_multicollinearity")
        excluded = self._non_numeric_features
        reasons = []
        if is_collinear:
            reasons.append("Multicollinearity detected: keep regularization on (the default L2 penalty) "
                           "and interpret coefficients with care, or drop/combine correlated features.")
        elif is_collinear is None:
            reasons.append("Multicollinearity check was skipped, so suitability could not be fully assessed.")
        if excluded:
            reasons.append(f"The checks left out non-numeric columns {excluded}, so this verdict is "
                           "conditional: encode them and check again.")
        suitability = "medium" if reasons else "plausible"
        if not reasons:
            reasons.append("No severe collinearity, but no check here tests whether a linear boundary fits the classes.")
        return suitability, " ".join(reasons), self._overlap_notes()

    def _assess_scale_sensitive(self, algorithm):
        if algorithm == "SVC":
            return ("plausible",
                    "Kernels can model nonlinear boundaries; no check here tests whether one fits this data.",
                    ["Tune C and the kernel", *self._overlap_notes()])
        return ("plausible",
                "Makes no assumption about the boundary's shape; no check here tests whether near neighbours share a class.",
                ["Tune n_neighbors", "Loses accuracy with many irrelevant features"])

    def _assess_tree(self, algorithm):
        tree_check = self.results["tree_suitability"]
        notes = {
            "RandomForestClassifier": ["Handles nonlinearity and correlated features"],
            "GradientBoostingClassifier": ["Handles nonlinearity", "Needs hyperparameter tuning"],
            "DecisionTreeClassifier": ["Easy to interpret"],
        }[algorithm]
        if not tree_check["tree_suitability"]:
            return "medium", tree_check["notes"], notes
        if algorithm == "DecisionTreeClassifier":
            return "medium", "Prone to overfitting; useful as a simple baseline.", notes
        return ("plausible",
                "Doesn't assume linearity or uncorrelated features, and nothing found rules it out; "
                "no check here tests how well it would predict.", notes)

    def recommend_models(self):
        """
        Rank every classification algorithm by suitability, running any checks that haven't run yet.
        Returns a list of dicts with algorithm, suitability, status, preprocessing, reason and notes.
        """
        self._run_checks()
        return self._rank_recommendations([
            self._assess(a) for a in [*LINEAR_MODELS, *TREE_MODELS, *SCALE_SENSITIVE_MODELS]
        ])
