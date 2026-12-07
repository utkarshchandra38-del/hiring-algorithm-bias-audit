# Case Study 5: Bias Audit of a Hiring Algorithm

An end-to-end fairness audit and explainability workflow built with **IBM AI Fairness 360 (`aif360`)**, **scikit-learn**, and **SHAP**, using the *Adult Census Income* dataset (`income > 50K`) as a proxy for a favorable hiring/shortlisting outcome.

> **Disclaimer:** The Adult Census Income dataset is used strictly as a proxy for demonstration and does not represent real hiring or candidate evaluation data.

## Audit Setup

- **Protected Attribute:** `sex` (`1` = Male [privileged], `0` = Female [unprivileged])
- **Target / Favorable Outcome:** `income` (`1` = `>50K`, `0` = `<=50K`)
- **Dataset Source:** Public copy of the Adult Census dataset (`48,842` rows, `15` columns), cleaned and sampled to `20,000` rows (`random_state=42`), split `70/30` (`14,000` train / `6,000` test, `46` features after one-hot encoding)
- **Baseline Classifier:** Logistic Regression (`StandardScaler` on numeric features, `max_iter=1000`)

## Fairness & Mitigation Results

| Model | Accuracy | Demographic Parity Diff | Equalized Odds Diff |
| :--- | :---: | :---: | :---: |
| **Original** | `0.855` | `0.183` | `0.108` |
| **Reweighing** (Pre-processing) | `0.845` | `0.083` | `0.156` |
| **Post-processing** (`EqOddsPostprocessing`) | `0.828` | `0.092` | `0.036` |

## Key Findings

- **Baseline Disparities:** In the sampled data, `30.61%` of men have `income > 50K` compared to `11.16%` of women. The baseline classifier achieves `0.855` accuracy with a **Demographic Parity Difference** of `0.183` and an **Equalized Odds Difference** of `0.108`.
- **Reweighing:** Assigns instance weights between `0.79` and `2.14` to balance favorable outcome rates across groups before retraining. It reduces Demographic Parity Difference from `0.183` to `0.083` (`0.845` accuracy), but Equalized Odds Difference rises to `0.156`.
- **Equalized Odds Post-processing:** Adjusts test predictions learned from training predictions, lowering Equalized Odds Difference from `0.108` to `0.036` and cutting Demographic Parity Difference to `0.092`, at a larger accuracy trade-off (`0.828`).
- **Individual Explanations (SHAP):** `shap.LinearExplainer` with a `100`-row background sample and a waterfall plot explains individual predictions (such as a test sample with predicted `>50K` probability `0.21` and actual label `0`), showing how features including `sex` contribute directly to the score.

## Takeaways

1. Fairness metrics can trade off against one another; mitigation choices should match the specific fairness requirement and risk tolerance.
2. Bias mitigation typically involves a trade-off with overall predictive accuracy.
3. Because `income` is only a proxy here, real-world hiring pipelines require a formal domain audit and should avoid direct or proxy use of sensitive attributes like `sex`.