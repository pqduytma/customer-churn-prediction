"""Render an ``EvaluationRun`` as ``reports/model_evaluation_report.md``.

Every number, and every "which model has more ..." answer, is computed from the
run, so the text cannot drift from the metrics files. Statements about one
model being better are only made when the paired bootstrap interval excludes
zero; otherwise the report says the test set cannot separate the models.
"""
from __future__ import annotations

import json

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.evaluate import (
    DEFAULT,
    METRIC_LABELS,
    METRICS,
    RECALL_TARGET,
    SELECTED,
    EvaluationRun,
    model_style,
)

SETTING_LABELS = {DEFAULT: "0.5 (default)", SELECTED: "selected", RECALL_TARGET: "recall target"}


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *["| " + " | ".join(str(v) for v in row) + " |" for row in rows],
    ]


def _name(model: str) -> str:
    return model_style(model)["label"]


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _count_answer(run: EvaluationRun, key: str, noun: str, setting: str = SELECTED) -> str:
    """'Random Forest: 300 vs Logistic Regression: 280' style comparison of a confusion count."""
    counts = {name: r.test_metrics[setting][key] for name, r in run.models.items()}
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])
    if len({v for v in counts.values()}) == 1:
        return f"both models have {ordered[0][1]} {noun}"
    (top, top_v), (low, low_v) = ordered[0], ordered[-1]
    return f"**{_name(top)}** has more {noun}: {top_v} vs {low_v} for {_name(low)} ({top_v - low_v:+d})"


def _paired_row(run: EvaluationRun, metric: str) -> pd.Series | None:
    rows = run.paired[run.paired["metric"] == metric] if not run.paired.empty else run.paired
    return rows.iloc[0] if len(rows) == 1 else None


def _clear(row: pd.Series | None) -> bool:
    return row is not None and (row["ci_low"] > 0 or row["ci_high"] < 0)


def _difference_note(run: EvaluationRun, metric: str) -> str:
    row = _paired_row(run, metric)
    if row is None:
        return ""
    label = METRIC_LABELS[metric]
    verdict = "a clear difference" if _clear(row) else "not a clear difference: the interval contains zero"
    return (f"Paired bootstrap {label} difference ({_name(row['model_a'])} − {_name(row['model_b'])}): "
            f"{row['mean_difference']:+.4f}, {run.config.evaluation.bootstrap_confidence:.0%} interval "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}], {verdict}.")


def _like_for_like(run: EvaluationRun, key: str) -> str:
    """The same count at the shared 0.5 threshold, where only the model differs."""
    return ("At the same threshold 0.5, where only the model differs: "
            + "; ".join(f"{_name(n)} {r.test_metrics[DEFAULT][key]}" for n, r in run.models.items()) + ".")


def _threshold_caveat(run: EvaluationRun) -> str:
    selected = {r.thresholds[SELECTED] for r in run.models.values()}
    if len(selected) == 1:
        return ""
    return (" The selected thresholds differ ("
            + ", ".join(f"{_name(n)} {r.thresholds[SELECTED]:.2f}" for n, r in run.models.items())
            + "), so this comparison mixes the model with its threshold.")


def primary_metric_consistency(run: EvaluationRun) -> str:
    """Does the out-of-fold (training) ordering of the primary metric agree with the test ordering?

    The test bootstrap covers sampling noise of the test rows only. Out-of-fold
    predictions on the training split are an independent look at the same
    question; when they disagree, the test difference is weak evidence.
    """
    row = _paired_row(run, run.config.evaluation.primary_metric)
    if row is None:
        return ""
    metric = run.config.evaluation.primary_metric
    label = METRIC_LABELS[metric]
    a, b = row["model_a"], row["model_b"]
    oof = {n: run.models[n].oof_metrics[SELECTED][metric] for n in (a, b)}
    oof_diff = oof[a] - oof[b]
    test_diff = row["mean_difference"]
    numbers = (f"out-of-fold {label} on the training split is {_name(a)} {oof[a]:.4f} vs {_name(b)} {oof[b]:.4f} "
               f"(difference {oof_diff:+.4f}), against {test_diff:+.4f} on the test set")
    if np.sign(oof_diff) == np.sign(test_diff) and abs(oof_diff) >= abs(test_diff) / 2:
        return f"Consistency check: {numbers}, so the training data points the same way."
    return (f"Consistency check: {numbers}. The training data does **not** reproduce the test-set gap, so the "
            "difference is specific to this test sample more than to the models, and it is small in absolute terms. "
            "The bootstrap interval covers test-sampling noise only, not the variation from training.")


def render_evaluation_report(run: EvaluationRun, paths: Mapping[str, Path]) -> str:
    config = run.config
    evaluation = config.evaluation
    root = config.reports_dir.parent
    names = list(run.models)
    n_test = len(run.y_test)
    n_churn = int(run.y_test.sum())
    majority_accuracy = 1 - n_churn / n_test
    conf = f"{evaluation.bootstrap_confidence:.0%}"
    ci = run.bootstrap_ci.set_index(["model", "metric"])
    decision = run.decision
    rec = run.models[decision.recommended]
    rec_sel = rec.test_metrics[SELECTED]

    def _img(path: Path) -> str:  # image links are relative to the report's own folder
        return Path(os.path.relpath(path, config.reports_dir)).as_posix()

    policy_text = {
        "max_f1": "the threshold with the highest out-of-fold F1",
        "recall_target": f"the highest threshold that still reaches {evaluation.recall_target:.0%} out-of-fold recall",
    }[evaluation.threshold_policy]

    lines: list[str] = [
        "# Model evaluation report (Milestone 5)",
        "",
        "Generated by `python -m src.models.evaluate`. Every number is computed on this run.",
        "",
        "## 1. Protocol",
        "",
        f"- **Models:** the pipelines saved in Milestone 4 ({', '.join(f'`{n}`' for n in names)}), fitted on the "
        f"{run.n_train_rows:,}-row training split. Nothing is refitted on test data.",
        f"- **Test set:** the frozen held-out split, **{n_test:,} customers, {n_churn} churned "
        f"({n_churn / n_test:.2%})**, opened once with `load_split(\"test\", final_evaluation=True)`. Both models "
        "are scored on exactly these rows.",
        f"- **Thresholds were fixed before the test set was opened.** Out-of-fold probabilities on the training "
        f"split (stratified {evaluation.oof_cv.n_splits}-fold `cross_val_predict` with an unfitted copy of each "
        f"selected pipeline) give a threshold curve on the grid {evaluation.threshold_grid[0]:.2f}–"
        f"{evaluation.threshold_grid[-1]:.2f}. The policy `{evaluation.threshold_policy}` picks {policy_text}. "
        f"The recall-target threshold (≥{evaluation.recall_target:.0%} out-of-fold recall) and 0.5 are reported "
        "for comparison.",
        f"- **Order of operations (recorded by the code):** {' → '.join(run.events)}.",
        f"- **Uncertainty:** {evaluation.bootstrap_resamples:,} bootstrap resamples of the test rows, the same "
        f"resamples for both models; {conf} percentile intervals.",
        f"- **Decision rule, declared in `configs/config.yaml` before the test run:** primary metric "
        f"{METRIC_LABELS[evaluation.primary_metric]}; if the paired interval of its difference excludes zero the "
        f"higher model is recommended, otherwise `{evaluation.prefer_when_no_clear_difference}`.",
        "",
        "## 2. Threshold analysis (training split, out-of-fold)",
        "",
        "Both models were trained with `class_weight=\"balanced\"`, which pushes probabilities up, so 0.5 is not a "
        "neutral cut-off. The curves below come from training rows only.",
        "",
        *_table(
            ["Model", "Setting", "Threshold", "OOF precision", "OOF recall", "OOF F1", "Share flagged"],
            [[_name(n), SETTING_LABELS[s], f"{r.thresholds[s]:.2f}",
              f"{r.oof_metrics[s]['precision']:.4f}", f"{r.oof_metrics[s]['recall']:.4f}",
              f"{r.oof_metrics[s]['f1']:.4f}",
              f"{r.oof_metrics[s]['predicted_positive'] / run.n_train_rows:.1%}"]
             for n, r in run.models.items() for s in (DEFAULT, SELECTED, RECALL_TARGET)],
        ),
        "",
        f"![Threshold analysis]({_img(paths['figure_threshold_analysis'])})",
        "",
        "Out-of-fold scores come from fold models trained on 80% of the training rows, while the evaluated "
        "models were fitted on 100%; the thresholds transfer approximately, not exactly.",
        "",
        "## 3. Test-set results",
        "",
        f"### 3.1 Model comparison at the selected threshold ({conf} bootstrap interval)",
        "",
        *_table(
            ["Metric", *[_name(n) for n in names]],
            [[METRIC_LABELS[m],
              *[f"{run.models[n].test_metrics[SELECTED][m]:.4f} [{ci.loc[(n, m), 'ci_low']:.4f}, "
                f"{ci.loc[(n, m), 'ci_high']:.4f}]" for n in names]]
             for m in METRICS]
            + [["Threshold", *[f"{run.models[n].thresholds[SELECTED]:.2f}" for n in names]],
               ["Flagged as churn", *[f"{run.models[n].test_metrics[SELECTED]['predicted_positive']:,} "
                                       f"({run.models[n].test_metrics[SELECTED]['predicted_positive'] / n_test:.1%})"
                                       for n in names]]],
        ),
        "",
        f"Reference: predicting \"no churn\" for every customer scores accuracy **{majority_accuracy:.4f}** on this "
        "test set, with recall 0. ROC-AUC and PR-AUC do not depend on the threshold.",
        "",
        "### 3.2 All threshold settings (`reports/metrics/model_comparison.csv`)",
        "",
        *_table(
            ["Model", "Setting", "Threshold", *[METRIC_LABELS[m] for m in METRICS], "TP", "FP", "FN", "TN"],
            [[_name(row.model), SETTING_LABELS[row.threshold_setting], f"{row.threshold:.2f}",
              *[f"{getattr(row, m):.4f}" for m in METRICS], row.tp, row.fp, row.fn, row.tn]
             for row in run.comparison.itertuples()],
        ),
        "",
        "### 3.3 Paired differences on the test set",
        "",
    ]
    if run.paired.empty:
        lines += ["Only one model was evaluated.", ""]
    else:
        a, b = run.paired.iloc[0]["model_a"], run.paired.iloc[0]["model_b"]
        lines += [
            f"{_name(a)} − {_name(b)}, each at its selected threshold, over the same bootstrap resamples:",
            "",
            *_table(
                ["Metric", "Difference", f"{conf} interval", f"Resamples where {_name(a)} is higher", "Clear?"],
                [[METRIC_LABELS[r.metric], f"{r.mean_difference:+.4f}", f"[{r.ci_low:+.4f}, {r.ci_high:+.4f}]",
                  f"{r.share_a_higher:.1%}", "yes" if (r.ci_low > 0 or r.ci_high < 0) else "no"]
                 for r in run.paired.itertuples()],
            ),
            "",
            "\"Clear\" means the interval excludes zero. The bootstrap reflects sampling noise in a test set of "
            f"{n_test:,} customers; it does not cover the noise of training.",
            "",
        ]

    lines += [
        "### 3.4 Confusion matrices (selected threshold)",
        "",
        f"![Confusion matrices]({_img(paths['figure_confusion_matrix'])})",
        "",
        *_table(
            ["Model", "Threshold", "TN (retained, not flagged)", "FP (retained, flagged)",
             "FN (churned, missed)", "TP (churned, caught)"],
            [[_name(n), f"{r.thresholds[SELECTED]:.2f}", r.test_metrics[SELECTED]["tn"], r.test_metrics[SELECTED]["fp"],
              r.test_metrics[SELECTED]["fn"], r.test_metrics[SELECTED]["tp"]] for n, r in run.models.items()],
        ),
        "",
        "### 3.5 Classification reports (selected threshold)",
        "",
    ]
    for n, r in run.models.items():
        lines += [f"**{_name(n)}** (threshold {r.thresholds[SELECTED]:.2f})", "", "```", r.classification_reports[SELECTED].rstrip(), "```", ""]
    lines += [
        "### 3.6 ROC and precision-recall curves",
        "",
        f"![ROC curve]({_img(paths['figure_roc_curve'])})",
        "",
        f"![Precision-recall curve]({_img(paths['figure_precision_recall_curve'])})",
        "",
        "Markers show each model's selected operating point. The dotted line is a model with no skill: chance on "
        "the ROC plot, the churn rate on the precision-recall plot.",
        "",
    ]

    # ---------------------------------------------------------------- business interpretation
    acc = {n: r.test_metrics[SELECTED]["accuracy"] for n, r in run.models.items()}
    acc_default = {n: r.test_metrics[DEFAULT]["accuracy"] for n, r in run.models.items()}
    recall_default = {n: r.test_metrics[DEFAULT]["recall"] for n, r in run.models.items()}
    has_charges = not run.monthly_charges_test.empty
    y = run.y_test.to_numpy()

    def missed_charges(name: str) -> tuple[float, float]:
        if not has_charges:
            return float("nan"), float("nan")
        pred = run.models[name].test_proba >= run.models[name].thresholds[SELECTED]
        charges = run.monthly_charges_test.to_numpy()
        return float(charges[(y == 1) & ~pred].sum()), float(charges[(y == 1) & pred].sum())

    if not run.baselines.empty:
        from src.models.evaluate import BASELINE_DESCRIPTIONS

        table = run.baselines.pivot_table(index=["kind", "model"], columns="split",
                                          values=["roc_auc", "average_precision"], sort=False)
        rows = []
        for kind, model in table.index:
            label = f"{_name(model)} ({'baseline' if kind == 'baseline' else 'evaluated'})"
            rows.append([label] + [f"{table.loc[(kind, model), (metric, split)]:.3f}"
                                   for metric in ("roc_auc", "average_precision")
                                   for split in ("train_out_of_fold", "test")])
        lines += [
            "### 3.7 Baselines (`reports/metrics/baseline_comparison.csv`)",
            "",
            "What the models add over trivial references. The baselines are fitted on the training split and "
            "never take part in the decision. Threshold-free metrics only.",
            "",
            *[f"- `{name}`: {BASELINE_DESCRIPTIONS[name]}." for name in evaluation.baselines],
            "",
            *_table(["Model", "ROC-AUC (train OOF)", "ROC-AUC (test)", "PR-AUC (train OOF)", "PR-AUC (test)"], rows),
            "",
        ]

    training_record = config.reports_dir / "metrics" / "training_run.json"
    if training_record.is_file():
        trained = json.loads(training_record.read_text(encoding="utf-8")).get("models", {})
        rows = [[_name(name), f"{t['train_roc_auc_in_sample']:.3f}", f"{t['comparison_cv']['roc_auc']['mean']:.3f}",
                 f"{run.models[name].test_metrics[DEFAULT]['roc_auc']:.3f}",
                 f"{t['train_roc_auc_in_sample'] - t['comparison_cv']['roc_auc']['mean']:+.3f}",
                 f"{run.models[name].test_metrics[DEFAULT]['roc_auc'] - t['comparison_cv']['roc_auc']['mean']:+.3f}"]
                for name, t in trained.items() if name in run.models and "comparison_cv" in t]
        if rows:
            lines += [
                "### 3.8 Generalisation (ROC-AUC: training rows, cross-validation, test)",
                "",
                *_table(["Model", "In-sample (train)", "CV (train)", "Test", "Train − CV", "Test − CV"], rows),
                "",
                "The in-sample score is optimistic by construction (the model has seen those rows); a gap there "
                "is memorisation. Generalisation is judged by *Test − CV*: a value near zero means the "
                "cross-validated estimate held on customers the model never saw.",
                "",
            ]

    lines += [
        "## 4. Business interpretation",
        "",
        "All answers use each model's selected threshold unless stated otherwise. Counts are out of "
        f"{n_churn} churners and {n_test - n_churn:,} retained customers in the test set.",
        "",
        "**1. Which model identifies more actual churn customers?** "
        f"{_count_answer(run, 'tp', 'churners caught (true positives)')}. "
        + _difference_note(run, "recall")
        + _threshold_caveat(run) + " "
        + _like_for_like(run, "tp")
        + " How many churners a model catches is mostly a choice of threshold; at the recall-target threshold: "
        + "; ".join(f"{_name(n)} {r.test_metrics[RECALL_TARGET]['tp']} (threshold {r.thresholds[RECALL_TARGET]:.2f})"
                    for n, r in run.models.items()) + ".",
        "",
        "**2. Which model produces more false positives?** "
        f"{_count_answer(run, 'fp', 'false positives (retained customers flagged)')}. "
        + _difference_note(run, "precision") + " " + _like_for_like(run, "fp"),
        "",
        "**3. Which model produces more false negatives?** "
        f"{_count_answer(run, 'fn', 'false negatives (churners missed)')}. "
        + _like_for_like(run, "fn") + " False negatives are churners minus true positives, so this mirrors question 1.",
        "",
        "**4. Why might accuracy be insufficient?** "
        f"Only {n_churn / n_test:.1%} of test customers churn, so a model that never predicts churn already scores "
        f"{majority_accuracy:.4f} accuracy while catching nobody. At 0.5 the models score accuracy "
        + ", ".join(f"{_name(n)} {acc_default[n]:.4f}" for n in names)
        + "; at the selected threshold "
        + ", ".join(f"{_name(n)} {acc[n]:.4f}" for n in names)
        + ". Recall at those two settings is "
        + ", ".join(f"{_name(n)} {recall_default[n]:.3f} → {run.models[n].test_metrics[SELECTED]['recall']:.3f}"
                    for n in names)
        + ". Accuracy weighs a missed churner the same as an unnecessary offer and is dominated by the retained "
        "majority, so it can rise while the model catches fewer churners. Recall, precision, F1 and PR-AUC "
        "describe the churn class directly.",
        "",
        f"**5. Which model is preferable for customer retention?** **{_name(decision.recommended)}**, by the "
        f"pre-declared rule: {decision.reason}. "
        + ("On this test set the primary-metric difference is larger than its sampling noise. "
           + primary_metric_consistency(run)
           if decision.clear_difference else
           "This is a tie-break, not evidence that the recommended model performs better; the two models are "
           "statistically indistinguishable on this test set for the primary metric."),
        "",
        "**6. Business consequences of false positives and false negatives.**",
        "",
        "- **False positive** (a customer who would have stayed is flagged): the retention action is spent "
        "unnecessarily: a discount, a call-centre contact, or a promotion that lowers revenue from a customer who "
        "was not leaving. Too many contacts can also annoy customers. "
        f"With {_name(decision.recommended)} at threshold {rec.thresholds[SELECTED]:.2f}: "
        f"**{rec_sel['fp']} of {rec_sel['predicted_positive']} flagged customers** "
        f"({rec_sel['fp'] / max(rec_sel['predicted_positive'], 1):.0%}) would not have churned.",
        "- **False negative** (a churner is missed): no retention action happens and the customer's revenue is lost, "
        "along with acquisition cost to replace them. "
        f"{_name(decision.recommended)} misses **{rec_sel['fn']} of {n_churn} churners** "
        f"({rec_sel['fn'] / n_churn:.0%})"
        + (f", who together paid **${missed_charges(decision.recommended)[0]:,.2f} per month** "
           f"(their `MonthlyCharges`), against ${missed_charges(decision.recommended)[1]:,.2f} per month for the "
           "churners it catches." if has_charges else ".")
        + "",
        "- **Which error costs more is a business input this project does not have.** Retention offers usually "
        "cost much less than a lost customer, which argues for a lower threshold (more recall, more false "
        "positives); a costly or intrusive retention action argues for a higher one. With a cost per false "
        "positive and per false negative, the threshold should be re-chosen on out-of-fold training predictions "
        "to minimise expected cost, not tuned on this test set.",
        "",
        "## 5. Recommendation and rationale",
        "",
        f"- **Model:** {_name(decision.recommended)}, with the `{evaluation.threshold_policy}` threshold "
        f"**{rec.thresholds[SELECTED]:.2f}** chosen on training out-of-fold predictions.",
        f"- **Expected behaviour (test set):** flags {rec_sel['predicted_positive']:,} of {n_test:,} customers "
        f"({rec_sel['predicted_positive'] / n_test:.1%}); catches {rec_sel['recall']:.1%} of churners "
        f"[{ci.loc[(decision.recommended, 'recall'), 'ci_low']:.1%}, {ci.loc[(decision.recommended, 'recall'), 'ci_high']:.1%}]; "
        f"{rec_sel['precision']:.1%} of flagged customers actually churn "
        f"[{ci.loc[(decision.recommended, 'precision'), 'ci_low']:.1%}, {ci.loc[(decision.recommended, 'precision'), 'ci_high']:.1%}].",
        f"- **Why:** {decision.reason}.",
        f"- **How strong the evidence is:** {primary_metric_consistency(run) or 'one model only.'}",
        "- **Not claimed:** that either model is better on metrics whose paired interval contains zero (section 3.3); "
        "that these numbers will hold on future customers (the data is a single snapshot); that the scores "
        "are calibrated probabilities (balanced class weights shift them up, so they rank customers but are "
        "not churn likelihoods; the deployed output is therefore called `churn_score`).",
        "- **If the business sets a different goal** (e.g. \"catch 80% of churners\"), use the recall-target row "
        "of section 3.2, whose threshold was also fixed on training data.",
        "",
        "## 6. Files",
        "",
        *[f"- `{_rel(p, root)}`" for p in paths.values()],
        "- `reports/model_evaluation_report.md` (this file)",
    ]
    return "\n".join(lines) + "\n"


def write_evaluation_report(run: EvaluationRun, paths: Mapping[str, Path]) -> Path:
    out = run.config.reports_dir / "model_evaluation_report.md"
    out.write_text(render_evaluation_report(run, paths), encoding="utf-8")
    return out
