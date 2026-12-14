"""Property-based tests (Hypothesis, testing priority 2).

The other tests check chosen examples. These state rules that must hold for
*every* input and let Hypothesis generate hundreds of inputs per rule, shrinking
any failure to the smallest example that breaks it:

1. **Any input either scores or raises the project's own ``InvalidInputError``**,
   never another exception; what scores is well formed, and a customer scores
   the same alone or in a batch.
2. **The calibrator is increasing for any positive slope** (and any intercept),
   stays inside [0, 1], and a non-positive slope is refused when a model loads.
3. **Risk bands, for any valid band layout and calibrator,** cover 0-1 in order,
   put every customer in exactly one band that contains their probability, and
   "decision band or above" is exactly the customers the threshold flags.

They use small synthetic models (no data files, no real artifact). The number of
examples comes from the Hypothesis profile in ``tests/conftest.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, event, given
from hypothesis import strategies as st

from src.config import DECISION_THRESHOLD_EDGE, ConfigError, _parse_risk_bands
from src.models.calibrate import (
    CalibrationError,
    band_consistency,
    resolve_risk_bands,
    risk_band_table,
)
from src.models.persistence import build_model_bundle
from src.models.predict import (
    InvalidInputError,
    _calibration_problems,
    apply_calibration,
    assign_risk_bands,
    predict,
)
from tests.test_model_persistence import LEVELS, _calibration, _fit, synthetic_training_frame

# --------------------------------------------------------------------------- 1. any input record


@pytest.fixture(scope="module", params=[("random_forest", False), ("logistic_regression", True)],
                ids=["rf_plain", "lr_engineered"])
def bundle(request, config):
    X, y, ids = synthetic_training_frame(config.schema)
    model, engineer = request.param
    pipeline = _fit(config, model, engineer, X, y)
    return build_model_bundle(pipeline, model_name=model, threshold=0.5, X_train=X, config=config, train_ids=ids,
                              threshold_source={"setting": "selected", "policy": "test"}, **_calibration(config, 0.5))


NUMERICAL = ("tenure", "MonthlyCharges", "TotalCharges")


def _valid_value(column: str) -> st.SearchStrategy:
    """Values a well-formed raw record could hold, in the formats a CSV or an API might send."""
    if column == "tenure":
        return st.integers(0, 72) | st.integers(0, 72).map(str)
    if column in ("MonthlyCharges", "TotalCharges"):
        top = 120.0 if column == "MonthlyCharges" else 9000.0
        numbers = st.floats(0, top, allow_nan=False)
        return numbers | numbers.map(lambda v: f"{v:.2f}")
    if column == "SeniorCitizen":
        return st.sampled_from([0, 1, "0", "1", "No", "Yes", 0.0, 1.0])
    levels = st.sampled_from(LEVELS[column])
    # Training labels with different case and spacing are mapped back to the training spelling.
    return levels | levels.map(str.upper) | levels.map(lambda v: f"  {v.lower()} ")


def _example_value(column: str):
    return {"tenure": 12, "MonthlyCharges": 70.0, "TotalCharges": "840.00", "SeniorCitizen": 0}.get(
        column, LEVELS.get(column, [None])[0])


# Anything at all: what a broken export, a typo or a hostile caller might put in a cell.
WILD = st.one_of(
    st.none(), st.just(""), st.just("   "), st.just(float("nan")), st.just(float("inf")), st.just(-math.inf),
    st.booleans(), st.integers(), st.integers(-10**30, 10**30), st.sampled_from([10**400, -(10**400), 10**5000]),
    st.floats(), st.text(max_size=20),
    st.from_regex(r"\s*-?\d{1,6}(\.\d{0,4})?\s*", fullmatch=True), st.just("1e400"), st.just("nan"),
    st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=3), st.integers(), max_size=1),
    st.sampled_from([np.int64(3), np.float32(2.5), np.nan, pd.NA, np.bool_(True)]),
)


@st.composite
def raw_records(draw, schema, max_wild: int = 3) -> dict:
    """A customer record: valid values, up to ``max_wild`` replaced by wild ones, a column perhaps dropped
    or extra columns added. Hypothesis shrinks a failure towards the fewest wild values."""
    record = {"customerID": draw(st.text(max_size=12) | st.integers() | st.none() | WILD)}
    for column in schema.feature_columns:
        record[column] = draw(_valid_value(column))
    columns = st.sampled_from(schema.feature_columns)
    for column in draw(st.lists(columns, max_size=max_wild, unique=True)):
        record[column] = draw(WILD)
    if draw(st.integers(0, 4)) == 0:      # about 1 in 5: a missing column
        del record[draw(columns)]
    record.update(draw(st.dictionaries(st.sampled_from(["notes", "Churn", "extra"]), WILD, max_size=2)))
    return record


def _check_scored(result: pd.DataFrame, bundle: dict, n_rows: int) -> None:
    assert len(result) == n_rows
    for column in ("churn_score", "churn_probability"):
        values = result[column].to_numpy(dtype=float)
        assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
    assert set(result["risk_band"]) <= {band["name"] for band in bundle["risk_bands"]}
    flagged = (result["churn_score"] >= bundle["threshold"]).astype(int)
    assert (result["churn_prediction"] == flagged).all()


class TestAnyInputRecord:
    @given(data=st.data())
    def test_a_record_scores_or_raises_invalid_input(self, bundle, config, data):
        record = data.draw(raw_records(config.schema))
        try:
            result = predict(record, bundle)
        except InvalidInputError as error:
            assert error.problems, "the error must say what is wrong"
            event("rejected")
            return
        event("scored")
        _check_scored(result, bundle, 1)

    @given(data=st.data())
    def test_a_batch_scores_or_raises_invalid_input(self, bundle, config, data):
        records = data.draw(st.lists(raw_records(config.schema, max_wild=1), min_size=1, max_size=4))
        try:
            result = predict(records, bundle)
        except InvalidInputError:
            event("rejected")
            return
        event(f"scored a batch of {len(records)}")
        _check_scored(result, bundle, len(records))
        # A batch that scores is made of records that score alone, with the same results.
        for i, record in enumerate(records):
            alone = predict(record, bundle).iloc[0]
            assert alone["churn_score"] == pytest.approx(result.iloc[i]["churn_score"], abs=1e-12)
            assert alone["risk_band"] == result.iloc[i]["risk_band"]

    def test_a_batch_record_missing_a_column_is_rejected_like_a_lone_one(self, bundle, config):
        # Found by the batch rule above: the record used to borrow the column from the batch and be
        # scored with the value imputed, while alone it was rejected.
        complete = {c: _example_value(c) for c in config.schema.feature_columns}
        partial = {c: v for c, v in complete.items() if c != "tenure"}
        with pytest.raises(InvalidInputError, match="missing required columns"):
            predict(partial, bundle)
        with pytest.raises(InvalidInputError, match=r"record 1: missing required columns: \['tenure'\]"):
            predict([complete, partial], bundle)
        assert len(predict([complete, {**partial, "tenure": None}], bundle)) == 2   # a missing value is imputed

    @given(records=st.one_of(st.none(), st.integers(), st.text(max_size=5), st.lists(st.integers(), max_size=3),
                             st.just([]), st.just({}), st.just(pd.DataFrame())))
    def test_input_that_is_not_records_raises_invalid_input(self, bundle, records):
        with pytest.raises(InvalidInputError):
            predict(records, bundle)


# --------------------------------------------------------------------------- 2. the calibrator


SLOPES = st.floats(min_value=1e-6, max_value=1e3, allow_nan=False)
INTERCEPTS = st.floats(min_value=-50, max_value=50, allow_nan=False)
SCORES = st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=2, max_size=60)


class TestCalibrator:
    @given(slope=SLOPES, intercept=INTERCEPTS, scores=SCORES)
    def test_is_increasing_and_inside_0_1_for_any_positive_slope(self, slope, intercept, scores):
        calibrator = {"method": "sigmoid", "slope": slope, "intercept": intercept}
        ordered = np.sort(np.asarray(scores))
        p = apply_calibration(calibrator, ordered)
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        assert (np.diff(p) >= 0).all(), "a higher score must never get a lower probability"

    @given(slope=st.floats(0.05, 20), intercept=st.floats(-5, 5),
           a=st.floats(1e-3, 1 - 1e-3), b=st.floats(1e-3, 1 - 1e-3))
    def test_is_strictly_increasing_where_the_probability_is_not_saturated(self, slope, intercept, a, b):
        low, high = sorted((a, b))
        z = slope * np.log(np.array([low, high]) / (1 - np.array([low, high]))) + intercept
        # Only where float64 can show a difference: away from 0 and 1, and not a rounding-sized step.
        assume(np.abs(z).max() < 30 and z[1] - z[0] > 1e-2)
        p_low, p_high = apply_calibration({"method": "sigmoid", "slope": slope, "intercept": intercept}, [low, high])
        assert p_low < p_high

    @given(slope=st.one_of(st.floats(max_value=0.0), st.just(float("nan")), st.just(float("inf"))),
           intercept=INTERCEPTS)
    def test_a_slope_that_is_not_positive_and_finite_is_refused_on_load(self, slope, intercept):
        bundle = {"calibration": {"method": "sigmoid", "slope": slope, "intercept": intercept},
                  "risk_bands": [], "threshold": 0.5}
        assert _calibration_problems(bundle) == [
            "calibration needs a finite slope > 0 (increasing) and a finite intercept"]


# --------------------------------------------------------------------------- 3. risk bands


@st.composite
def band_layouts(draw) -> list[dict]:
    """A valid ``calibration.risk_bands`` list: 2-6 bands from 0, optionally one decision-threshold edge."""
    starts = draw(st.lists(st.floats(0.001, 0.999), min_size=0, max_size=4, unique=True).map(sorted))
    assume(all(b - a > 1e-9 for a, b in zip(starts, starts[1:])))
    raw = [{"name": "Band 0", "from": 0.0}] + [{"name": f"Band {i + 1}", "from": s} for i, s in enumerate(starts)]
    if draw(st.booleans()) or len(raw) == 1:
        position = draw(st.integers(1, len(raw)))
        raw.insert(position, {"name": "Decision", "from": DECISION_THRESHOLD_EDGE})
    return raw


class TestRiskBands:
    @given(layout=band_layouts(), slope=st.floats(0.2, 5), intercept=st.floats(-3, 3),
           threshold=st.floats(0.01, 0.99), scores=st.lists(st.floats(0.0, 1.0), min_size=1, max_size=80))
    def test_bands_cover_0_1_in_order_and_match_the_flagged_customers(self, layout, slope, intercept, threshold,
                                                                       scores):
        calibrator = {"method": "sigmoid", "slope": slope, "intercept": intercept}
        try:
            bands = resolve_risk_bands(_parse_risk_bands(layout), calibrator, threshold)
        except CalibrationError:
            # Refused only when the calibrated threshold does not fit between its neighbours.
            edge = float(apply_calibration(calibrator, [threshold])[0])
            position = next(i for i, b in enumerate(layout) if b["from"] == DECISION_THRESHOLD_EDGE)
            below = layout[position - 1]["from"]
            above = layout[position + 1]["from"] if position + 1 < len(layout) else 1.0
            assert not below < edge < above
            return

        # Cover 0-1 in order: start at 0, strictly increasing, the last band ends at 1.
        starts = [band["from_probability"] for band in bands]
        assert starts[0] == 0.0 and all(a < b for a, b in zip(starts, starts[1:])) and starts[-1] < 1.0
        assert [band["name"] for band in bands] == [item["name"] for item in layout]

        # The threshold and its float neighbours are the hardest cases for the decision edge.
        score = np.array([*scores, threshold, np.nextafter(threshold, 0), np.nextafter(threshold, 1)])
        probability = apply_calibration(calibrator, score)
        names = assign_risk_bands(score, probability, bands, threshold)
        position = {band["name"]: i for i, band in enumerate(bands)}
        index = np.array([position[name] for name in names])
        ends = [*starts[1:], 1.0]
        # Every customer is in a band that contains their probability (edges inclusive)...
        assert all(starts[i] <= p <= ends[i] for i, p in zip(index, probability))
        # ...and a higher score never lands in a lower band.
        order = np.argsort(score, kind="stable")
        assert (np.diff(index[order]) >= 0).all()

        # Exactly one band each, every customer counted once.
        table = risk_band_table(np.zeros(len(score), dtype=int), score, probability, bands, threshold, 0.95)
        assert table["n"].sum() == len(score) and table["share"].sum() == pytest.approx(1.0)

        # "Decision band or above" = flagged by the threshold, for every customer.
        if any(band["edge"] == DECISION_THRESHOLD_EDGE for band in bands):
            assert band_consistency(score, names, bands, threshold)["disagreements"] == 0

    @given(starts=st.lists(st.floats(0.001, 0.999), min_size=2, max_size=5, unique=True))
    def test_the_config_refuses_bands_out_of_order(self, starts):
        assume(starts != sorted(starts))
        layout = [{"name": "Band 0", "from": 0.0}] + [{"name": f"Band {i + 1}", "from": s} for i, s in enumerate(starts)]
        with pytest.raises(ConfigError, match="increase strictly"):
            _parse_risk_bands(layout)
