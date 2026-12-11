"""Federated rounds: continuing a fit from the previous round's aggregate.

The contract these tests pin down is narrow and easy to break silently:

* a round with no incoming vector must be exactly the round we ran before;
* a round with one must score the *composed* model, not the residual fit;
* coefficients must meet by concept id, not by column name.

Each of those failures is invisible in the output — a cold start, a flattering
R-squared, and a federation that quietly learns nothing all look like ordinary runs.
"""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from oadr_cpep import payload as pl
from oadr_cpep.fit import _ProximalLinear, _incoming_vector


# --------------------------------------------------------------------- fixtures
@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    X = rng.random((60, 4))
    y = X @ np.array([1.0, -2.0, 0.5, 3.0]) + rng.normal(scale=0.3, size=60)
    return X, y


def _agg_doc(coefs, *, intercept=0.0, concept_ids=None, iteration=1):
    entries = [pl.coefficient(f, v, **({"concept_id": concept_ids[f],
                                        "domain_id": "Measurement",
                                        "concept_name": f} if concept_ids else {}))
               for f, v in coefs.items()]
    return pl.aggregate_payload(iteration=iteration, panel="B", algorithm="ridge",
                                coefficients=entries, intercept=intercept)


# ------------------------------------------------------------- proximal estimator
def test_zero_prior_is_the_plain_estimator(data):
    """Round one must be untouched: a zero prior leaves the residual equal to y."""
    X, y = data
    base = lambda: Ridge(alpha=1.0, fit_intercept=False)
    warm = _ProximalLinear(base, np.zeros(4), 0.0).fit(X, y)
    assert np.allclose(warm.coef_, base().fit(X, y).coef_)
    assert warm.intercept_ == pytest.approx(0.0)


def test_matches_the_closed_form_proximal_solution(data):
    """w_in + Ridge(X, y - X w_in) is argmin ||y - Xw||^2 + a||w - w_in||^2, exactly."""
    X, y = data
    w_in, alpha = np.array([0.4, -1.1, 0.2, 2.0]), 1.0
    got = _ProximalLinear(lambda: Ridge(alpha=alpha, fit_intercept=False), w_in, 0.0).fit(X, y)
    want = np.linalg.solve(X.T @ X + alpha * np.eye(4), X.T @ y + alpha * w_in)
    assert np.allclose(got.coef_, want, atol=1e-10)


def test_predict_returns_the_composed_model_not_the_residual_fit(data):
    """The trap: scoring the update alone gives a flattering, meaningless R-squared."""
    X, y = data
    w_in = np.array([0.4, -1.1, 0.2, 2.0])
    m = _ProximalLinear(lambda: Ridge(alpha=1.0, fit_intercept=False), w_in, 0.0).fit(X, y)
    assert np.allclose(m.predict(X), X @ m.coef_ + m.intercept_)
    # and it is genuinely a different number from the residual model's own prediction
    assert np.max(np.abs(m.predict(X) - m._m.predict(X))) > 0.1


def test_intercept_composes(data):
    X, y = data
    m = _ProximalLinear(lambda: Ridge(alpha=1.0), np.zeros(4), 2.5).fit(X, y)
    cold = Ridge(alpha=1.0).fit(X, y)
    assert m.intercept_ == pytest.approx(cold.intercept_, abs=1e-9)


# ------------------------------------------------------------- vector alignment
def test_aligns_by_concept_id_not_column_name(tmp_path):
    """Sites agree on the clinical entity, not on what they call it."""
    doc = _agg_doc({"THEIR_NAME_FOR_IT": 0.9}, concept_ids={"THEIR_NAME_FOR_IT": 3004501})
    p = tmp_path / "agg.json"
    pl.write(doc, p)
    w, b = _incoming_vector(str(p), ["our_name_for_it"],
                            {"our_name_for_it": {"concept_id": 3004501}})
    assert w[0] == pytest.approx(0.9)


def test_unmentioned_local_feature_starts_at_zero(tmp_path):
    doc = _agg_doc({"a": 0.5}, concept_ids={"a": 1})
    p = tmp_path / "agg.json"
    pl.write(doc, p)
    w, _b = _incoming_vector(str(p), ["a", "b"], {"a": {"concept_id": 1},
                                                  "b": {"concept_id": 2}})
    assert list(w) == [pytest.approx(0.5), 0.0]


def test_no_shared_feature_is_an_error_not_a_cold_start(tmp_path):
    """Silently starting cold reads as 'federation did not help' — it must fail loudly."""
    doc = _agg_doc({"a": 0.5}, concept_ids={"a": 1})
    p = tmp_path / "agg.json"
    pl.write(doc, p)
    with pytest.raises(SystemExit, match="shares no feature"):
        _incoming_vector(str(p), ["b"], {"b": {"concept_id": 999}})


def test_intercept_is_carried_from_the_aggregate(tmp_path):
    doc = _agg_doc({"a": 0.5}, intercept=-1.25, concept_ids={"a": 1})
    p = tmp_path / "agg.json"
    pl.write(doc, p)
    _w, b = _incoming_vector(str(p), ["a"], {"a": {"concept_id": 1}})
    assert b == pytest.approx(-1.25)


# ----------------------------------------------- the leak the warning has to catch
def _write(tmp_path, doc, name="agg.json"):
    import json
    path = tmp_path / name
    path.write_text(json.dumps(doc))
    return str(path)


def test_warns_when_the_aggregate_contains_this_site_itself(tmp_path, caplog):
    """A prior built partly from this site has already seen the held-out subjects.

    The cross-validated score that follows is optimistic by an amount nothing at the
    site can measure, and it looks exactly like a clean one. Saying so is the whole
    of the fix available here; the clean fix is an aggregate emitted without the site.
    """
    doc = _agg_doc({"a": 1.0, "b": -0.5})
    doc["input_models"] = [{"site": "SDY524", "iteration": 1},
                           {"site": "SDY569", "iteration": 1}]
    with caplog.at_level("WARNING"):
        _incoming_vector(_write(tmp_path, doc), ["a", "b"], {}, site="SDY524")
    assert "INCLUDING SDY524" in caplog.text
    assert "optimistic" in caplog.text


def test_silent_when_the_aggregate_left_this_site_out(tmp_path, caplog):
    doc = _agg_doc({"a": 1.0})
    doc["input_models"] = [{"site": "SDY569", "iteration": 1},
                           {"site": "SDY797", "iteration": 1}]
    with caplog.at_level("WARNING"):
        _incoming_vector(_write(tmp_path, doc), ["a"], {}, site="SDY524")
    assert "INCLUDING" not in caplog.text, "a leave-self-out aggregate needs no warning"


def test_no_site_given_cannot_check_so_stays_quiet(tmp_path, caplog):
    """Standalone use passes no site; a warning there would be a guess."""
    doc = _agg_doc({"a": 1.0})
    doc["input_models"] = [{"site": "SDY524", "iteration": 1}]
    with caplog.at_level("WARNING"):
        _incoming_vector(_write(tmp_path, doc), ["a"], {})
    assert "INCLUDING" not in caplog.text
