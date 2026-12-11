"""Which OMOP schema a cohort query names, and where that answer comes from.

A federated run hands every arm the same parameter table and varies only the cohort
id, so the schema cannot be typed in — four studies live in four schemas. It is
discovered from the cohort instead, and the query carries a placeholder until then.

The quiet failure this guards against is one arm's cohort read through another arm's
schema name: right label, wrong data, no error. Hence the lazy lookup (so nothing
that worked offline starts calling an API) and the hard stops (so nothing is ignored
in silence).
"""

import pytest
import typer

from oadr_cpep import cohort_data as cd
from oadr_cpep.cli import SCHEMA_PLACEHOLDER, _resolve_schema


class _Tables:
    def __init__(self, names):
        self.schemas = [{"name": n, "tables": []} for n in names]


@pytest.fixture
def cb(monkeypatch):
    """A stub Cohort Browser client that records whether it was consulted."""
    calls = []

    class _Client:
        def cohort_tables(self, cohort_id, profilename=""):
            calls.append(cohort_id)
            return _Tables(_Client.names)

    _Client.names = ["immport_sdy524_omop_c"]
    monkeypatch.setattr(cd, "_client", lambda: _Client())
    return calls, _Client


TEMPLATED = f"SELECT person_id FROM {SCHEMA_PLACEHOLDER}.measurement"
LITERAL = "SELECT person_id FROM immport_sdy524_omop_c.measurement"


# ------------------------------------------------------------------ laziness
def test_untemplated_sql_never_calls_the_api(cb):
    """Every .sql written before this existed must keep working offline, unchanged."""
    calls, _ = cb
    assert _resolve_schema((LITERAL, None), None, "abc123", "") is None
    assert calls == []


def test_explicit_schema_short_circuits_discovery(cb):
    calls, _ = cb
    assert _resolve_schema((TEMPLATED, None), "my_schema", "abc123", "") == "my_schema"
    assert calls == []


def test_placeholder_without_a_schema_discovers_it(cb):
    calls, _ = cb
    assert _resolve_schema((TEMPLATED, None), None, "abc123", "") == "immport_sdy524_omop_c"
    assert calls == ["abc123"]


def test_the_target_query_alone_can_trigger_discovery(cb):
    calls, _ = cb
    assert _resolve_schema((LITERAL, TEMPLATED), None, "abc123", "") == "immport_sdy524_omop_c"
    assert calls == ["abc123"]


# ------------------------------------------------------------------ hard stops
def test_schema_with_nothing_to_substitute_is_an_error(cb):
    """Silently ignoring --schema is how an arm ends up reading the wrong study."""
    with pytest.raises(typer.BadParameter, match="no query contains"):
        _resolve_schema((LITERAL, None), "my_schema", "abc123", "")


def test_placeholder_with_no_cohort_to_discover_from_is_an_error(cb):
    with pytest.raises(typer.BadParameter, match="no --cohort-id"):
        _resolve_schema((TEMPLATED, None), None, None, "")


@pytest.mark.parametrize("names", [[], ["a", "b"]])
def test_ambiguous_schema_count_stops_rather_than_guesses(cb, names):
    _calls, client = cb
    client.names = names
    with pytest.raises(SystemExit, match="pass --schema"):
        cd.discover_schema("abc123")


def test_discovery_returns_the_single_schema(cb):
    _calls, client = cb
    client.names = ["omop_data"]
    assert cd.discover_schema("abc123") == "omop_data"
