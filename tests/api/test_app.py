"""Tests for the inference API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from income_mlops.serving.app import REQUEST_ID_HEADER
from tests.api.conftest import TEST_THRESHOLD

HTTP_OK = 200
HTTP_UNPROCESSABLE = 422
HTTP_UNAVAILABLE = 503


# --------------------------------------------------------------------------- operations


def test_health_is_ok_when_the_model_is_loaded(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == HTTP_OK
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "7"


def test_health_reports_degraded_without_a_model(degraded_client: TestClient) -> None:
    """A missing artifact must not crash the process: health still answers 200."""
    response = degraded_client.get("/health")
    assert response.status_code == HTTP_OK
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


def test_model_info_describes_the_served_model(client: TestClient) -> None:
    body = client.get("/model-info").json()
    assert body["model_version"] == "7"
    assert body["alias"] == "champion"
    assert body["threshold"] == pytest.approx(TEST_THRESHOLD)
    assert body["threshold_strategy"] == "max_f1"
    assert "pr_auc" in body["test_metrics"]
    # The sensitive attributes must not appear anywhere in the served feature list.
    all_features = body["features"]["numeric"] + body["features"]["categorical"]
    assert "sex" not in all_features
    assert "race" not in all_features


def test_model_info_is_unavailable_without_a_model(degraded_client: TestClient) -> None:
    assert degraded_client.get("/model-info").status_code == HTTP_UNAVAILABLE


# --------------------------------------------------------------------------- predict


def test_predict_returns_a_complete_payload(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    response = client.post("/predict", json=valid_record)
    assert response.status_code == HTTP_OK

    body = response.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["label"] in (">50K", "<=50K")
    assert body["threshold"] == pytest.approx(TEST_THRESHOLD)
    assert body["model_version"] == "7"


def test_prediction_follows_the_threshold(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    """The label must be derived from the stored threshold, not a hardcoded 0.5."""
    body = client.post("/predict", json=valid_record).json()
    assert body["prediction"] == int(body["probability"] >= body["threshold"])


def test_predict_is_unavailable_without_a_model(
    degraded_client: TestClient, valid_record: dict[str, object]
) -> None:
    assert degraded_client.post("/predict", json=valid_record).status_code == HTTP_UNAVAILABLE


def test_optional_fields_may_be_omitted(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    """workclass, occupation and native_country are nullable in the data contract."""
    payload = {
        key: value
        for key, value in valid_record.items()
        if key not in {"workclass", "occupation", "native_country"}
    }
    assert client.post("/predict", json=payload).status_code == HTTP_OK


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("age", 5),  # below the contract's minimum
        ("age", 150),
        ("education_num", 0),
        ("education_num", 99),
        ("hours_per_week", 0),
        ("hours_per_week", 200),
        ("capital_gain", -1),
        ("capital_loss", -1),
        ("workclass", "Freelancer"),  # not a known category
        ("marital_status", "Married"),
        ("occupation", "Astronaut"),
        ("relationship", "Roommate"),
        ("native_country", "Atlantis"),
        ("age", "forty"),  # wrong type
    ],
)
def test_invalid_input_is_rejected_with_422(
    client: TestClient, valid_record: dict[str, object], field: str, bad_value: object
) -> None:
    response = client.post("/predict", json={**valid_record, field: bad_value})
    assert response.status_code == HTTP_UNPROCESSABLE
    assert field in json.dumps(response.json())


def test_unknown_field_is_rejected(client: TestClient, valid_record: dict[str, object]) -> None:
    """extra='forbid': sending `sex` must fail loudly rather than be ignored."""
    response = client.post("/predict", json={**valid_record, "sex": "Male"})
    assert response.status_code == HTTP_UNPROCESSABLE


def test_missing_required_field_is_rejected(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    payload = {k: v for k, v in valid_record.items() if k != "age"}
    assert client.post("/predict", json=payload).status_code == HTTP_UNPROCESSABLE


# --------------------------------------------------------------------------- batch


def test_batch_returns_one_prediction_per_record(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    records = [valid_record, {**valid_record, "age": 55, "education_num": 9}]
    response = client.post("/predict/batch", json={"records": records})
    assert response.status_code == HTTP_OK

    body = response.json()
    assert body["count"] == len(records)
    assert len(body["predictions"]) == len(records)
    assert body["model_version"] == "7"
    assert all("model_version" in p for p in body["predictions"])


def test_batch_rejects_more_than_the_limit(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    response = client.post("/predict/batch", json={"records": [valid_record] * 1001})
    assert response.status_code == HTTP_UNPROCESSABLE


def test_batch_accepts_exactly_the_limit(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    """The boundary must be inclusive: 1000 is allowed, 1001 is not."""
    response = client.post("/predict/batch", json={"records": [valid_record] * 1000})
    assert response.status_code == HTTP_OK
    assert response.json()["count"] == 1000


def test_empty_batch_is_rejected(client: TestClient) -> None:
    assert client.post("/predict/batch", json={"records": []}).status_code == HTTP_UNPROCESSABLE


def test_batch_matches_single_predictions(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    """Scoring one record alone or inside a batch must give the same probability."""
    single = client.post("/predict", json=valid_record).json()["probability"]
    batched = client.post("/predict/batch", json={"records": [valid_record]}).json()
    assert batched["predictions"][0]["probability"] == pytest.approx(single)


# --------------------------------------------------------------------------- middleware


def test_response_carries_a_request_id(client: TestClient) -> None:
    assert REQUEST_ID_HEADER in client.get("/health").headers


def test_caller_supplied_request_id_is_echoed(client: TestClient) -> None:
    response = client.get("/health", headers={REQUEST_ID_HEADER: "abc-123"})
    assert response.headers[REQUEST_ID_HEADER] == "abc-123"


def test_each_request_gets_a_distinct_id(client: TestClient) -> None:
    first = client.get("/health").headers[REQUEST_ID_HEADER]
    second = client.get("/health").headers[REQUEST_ID_HEADER]
    assert first != second


# --------------------------------------------------------------------------- prediction log


def test_predictions_are_appended_to_the_jsonl_log(
    client: TestClient, valid_record: dict[str, object], tmp_path: Path
) -> None:
    client.post("/predict", json=valid_record, headers={REQUEST_ID_HEADER: "req-1"})
    client.post("/predict/batch", json={"records": [valid_record, valid_record]})

    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3

    entry = json.loads(lines[0])
    assert entry["request_id"] == "req-1"
    assert entry["model_version"] == "7"
    assert 0.0 <= entry["probability"] <= 1.0
    assert entry["features"]["age"] == valid_record["age"]
    assert "timestamp" in entry


def test_an_unwritable_log_does_not_break_predictions(
    client: TestClient, valid_record: dict[str, object], tmp_path: Path
) -> None:
    """Observability must never take down the service."""
    from income_mlops.serving.app import app

    # A path whose parent is a file cannot be created.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    app.state.prediction_log = blocker / "predictions.jsonl"

    assert client.post("/predict", json=valid_record).status_code == HTTP_OK


# --------------------------------------------------------------------------- openapi


def test_openapi_documents_the_endpoints_and_examples(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    for path in ("/health", "/model-info", "/predict", "/predict/batch"):
        assert path in schema["paths"]

    request_schema = schema["components"]["schemas"]["PredictionRequest"]
    assert "examples" in request_schema
    # The allowed categories must be documented, not just validated.
    assert "Never-married" in json.dumps(schema["components"]["schemas"])


def test_configured_batch_limit_is_enforced(
    client: TestClient, valid_record: dict[str, object]
) -> None:
    """The route enforces `serving.max_batch_size`, which can be stricter than the schema cap.

    The Pydantic bound (1000) documents the hard ceiling in OpenAPI; the configured limit is
    what an operator actually tunes, so both have to be honoured.
    """
    from income_mlops.serving.app import app

    original = app.state.config
    app.state.config = original.model_copy(
        update={"serving": original.serving.model_copy(update={"max_batch_size": 2})}
    )
    try:
        assert (
            client.post("/predict/batch", json={"records": [valid_record] * 2}).status_code
            == HTTP_OK
        )
        response = client.post("/predict/batch", json={"records": [valid_record] * 3})
        assert response.status_code == HTTP_UNPROCESSABLE
        assert "exceeds the limit of 2" in response.json()["detail"]
    finally:
        app.state.config = original
