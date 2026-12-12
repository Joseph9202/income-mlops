"""Request and response models for the inference API.

Ranges and allowed categories are imported from `income_mlops.data.schema`, the same pandera
contract the training data had to satisfy. There is therefore no way for the API's idea of a
valid record to drift from the model's: changing the contract changes both at once.

Only the ten model features are accepted. `sex`, `race`, `fnlwgt` and `education` are not part
of the API surface at all, because they are not model inputs.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from income_mlops.data.schema import (
    MARITAL_STATUS_CATEGORIES,
    NATIVE_COUNTRY_CATEGORIES,
    OCCUPATION_CATEGORIES,
    RELATIONSHIP_CATEGORIES,
    WORKCLASS_CATEGORIES,
)

JsonDict = dict[str, JsonValue]

#: Literal types generated from the data contract, so OpenAPI documents the real categories.
Workclass = Literal[WORKCLASS_CATEGORIES]  # type: ignore[valid-type]
MaritalStatus = Literal[MARITAL_STATUS_CATEGORIES]  # type: ignore[valid-type]
Occupation = Literal[OCCUPATION_CATEGORIES]  # type: ignore[valid-type]
Relationship = Literal[RELATIONSHIP_CATEGORIES]  # type: ignore[valid-type]
NativeCountry = Literal[NATIVE_COUNTRY_CATEGORIES]  # type: ignore[valid-type]

#: Annotated so Pydantic accepts it inside `json_schema_extra`, which wants JSON values.
EXAMPLE_RECORD: JsonDict = {
    "age": 39,
    "education_num": 13,
    "hours_per_week": 40,
    "capital_gain": 2174,
    "capital_loss": 0,
    "workclass": "State-gov",
    "marital_status": "Never-married",
    "occupation": "Adm-clerical",
    "relationship": "Not-in-family",
    "native_country": "United-States",
}


class PredictionRequest(BaseModel):
    """One person's attributes, as the model expects them.

    Nullable fields mirror the three columns the census leaves empty for a noticeable share of
    records; the pipeline imputes them.
    """

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [EXAMPLE_RECORD]},
    )

    age: Annotated[int, Field(ge=17, le=90, description="Age in years (17-90).")]
    education_num: Annotated[
        int, Field(ge=1, le=16, description="Education level, 1 (Preschool) to 16 (Doctorate).")
    ]
    hours_per_week: Annotated[int, Field(ge=1, le=99, description="Usual hours worked per week.")]
    capital_gain: Annotated[
        int, Field(ge=0, le=99_999, description="Capital gains; top-coded at 99999.")
    ]
    capital_loss: Annotated[int, Field(ge=0, le=99_999, description="Capital losses.")]

    workclass: Workclass | None = Field(default=None, description="Employer type; may be null.")
    marital_status: MaritalStatus = Field(description="Marital status.")
    occupation: Occupation | None = Field(default=None, description="Occupation; may be null.")
    relationship: Relationship = Field(description="Role within the household.")
    native_country: NativeCountry | None = Field(
        default=None, description="Country of birth; may be null."
    )


class BatchPredictionRequest(BaseModel):
    """Up to `serving.max_batch_size` records in one call."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"records": [EXAMPLE_RECORD]}]},
    )

    # The cap is also enforced in the route against the configured value; this bound keeps the
    # limit visible in the OpenAPI schema and rejects oversized payloads before parsing them all.
    records: Annotated[list[PredictionRequest], Field(min_length=1, max_length=1000)]


class PredictionResponse(BaseModel):
    """The model's answer for one record."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "probability": 0.8123,
                    "prediction": 1,
                    "label": ">50K",
                    "threshold": 0.351,
                    "model_version": "1",
                }
            ]
        }
    )

    probability: float = Field(ge=0.0, le=1.0, description="P(income > 50K USD).")
    prediction: int = Field(ge=0, le=1, description="1 when probability >= threshold.")
    label: str = Field(description="Human-readable label: '>50K' or '<=50K'.")
    threshold: float = Field(description="Decision threshold chosen on the validation split.")
    model_version: str = Field(description="Registry version of the served model.")


class BatchPredictionResponse(BaseModel):
    """Answers for a batch, in the order the records were sent."""

    predictions: list[PredictionResponse]
    count: int = Field(description="Number of records scored.")
    model_version: str


class HealthResponse(BaseModel):
    """Liveness and readiness in one payload."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    package_version: str


class ModelInfoResponse(BaseModel):
    """What the service is serving, and how well it scored."""

    model_name: str
    model_version: str
    alias: str
    threshold: float
    threshold_strategy: str | None = None
    exported_at: str
    seed: int
    features: dict[str, list[str]]
    test_metrics: dict[str, float]


class ErrorResponse(BaseModel):
    """Error payload returned for handled failures."""

    detail: str
    request_id: str | None = None
