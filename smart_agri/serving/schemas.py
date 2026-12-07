"""Request/response shapes. FastAPI validates against these and publishes them
in the OpenAPI docs at /docs, so clients know exactly what to send and expect."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str
    model_loaded: bool
    model_id: str | None = None
    data_as_of: date | None = None


class CropInfo(BaseModel):
    id: str
    name_en: str
    moa_name: str
    producing_counties: list[str]


class CountyInfo(BaseModel):
    id: str
    name_en: str
    name_zh: str
    lat: float
    lon: float


class Forecast(BaseModel):
    crop: str
    name_en: str
    unit: str = "NT$/kg (wholesale, volume-weighted across markets)"
    based_on_week: date = Field(description="Monday of the last complete week of data")
    target_week: date = Field(description="Monday of the week being forecast")
    last_price: float
    forecast_price: float
    low_price: float = Field(description="10th percentile - 80% interval lower bound")
    high_price: float = Field(description="90th percentile - 80% interval upper bound")
    change_pct: float
    stale: bool = Field(description="True if the crop has not traded recently (e.g. out of season)")


class SuitabilityDetail(BaseModel):
    score: float | None
    limiting_factor: str | None
    factor_scores: dict[str, float | None]
    inputs: dict[str, float | str | None]


class Recommendation(BaseModel):
    rank: int
    crop: str
    name_en: str
    suitability: SuitabilityDetail
    price_index: float | None = Field(
        None, description="Forecast price / median price for the same weeks over the past 3 years (1.0 = normal)")
    forecast: Forecast | None = None


class RecommendResponse(BaseModel):
    county: CountyInfo
    note: str
    recommendations: list[Recommendation]


class PredictRequest(BaseModel):
    """Advanced: forecast from your own feature values (what-if analysis)."""
    crop: str
    price: float = Field(gt=0, description="This week's price, NT$/kg")
    features: dict[str, float | None] = Field(description="Values for the model's features; missing ones are NaN")


class PredictResponse(BaseModel):
    crop: str
    forecast_price: float
    low_price: float
    high_price: float
    model_id: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    sources: list[str | None]
