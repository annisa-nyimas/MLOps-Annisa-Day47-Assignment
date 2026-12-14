
"""app/schemas.py — kontrak input/output API (Pydantic)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


NeighborhoodType = Literal[
    "Blmngtn",
    "Blueste",
    "BrDale",
    "BrkSide",
    "ClearCr",
    "CollgCr",
    "Crawfor",
    "Edwards",
    "Gilbert",
    "IDOTRR",
    "MeadowV",
    "Mitchel",
    "NAmes",
    "NPkVill",
    "NWAmes",
    "NoRidge",
    "NridgHt",
    "OldTown",
    "SWISU",
    "Sawyer",
    "SawyerW",
    "Somerst",
    "StoneBr",
    "Timber",
    "Veenker",
]


class HouseFeatures(BaseModel):
    """Satu rumah = satu baris fitur."""

    LotArea: int = Field(gt=0, examples=[8450])
    GrLivArea: int = Field(gt=0, examples=[1710])
    BedroomAbvGr: int = Field(ge=0, le=20, examples=[3])
    FullBath: int = Field(ge=0, le=20, examples=[2])
    OverallQual: int = Field(ge=1, le=10, examples=[7])
    YearBuilt: int = Field(ge=1800, le=2026, examples=[2003])
    Neighborhood: NeighborhoodType = Field(examples=["CollgCr"])


class PredictionResponse(BaseModel):
    harga_prediksi: int = Field(description="Prediksi harga (USD)")
    model_version: str
    request_id: str
    latency_ms: float
