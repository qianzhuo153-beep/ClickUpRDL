from __future__ import annotations

from pathlib import Path
from typing import List

import yaml
from pydantic import BaseModel, Field


class StockConfig(BaseModel):
    symbol: str
    name: str
    initial_belief: float = Field(ge=0.0, le=1.0)
    threshold_buy: float = Field(ge=0.0, le=1.0)
    threshold_sell: float = Field(ge=0.0, le=1.0)


class MarketParams(BaseModel):
    lmsr_b: float = Field(gt=0)
    update_interval: int = Field(gt=0)
    max_retries: int = Field(ge=1)


class AppConfig(BaseModel):
    stocks: List[StockConfig]
    market_params: MarketParams


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return AppConfig(**data)
