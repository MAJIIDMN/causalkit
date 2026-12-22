"""File datasets: CSV or Parquet, and the Hillstrom email experiment."""

from __future__ import annotations

import gzip
import hashlib
import os
import urllib.request
from http.client import HTTPException
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from causalkit.core.registry import DATASETS
from causalkit.core.schema import DataSchema


class Arms(BaseModel):
    """Two arms of a multi-arm experiment; rows of any other arm are dropped."""

    model_config = ConfigDict(extra="forbid")
    column: str
    treated: str | list[str]
    control: str


def pick_arms(frame: pd.DataFrame, arms: Arms, treatment: str) -> pd.DataFrame:
    if arms.column not in frame:
        raise ValueError(f"arms.column {arms.column!r} is not in the data")
    treated = [arms.treated] if isinstance(arms.treated, str) else arms.treated
    label = frame[arms.column].astype(str)
    absent = sorted({*treated, arms.control} - set(label))
    if absent:
        raise ValueError(f"arms {absent} not found; {arms.column!r} has {sorted(set(label))[:10]}")
    if arms.control in treated:
        raise ValueError(f"arm {arms.control!r} cannot be both treated and control")
    kept = label.isin([*treated, arms.control])
    return frame[kept].assign(**{treatment: label[kept].isin(treated).astype(int)})


class CsvParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: Path
    arms: Arms | None = Field(None, description="Turn a text arm column into the 0/1 treatment.")


class CsvDataset:
    def __init__(self, params: CsvParams, schema: DataSchema):
        self.params = params
        self.schema = schema

    def load(self) -> pd.DataFrame:
        path, arms = self.params.path, self.params.arms
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        if path.suffix == ".parquet" and find_spec("pyarrow") is None:
            raise ImportError("reading Parquet needs the parquet extra: uv sync --extra parquet")
        frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
        return pick_arms(frame, arms, self.schema.treatment) if arms else frame


@DATASETS.register("csv", CsvParams)
def csv_dataset(params: CsvParams, schema: DataSchema) -> CsvDataset:
    """CSV file, or Parquet when the path ends in .parquet (needs the `parquet` extra)."""
    return CsvDataset(params, schema)


HILLSTROM_ROWS = 64_000
# (url, sha256 of the download, sha256 of the CSV inside it). The first host only speaks http, so
# the hash is what makes the file trustworthy.
HILLSTROM_SOURCES = [
    (
        "http://www.minethatdata.com/"
        "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
        "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
        "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
    ),
    (
        "https://hillstorm1.s3.us-east-2.amazonaws.com/hillstorm_no_indices.csv.gz",
        "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f",
        "00a6a868e05a9ffe7382da51629f6d6dce88c5acfc945e79d314ebc78fd3a2c0",
    ),
]
MAX_DOWNLOAD = 10_000_000


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def fetch_hillstrom(path: Path, sources: list[tuple[str, str, str]] = HILLSTROM_SOURCES) -> Path:
    """Download the CSV once. The target appears only after its hash matched."""
    if path.exists():
        if _sha256(path.read_bytes()) not in {csv_hash for _, _, csv_hash in sources}:
            raise ValueError(f"{path} is not the published Hillstrom file; delete it to download")
        return path
    failures = []
    for url, download_hash, _ in sources:
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                content = response.read(MAX_DOWNLOAD + 1)
        except (OSError, HTTPException) as e:
            failures.append(f"{url}: {e}")
            continue
        if _sha256(content) != download_hash:
            failures.append(f"{url}: unexpected content (sha256 differs)")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(gzip.decompress(content) if url.endswith(".gz") else content)
        os.replace(partial, path)
        return path
    raise ConnectionError("could not download Hillstrom data: " + "; ".join(failures))


class HillstromParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arm: Literal["mens", "womens", "any"] = "womens"
    path: Path = Field(Path("data/hillstrom.csv"), description="Download cache (ignored by git).")


HILLSTROM_ARMS = {
    "mens": ["Mens E-Mail"],
    "womens": ["Womens E-Mail"],
    "any": ["Mens E-Mail", "Womens E-Mail"],
}


class Hillstrom:
    def __init__(self, params: HillstromParams, schema: DataSchema):
        self.params = params
        self.schema = schema

    def load(self) -> pd.DataFrame:
        frame = pd.read_csv(fetch_hillstrom(self.params.path))
        if len(frame) != HILLSTROM_ROWS:
            raise ValueError(f"expected {HILLSTROM_ROWS} Hillstrom rows, found {len(frame)}")
        arms = Arms(column="segment", treated=HILLSTROM_ARMS[self.params.arm], control="No E-Mail")
        return pick_arms(frame, arms, self.schema.treatment)


@DATASETS.register("hillstrom", HillstromParams)
def hillstrom(params: HillstromParams, schema: DataSchema) -> Hillstrom:
    """Hillstrom 2008 email experiment, one email arm against no email (network on first use)."""
    return Hillstrom(params, schema)
