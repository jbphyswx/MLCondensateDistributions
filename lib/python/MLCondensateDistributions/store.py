"""Reading the tabular store: partitioned Parquet with a metadata stamp saying what produced each file.

A file that records neither its schema nor its moment convention is indistinguishable from one written
by a different engine under a different grammar, so every partition carries that provenance in its
Parquet key-value metadata and a reader refuses a file whose schema version it does not know. Refusing
is the point: reading unknown columns as though they followed this grammar is how a silently wrong
number reaches a fit.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from .schema import SCHEMA_VERSION

#: Key under which the metadata block is written into a Parquet file.
METADATA_KEY = "mlcd"


@dataclass(frozen=True)
class StoreMetadata:
    """What produced a partition."""

    schema_version: str
    moment_convention: str
    source: str
    quantities: tuple[str, ...]
    sample_sets: tuple[str, ...]
    request: str
    created_utc: str
    extra: dict[str, str] = field(default_factory=dict)


def partition_path(root, source: str, product: str, partition: str) -> Path:
    """Directory holding one partition: ``<root>/processed/<source>/<product>/<partition>``."""
    return Path(root).expanduser().resolve() / "processed" / source / product / partition


def data_path(root, source: str, product: str, partition: str) -> Path:
    return partition_path(root, source, product, partition) / "data.parquet"


def manifest_path(root, source: str, product: str, partition: str) -> Path:
    return partition_path(root, source, product, partition) / "manifest.toml"


def _unflatten(raw: dict[str, str]) -> StoreMetadata:
    def get(key, default=""):
        return raw.get(f"{METADATA_KEY}.{key}", default)

    def split(key):
        value = get(key)
        return tuple(value.split(",")) if value else ()

    prefix = f"{METADATA_KEY}.extra."
    extra = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
    return StoreMetadata(
        schema_version=get("schema_version"),
        moment_convention=get("moment_convention"),
        source=get("source"),
        quantities=split("quantities"),
        sample_sets=split("sample_sets"),
        request=get("request"),
        created_utc=get("created_utc"),
        extra=extra,
    )


def read_stamp(path) -> StoreMetadata:
    """The metadata of the Parquet file at ``path``, refusing an unstamped or foreign schema."""
    raw_bytes = pq.read_schema(str(path)).metadata or {}
    raw = {k.decode(): v.decode() for k, v in raw_bytes.items()}
    version = raw.get(f"{METADATA_KEY}.schema_version")
    if version is None:
        raise ValueError(
            f"{path} carries no {METADATA_KEY}.schema_version; it predates the stamped format and "
            "its column grammar is unknown"
        )
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"{path} was written under schema version {version}, but this code reads {SCHEMA_VERSION}"
        )
    return _unflatten(raw)


def read_partition(root, source: str, product: str, partition: str):
    """``(df, metadata)`` for one partition."""
    path = data_path(root, source, product, partition)
    if not path.is_file():
        raise FileNotFoundError(f"no partition at {path}")
    return pd.read_parquet(path), read_stamp(path)


def read_manifest(root, source: str, product: str, partition: str) -> dict:
    with open(manifest_path(root, source, product, partition), "rb") as handle:
        return tomllib.load(handle)


def list_partitions(root, source: str, product: str) -> list[str]:
    """Partition names that hold a data file, sorted."""
    base = Path(root).expanduser().resolve() / "processed" / source / product
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if (p / "data.parquet").is_file())
