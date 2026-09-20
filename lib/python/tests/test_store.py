"""Reading a stamped partition, and refusing an unstamped or foreign one."""

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from MLCondensateDistributions import SCHEMA_VERSION, list_partitions, read_partition, read_stamp
from MLCondensateDistributions.store import METADATA_KEY, partition_path


def _write(path, stamp: dict | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(pd.DataFrame({"n": [4, 9], "mean_qt": [1.0e-3, 2.0e-3]}))
    if stamp is not None:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **stamp})
    pq.write_table(table, path)


def _stamp(version=SCHEMA_VERSION):
    return {
        f"{METADATA_KEY}.schema_version": version,
        f"{METADATA_KEY}.moment_convention": "population",
        f"{METADATA_KEY}.source": "swirl_lm",
        f"{METADATA_KEY}.quantities": "mean_qt,m2_qt_qt",
        f"{METADATA_KEY}.sample_sets": "all,cloudfixed",
        f"{METADATA_KEY}.request": "a test",
        f"{METADATA_KEY}.created_utc": "2026-09-18T00:00:00",
        f"{METADATA_KEY}.extra.thermo_substituted": "Lv=2.501e6",
    }


def test_a_stamped_partition_reads_back_with_its_provenance(tmp_path):
    path = partition_path(tmp_path, "swirl_lm", "blocks", "site10") / "data.parquet"
    _write(path, _stamp())

    df, meta = read_partition(tmp_path, "swirl_lm", "blocks", "site10")
    assert len(df) == 2
    assert meta.schema_version == SCHEMA_VERSION
    assert meta.source == "swirl_lm"
    # the comma-joined lists come back as lists, and the extras keep their own names
    assert meta.quantities == ("mean_qt", "m2_qt_qt")
    assert meta.sample_sets == ("all", "cloudfixed")
    assert meta.extra["thermo_substituted"] == "Lv=2.501e6"


def test_an_unstamped_file_is_refused(tmp_path):
    # a file that records no schema is indistinguishable from one written under another grammar, and
    # reading its columns as though they followed this one is how a wrong number reaches a fit
    path = partition_path(tmp_path, "swirl_lm", "blocks", "bare") / "data.parquet"
    _write(path, None)
    with pytest.raises(ValueError, match="schema_version"):
        read_stamp(path)


def test_a_foreign_schema_version_is_refused(tmp_path):
    path = partition_path(tmp_path, "swirl_lm", "blocks", "future") / "data.parquet"
    _write(path, _stamp(version="mlcd-tabular-99"))
    with pytest.raises(ValueError, match="mlcd-tabular-99"):
        read_stamp(path)


def test_a_missing_partition_names_the_path_it_looked_for(tmp_path):
    with pytest.raises(FileNotFoundError, match="absent"):
        read_partition(tmp_path, "swirl_lm", "blocks", "absent")


def test_listing_finds_only_partitions_that_hold_data(tmp_path):
    _write(partition_path(tmp_path, "swirl_lm", "blocks", "b") / "data.parquet", _stamp())
    _write(partition_path(tmp_path, "swirl_lm", "blocks", "a") / "data.parquet", _stamp())
    # a directory with no data file is not a partition
    partition_path(tmp_path, "swirl_lm", "blocks", "empty").mkdir(parents=True)

    assert list_partitions(tmp_path, "swirl_lm", "blocks") == ["a", "b"]
    assert list_partitions(tmp_path, "swirl_lm", "nothing_here") == []
