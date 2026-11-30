import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from graph.pilot import chunks
from preprocessing.features import CONTINUOUS, BINARY


def test_feature_only_chunks_do_not_load_label_columns(tmp_path):
    day = "2026-06-21"
    folder = tmp_path / f"date={day}" / "type=normal"
    folder.mkdir(parents=True)
    n = 30
    rng = np.random.default_rng(31)
    columns = {}
    for name in CONTINUOUS:
        columns[name] = pa.array(rng.normal(size=n), type=pa.float64())
    for name in BINARY:
        columns[name] = pa.array(rng.integers(0, 2, size=n), type=pa.uint8())
    columns["src_port"] = pa.array(np.full(n, 443), type=pa.int64())
    columns["dst_port"] = pa.array(np.full(n, 53000), type=pa.int64())
    columns["tos"] = pa.array(np.zeros(n), type=pa.int64())
    start = np.datetime64("2026-06-21T00:00:00", "us")
    timestamps = start + np.arange(n).astype("timedelta64[s]")
    columns["flow_start"] = pa.array(timestamps, type=pa.timestamp("us"))

    # These fields would fail canonicalize's integer conversion if loaded.
    columns["label_binary"] = pa.array(["attack"] * n, type=pa.string())
    columns["label_multiclass"] = pa.array(["malicious"] * n, type=pa.string())
    pq.write_table(pa.table(columns), folder / "flows.parquet")

    result = list(chunks(
        tmp_path, day, batch_size=n, sample_rows=None,
        feature_only=True, return_metadata=False,
    ))
    assert len(result) == 1
    assert isinstance(result[0], np.ndarray)
    assert result[0].shape == (n, 25)
