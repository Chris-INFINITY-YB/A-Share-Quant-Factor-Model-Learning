from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.data.fetch_akshare import AkshareClient, EmptyResponseError
from src.data.storage import write_raw_snapshot
from src.data.validate import validate_ohlc


def test_ohlc_anomaly_is_reported_not_deleted() -> None:
    frame = pd.DataFrame({
        "open": [1.0, 1.0], "high": [1.2, 0.9], "low": [0.8, 0.8], "close": [1.1, 1.1],
        "volume": [1, 1], "amount": [1, 1],
    })
    errors = validate_ohlc(frame)
    assert errors.tolist() == [False, True]
    assert len(frame) == 2


def test_empty_response_retries_and_cannot_be_saved(tmp_path: Path) -> None:
    class EmptyModule:
        __version__ = "test"

        @staticmethod
        def endpoint(**kwargs):
            return pd.DataFrame()

    client = AkshareClient(module=EmptyModule(), max_retries=2, request_interval_seconds=0, request_jitter_seconds=0, retry_backoff_seconds=0, sleep_fn=lambda _: None)
    with pytest.raises(EmptyResponseError):
        client.fetch("endpoint", {}, set())
    with pytest.raises(ValueError):
        write_raw_snapshot(tmp_path, "empty", pd.DataFrame(), symbol="588000", interface="endpoint", parameters={}, fetched_at=datetime.now(timezone.utc), provider_version="test")
    assert not list(tmp_path.rglob("*.parquet"))

