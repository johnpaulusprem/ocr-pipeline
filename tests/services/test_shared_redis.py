"""Tests for RedisStreamClient using AsyncMock (no real Redis needed)."""

import json
from unittest.mock import AsyncMock

import pytest

from ocr_pipeline.shared.models import JobMessage
from ocr_pipeline.shared.redis_streams import RedisStreamClient


@pytest.fixture
def mock_redis():
    return AsyncMock()


@pytest.fixture
def client(mock_redis):
    return RedisStreamClient(mock_redis)


@pytest.mark.asyncio
async def test_publish_serializes_model(client, mock_redis):
    """publish() should call xadd with the stream name and JSON-serialized model."""
    msg = JobMessage(job_id="j1", s3_key="docs/file.pdf", file_type="pdf")
    mock_redis.xadd.return_value = b"1234567890-0"

    result = await client.publish("intake", msg)

    mock_redis.xadd.assert_awaited_once()
    call_args = mock_redis.xadd.call_args
    assert call_args[0][0] == "intake"
    payload = call_args[0][1]
    assert "data" in payload
    parsed = json.loads(payload["data"])
    assert parsed["job_id"] == "j1"
    assert parsed["s3_key"] == "docs/file.pdf"
    assert result == b"1234567890-0"


@pytest.mark.asyncio
async def test_consume_returns_empty_on_no_messages(client, mock_redis):
    """consume() should return [] when xreadgroup returns nothing."""
    mock_redis.xreadgroup.return_value = []

    messages = await client.consume("intake", "grp", "worker-1")

    assert messages == []


@pytest.mark.asyncio
async def test_consume_parses_messages(client, mock_redis):
    """consume() should parse xreadgroup results into dicts with message_id and data."""
    job_data = json.dumps({"job_id": "j1", "s3_key": "k", "file_type": "pdf"})
    mock_redis.xreadgroup.return_value = [
        ("intake", [
            (b"1-0", {b"data": job_data.encode()}),
        ]),
    ]

    messages = await client.consume("intake", "grp", "worker-1")

    assert len(messages) == 1
    assert messages[0]["message_id"] == b"1-0"
    assert messages[0]["data"]["job_id"] == "j1"


@pytest.mark.asyncio
async def test_ack(client, mock_redis):
    """ack() should call xack with the correct stream, group, and message id."""
    await client.ack("intake", "grp", "1-0")

    mock_redis.xack.assert_awaited_once_with("intake", "grp", "1-0")


@pytest.mark.asyncio
async def test_ensure_group_creates_group(client, mock_redis):
    """ensure_group() should call xgroup_create with mkstream=True."""
    await client.ensure_group("intake", "grp")

    mock_redis.xgroup_create.assert_awaited_once_with(
        "intake", "grp", id="0", mkstream=True
    )


@pytest.mark.asyncio
async def test_ensure_group_ignores_exists_error(client, mock_redis):
    """ensure_group() should silently ignore BUSYGROUP errors."""
    mock_redis.xgroup_create.side_effect = Exception(
        "BUSYGROUP Consumer Group name already exists"
    )

    # Should NOT raise
    await client.ensure_group("intake", "grp")


@pytest.mark.asyncio
async def test_health_check(client, mock_redis):
    """health_check() should return True when ping succeeds."""
    mock_redis.ping.return_value = True

    result = await client.health_check()

    assert result is True


@pytest.mark.asyncio
async def test_health_check_fail(client, mock_redis):
    """health_check() should return False when ping raises ConnectionError."""
    mock_redis.ping.side_effect = ConnectionError("Connection refused")

    result = await client.health_check()

    assert result is False
