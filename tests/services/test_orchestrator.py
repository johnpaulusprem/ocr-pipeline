import pytest
from unittest.mock import AsyncMock


class TestRegionRouter:
    @pytest.fixture
    def routing_config(self):
        return {
            "surya_labels": ["Text", "Paragraph", "Title", "Header", "Footer", "Table"],
            "lightonocr_labels": ["Handwriting"],
            "skip_labels": ["Figure", "Image"],
            "default_route": "surya",
        }

    def test_text_routes_to_surya(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        assert RegionRouter(routing_config).route("Text") == "surya"

    def test_table_routes_to_surya(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        assert RegionRouter(routing_config).route("Table") == "surya"

    def test_handwriting_routes_to_lightonocr(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        assert RegionRouter(routing_config).route("Handwriting") == "lightonocr"

    def test_figure_routes_to_skip(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        assert RegionRouter(routing_config).route("Figure") == "skip"

    def test_unknown_defaults_to_configured(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        assert RegionRouter(routing_config).route("NewLabel") == "surya"

    def test_custom_routing(self):
        from ocr_pipeline.orchestrator.router import RegionRouter
        custom = {
            "surya_labels": ["PrintedText"],
            "lightonocr_labels": ["Cursive"],
            "skip_labels": ["Logo"],
            "default_route": "lightonocr",
        }
        r = RegionRouter(custom)
        assert r.route("Cursive") == "lightonocr"
        assert r.route("Logo") == "skip"
        assert r.route("Unknown") == "lightonocr"


class TestMerger:
    def test_merge_reading_order(self):
        from ocr_pipeline.orchestrator.merger import merge_regions
        regions = [
            {"region_id": "r1", "page_num": 0, "bbox": [0, 200, 100, 300], "text": "Second"},
            {"region_id": "r0", "page_num": 0, "bbox": [0, 0, 100, 100], "text": "First"},
        ]
        merged = merge_regions(regions)
        assert merged[0]["text"] == "First"
        assert merged[1]["text"] == "Second"

    def test_merge_across_pages(self):
        from ocr_pipeline.orchestrator.merger import merge_regions
        regions = [
            {"region_id": "r1", "page_num": 1, "bbox": [0, 0, 100, 100], "text": "Page 2"},
            {"region_id": "r0", "page_num": 0, "bbox": [0, 0, 100, 100], "text": "Page 1"},
        ]
        merged = merge_regions(regions)
        assert merged[0]["text"] == "Page 1"


class TestJobState:
    @pytest.mark.asyncio
    async def test_create_and_get(self):
        mock_redis = AsyncMock()
        mock_redis.hset = AsyncMock()
        mock_redis.hgetall = AsyncMock(return_value={
            b"status": b"processing", b"total_regions": b"5", b"completed_regions": b"0"
        })
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mgr = JobStateManager(mock_redis, key_prefix="job")
        await mgr.create("j1", total_regions=5, doc_type="prescription")
        state = await mgr.get("j1")
        assert state[b"total_regions"] == b"5"

    @pytest.mark.asyncio
    async def test_increment_completed(self):
        mock_redis = AsyncMock()
        mock_redis.hincrby = AsyncMock(return_value=3)
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mgr = JobStateManager(mock_redis, key_prefix="job")
        count = await mgr.increment_completed("j1")
        assert count == 3

    @pytest.mark.asyncio
    async def test_is_complete_true(self):
        mock_redis = AsyncMock()
        mock_redis.hgetall = AsyncMock(return_value={
            b"total_regions": b"5", b"completed_regions": b"5"
        })
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mgr = JobStateManager(mock_redis, key_prefix="job")
        assert await mgr.is_complete("j1") is True

    @pytest.mark.asyncio
    async def test_is_complete_false(self):
        mock_redis = AsyncMock()
        mock_redis.hgetall = AsyncMock(return_value={
            b"total_regions": b"5", b"completed_regions": b"2"
        })
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mgr = JobStateManager(mock_redis, key_prefix="job")
        assert await mgr.is_complete("j1") is False

    @pytest.mark.asyncio
    async def test_custom_key_prefix(self):
        mock_redis = AsyncMock()
        mock_redis.hset = AsyncMock()
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mgr = JobStateManager(mock_redis, key_prefix="myjob")
        await mgr.create("j1", total_regions=3, doc_type="lab")
        call_args = mock_redis.hset.call_args
        assert call_args[0][0] == "myjob:j1"
