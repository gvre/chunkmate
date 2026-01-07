import asyncio
import logging
from typing import ClassVar

import pytest

from chunkmate.chunkers import AsyncChunker, Chunk
from chunkmate.splitters import Splitter


class MockSplitter(Splitter):
    """Mock splitter for testing purposes."""

    type: ClassVar[str] = "mock"

    def split(self, text: str) -> list[Chunk]:
        return [Chunk(text=text, token_count=len(text.split()), metadata={})]

    def can_handle(self, text: str) -> bool:
        return True


class MockAsyncMetadataGenerator:
    """Mock async metadata generator for testing."""

    def __init__(self, context_prefix: str = "Context"):
        self.context_prefix = context_prefix
        self.call_count = 0
        self.call_order = []

    def get_max_concurrency(self) -> int | None:
        return None

    async def generate_metadata(self, text: str, chunk_text: str) -> dict:
        self.call_count += 1
        self.call_order.append(chunk_text[:20])
        # Simulate async I/O operation
        await asyncio.sleep(0.01)
        return {"context": f"{self.context_prefix}: {chunk_text[:50]}"}


class TestAsyncChunkerInit:
    """Tests for AsyncChunker initialization."""

    def test_init_default_splitters(self):
        """Test that AsyncChunker initializes with default splitters."""
        chunker = AsyncChunker()
        assert chunker._splitters is not None
        assert "text" in chunker._splitters
        assert "markdown" in chunker._splitters
        assert "json" in chunker._splitters
        assert "html" in chunker._splitters

    def test_init_with_custom_splitters(self):
        """Test initialization with custom splitters."""
        custom_splitter = MockSplitter()
        chunker = AsyncChunker(splitters={"custom": custom_splitter})
        assert "custom" in chunker._splitters
        assert chunker._splitters["custom"] is custom_splitter

    def test_init_with_context_generator(self):
        """Test initialization with metadata generator."""
        generator = MockAsyncMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        assert chunker.metadata_generators == [generator]

    def test_init_with_list_of_metadata_generators(self):
        """Test initialization with a list of metadata generators."""
        generator1 = MockAsyncMetadataGenerator(context_prefix="Gen1")
        generator2 = MockAsyncMetadataGenerator(context_prefix="Gen2")
        chunker = AsyncChunker(metadata_generators=[generator1, generator2])
        assert chunker.metadata_generators == [generator1, generator2]

    def test_init_with_all_parameters(self):
        """Test initialization with all parameters."""
        custom_splitter = MockSplitter()
        generator = MockAsyncMetadataGenerator()
        logger = logging.getLogger("test")
        chunker = AsyncChunker(
            splitters={"custom": custom_splitter},
            extension_map={"txt": "custom"},
            logger=logger,
            metadata_generators=generator,
        )
        assert "custom" in chunker._splitters
        assert generator in chunker.metadata_generators
        assert chunker.logger is logger


@pytest.mark.asyncio
class TestAsyncChunkerSplit:
    """Tests for AsyncChunker.split() method."""

    async def test_split_with_text_string(self):
        """Test splitting a text string."""
        chunker = AsyncChunker()
        text = "This is a test document with some content."
        chunks = await chunker.split(text)
        assert len(chunks) > 0
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    async def test_split_with_file_path(self, tmp_path):
        """Test splitting a file."""
        file_path = tmp_path / "test.md"
        file_path.write_text("# Test\n\nThis is a test document.")
        chunker = AsyncChunker()
        chunks = await chunker.split(file_path)
        assert len(chunks) > 0
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    async def test_split_with_metadata(self):
        """Test splitting with custom metadata."""
        chunker = AsyncChunker()
        text = "Test content"
        metadata = {"source": "test", "category": "unit_test"}
        chunks = await chunker.split(text, metadata=metadata)
        assert all(chunk.metadata.get("source") == "test" for chunk in chunks)
        assert all(chunk.metadata.get("category") == "unit_test" for chunk in chunks)

    async def test_split_without_context_generator(self):
        """Test that split works without context generator."""
        chunker = AsyncChunker()
        text = "Test content without context generation."
        chunks = await chunker.split(text)
        assert len(chunks) > 0
        assert all("context" not in chunk.metadata for chunk in chunks)


@pytest.mark.asyncio
class TestAsyncMetadataGeneration:
    """Tests for async metadata generation."""

    async def test_add_metadata_with_generator(self):
        """Test that metadata is added to all chunks."""
        generator = MockAsyncMetadataGenerator(context_prefix="TestContext")
        chunker = AsyncChunker(metadata_generators=generator)
        text = "# Header\n\nParagraph 1.\n\n## Subheader\n\nParagraph 2."
        chunks = await chunker.split(text)
        assert len(chunks) > 0
        assert all("context" in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata["context"].startswith("TestContext:") for chunk in chunks)

    async def test_add_metadata_calls_generator_for_each_chunk(self):
        """Test that generator is called once per chunk."""
        generator = MockAsyncMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        text = "# Header 1\n\nContent 1.\n\n# Header 2\n\nContent 2."
        chunks = await chunker.split(text)
        assert generator.call_count == len(chunks)

    async def test_add_metadata_parallel_execution(self):
        """Test that metadata generation runs in parallel."""
        import time

        class SlowMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                await asyncio.sleep(0.1)  # Simulate slow API call
                return {"context": f"Context for: {chunk_text[:20]}"}

        generator = SlowMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        # Create content with multiple sections that will be split
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(5)])

        start_time = time.perf_counter()
        chunks = await chunker.split(text)
        elapsed = time.perf_counter() - start_time

        # With parallel execution, chunks should be processed concurrently
        # The key test is that total time is less than sequential would be
        num_chunks = len(chunks)
        assert num_chunks >= 1
        # If sequential, would take num_chunks * 0.1s. Parallel should be much faster
        expected_sequential_time = num_chunks * 0.1
        assert elapsed < expected_sequential_time * 0.6  # Allow 60% of sequential time

    async def test_add_metadata_with_max_concurrency(self):
        """Test that generator's max_concurrency limits concurrent operations."""
        call_times = []

        class TrackingMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return 2  # Generator-level limit

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                call_times.append(asyncio.get_event_loop().time())
                await asyncio.sleep(0.05)
                return {"context": f"Context: {chunk_text[:20]}"}

        generator = TrackingMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        # Create content that will be split into multiple chunks
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(6)])

        chunks = await chunker.split(text)
        assert len(chunks) >= 1
        assert len(call_times) >= len(chunks)

        # With max_concurrency=2, if we have more than 2 chunks, calls should be staggered
        if len(chunks) > 2:
            time_diffs = [call_times[i + 1] - call_times[i] for i in range(len(call_times) - 1)]
            # Some time differences should be non-negligible (indicating rate limiting)
            assert any(diff > 0.02 for diff in time_diffs)

    async def test_add_metadata_without_max_concurrency(self):
        """Test unlimited concurrency when max_concurrency is None."""
        call_times = []

        class TrackingMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                call_times.append(asyncio.get_event_loop().time())
                await asyncio.sleep(0.01)
                return {"context": f"Context: {chunk_text[:20]}"}

        generator = TrackingMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        # Create content that will be split into multiple chunks
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(5)])

        chunks = await chunker.split(text)
        assert len(chunks) >= 1
        assert len(call_times) >= len(chunks)

        # With unlimited concurrency, all calls should start nearly simultaneously
        if len(call_times) > 1:
            time_diffs = [call_times[i + 1] - call_times[i] for i in range(len(call_times) - 1)]
            # Most calls should start within a very short time (allow some variance)
            quick_starts = sum(1 for diff in time_diffs if diff < 0.02)
            assert quick_starts >= len(time_diffs) * 0.5  # At least 50% should be quick

    async def test_add_metadata_preserves_existing_metadata(self):
        """Test that metadata generation preserves existing metadata."""
        generator = MockAsyncMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        text = "Test content"
        metadata = {"source": "test_file.md", "author": "Alice"}
        chunks = await chunker.split(text, metadata=metadata)
        assert all(chunk.metadata.get("source") == "test_file.md" for chunk in chunks)
        assert all(chunk.metadata.get("author") == "Alice" for chunk in chunks)
        assert all("context" in chunk.metadata for chunk in chunks)

    async def test_add_metadata_returns_chunks_unchanged_when_no_generator(self):
        """Test that _add_metadata returns chunks unchanged when metadata_generators is empty."""
        chunker = AsyncChunker(metadata_generators=None)
        text = "Full document text"
        chunks = [
            Chunk(text="Chunk 1", token_count=2, metadata={"id": 1}),
            Chunk(text="Chunk 2", token_count=2, metadata={"id": 2}),
        ]

        # Call _add_metadata directly
        result_chunks = await chunker._add_metadata(text, chunks)

        # Should return the exact same list
        assert result_chunks is chunks
        assert len(result_chunks) == 2
        assert result_chunks[0].text == "Chunk 1"
        assert result_chunks[1].text == "Chunk 2"
        # No context should be added
        assert "context" not in result_chunks[0].metadata
        assert "context" not in result_chunks[1].metadata

    async def test_add_metadata_with_multiple_generators(self):
        """Test that multiple metadata generators are applied sequentially."""

        class ContextGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                await asyncio.sleep(0.01)
                return {"context": f"Context: {chunk_text[:20]}"}

        class KeywordGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                await asyncio.sleep(0.01)
                return {"keywords": ["test", "keyword"], "keyword_count": 2}

        chunker = AsyncChunker(metadata_generators=[ContextGenerator(), KeywordGenerator()])
        text = "# Test\n\nSome content here."
        chunks = await chunker.split(text)

        # Verify all chunks have metadata from both generators
        assert len(chunks) > 0
        for chunk in chunks:
            assert "context" in chunk.metadata
            assert chunk.metadata["context"].startswith("Context:")
            assert "keywords" in chunk.metadata
            assert chunk.metadata["keywords"] == ["test", "keyword"]
            assert "keyword_count" in chunk.metadata
            assert chunk.metadata["keyword_count"] == 2

    async def test_add_metadata_with_per_generator_max_concurrency(self):
        """Test that each generator can have its own max_concurrency limit."""
        slow_call_times = []
        fast_call_times = []

        class SlowGenerator:
            def get_max_concurrency(self) -> int | None:
                return 2  # Limited concurrency

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                slow_call_times.append(asyncio.get_event_loop().time())
                await asyncio.sleep(0.05)
                return {"slow": "data"}

        class FastGenerator:
            def get_max_concurrency(self) -> int | None:
                return 100  # High concurrency

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                fast_call_times.append(asyncio.get_event_loop().time())
                await asyncio.sleep(0.01)
                return {"fast": "data"}

        chunker = AsyncChunker(metadata_generators=[SlowGenerator(), FastGenerator()])
        # Create content that will be split into multiple chunks
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(6)])

        chunks = await chunker.split(text)
        assert len(chunks) >= 1

        # Verify both generators were called
        assert len(slow_call_times) >= len(chunks)
        assert len(fast_call_times) >= len(chunks)

        # SlowGenerator with max_concurrency=2 should have staggered calls
        if len(chunks) > 2:
            slow_time_diffs = [slow_call_times[i + 1] - slow_call_times[i] for i in range(len(slow_call_times) - 1)]
            # Some time differences should be significant (indicating rate limiting)
            assert any(diff > 0.02 for diff in slow_time_diffs)

        # FastGenerator with high max_concurrency should have mostly simultaneous calls
        if len(fast_call_times) > 1:
            fast_time_diffs = [fast_call_times[i + 1] - fast_call_times[i] for i in range(len(fast_call_times) - 1)]
            # Most calls should start quickly
            quick_starts = sum(1 for diff in fast_time_diffs if diff < 0.02)
            assert quick_starts >= len(fast_time_diffs) * 0.5

        # Verify metadata was added correctly
        for chunk in chunks:
            assert "slow" in chunk.metadata
            assert "fast" in chunk.metadata
            assert chunk.metadata["slow"] == "data"
            assert chunk.metadata["fast"] == "data"

    async def test_add_metadata_generator_without_max_concurrency_unlimited(self):
        """Test that generators without max_concurrency have unlimited concurrency."""
        call_times = []

        class GeneratorWithoutLimit:
            def get_max_concurrency(self) -> int | None:
                return None  # No rate limiting

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                call_times.append(asyncio.get_event_loop().time())
                await asyncio.sleep(0.01)
                return {"data": "test"}

        chunker = AsyncChunker(metadata_generators=[GeneratorWithoutLimit()])
        # Create content that will be split into multiple chunks
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(5)])

        chunks = await chunker.split(text)
        assert len(chunks) >= 1
        assert len(call_times) >= len(chunks)

        # With unlimited concurrency, all calls should start nearly simultaneously
        if len(call_times) > 1:
            time_diffs = [call_times[i + 1] - call_times[i] for i in range(len(call_times) - 1)]
            # Most calls should start quickly
            quick_starts = sum(1 for diff in time_diffs if diff < 0.02)
            assert quick_starts >= len(time_diffs) * 0.5  # At least 50% should be quick

        # Verify metadata was added
        for chunk in chunks:
            assert "data" in chunk.metadata
            assert chunk.metadata["data"] == "test"


@pytest.mark.asyncio
class TestAsyncMetadataGenerationErrors:
    """Tests for error handling in async metadata generation."""

    async def test_metadata_generation_failure_raises_exception_group(self):
        """Test that metadata generation failures are collected in ExceptionGroup."""

        class FailingMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                raise ValueError("Metadata generation failed")

        generator = FailingMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        text = "# Header\n\nContent"

        with pytest.raises(ExceptionGroup) as exc_info:
            await chunker.split(text)

        # Verify the exception group contains our ValueError
        exception_group = exc_info.value
        assert len(exception_group.exceptions) > 0
        assert any(isinstance(e, ValueError) for e in exception_group.exceptions)

    async def test_partial_metadata_generation_failure(self):
        """Test handling of partial failures in metadata generation."""
        call_count = 0

        class PartiallyFailingMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                nonlocal call_count
                call_count += 1
                if call_count % 2 == 0:
                    raise RuntimeError(f"Failed for chunk {call_count}")
                return {"context": f"Success: {chunk_text[:20]}"}

        generator = PartiallyFailingMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        # Create content that will be split into multiple chunks
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(6)])

        with pytest.raises(ExceptionGroup) as exc_info:
            await chunker.split(text)

        # Should have at least one exception (some chunks fail)
        assert len(exc_info.value.exceptions) >= 1
        assert all(isinstance(e, RuntimeError) for e in exc_info.value.exceptions)

    async def test_metadata_generation_different_exception_types(self):
        """Test that different exception types are collected properly."""
        call_count = 0

        class MultiExceptionMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                nonlocal call_count
                call_count += 1
                if call_count == 1:
                    raise ValueError("First error")
                elif call_count == 2:
                    raise RuntimeError("Second error")
                else:
                    return {"context": f"Success: {chunk_text[:20]}"}
                    raise KeyError("Third error")

        generator = MultiExceptionMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        # Create content that will be split into at least 3 chunks
        text = "\n\n".join([f"# Header {i}\n\n{'Content ' * 100} {i}" for i in range(5)])

        with pytest.raises(ExceptionGroup) as exc_info:
            await chunker.split(text)

        exceptions = exc_info.value.exceptions
        assert len(exceptions) >= 1
        # At least one type of exception should be present
        exception_types = {type(e).__name__ for e in exceptions}
        assert len(exception_types) >= 1

    async def test_metadata_generator_returns_non_dict_raises_type_error(self):
        """Test that returning non-dict from metadata generator raises TypeError."""

        class BadMetadataGenerator:
            def get_max_concurrency(self) -> int | None:
                return None

            async def generate_metadata(self, text: str, chunk_text: str) -> str:  # type: ignore[override]
                # Wrong! Should return dict, not string
                return "This is a string, not a dict"

        generator = BadMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)  # type: ignore[arg-type]
        text = "# Test\n\nContent"

        with pytest.raises(ExceptionGroup) as exc_info:
            await chunker.split(text)

        # Verify the exception group contains our TypeError
        exception_group = exc_info.value
        assert len(exception_group.exceptions) > 0
        type_errors = [e for e in exception_group.exceptions if isinstance(e, TypeError)]
        assert len(type_errors) > 0


@pytest.mark.asyncio
class TestAsyncChunkerIntegration:
    """Integration tests for AsyncChunker."""

    async def test_integration_with_custom_splitter_and_metadata(self):
        """Test AsyncChunker with custom splitter and metadata generation."""

        class CustomSplitter(Splitter):
            type = "custom"

            def split(self, text: str) -> list[Chunk]:
                # Split by double newlines
                parts = text.split("\n\n")
                return [
                    Chunk(text=part.strip(), token_count=len(part.split()), metadata={"part": i, "custom": True})
                    for i, part in enumerate(parts)
                    if part.strip()
                ]

            def can_handle(self, text: str) -> bool:
                return True  # Always handle to ensure it's used

        generator = MockAsyncMetadataGenerator(context_prefix="Custom")
        # Only register the custom splitter to ensure it's used
        chunker = AsyncChunker(splitters={"custom": CustomSplitter()}, extension_map={}, metadata_generators=generator)

        # Override the splitter registry to only use our custom one
        chunker._splitters = {"custom": CustomSplitter()}
        chunker._extension_map = {}

        text = "Part 1\n\nPart 2\n\nPart 3"
        chunks = await chunker.split(text)

        assert len(chunks) >= 1
        assert all("context" in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata["context"].startswith("Custom:") for chunk in chunks)
        # Check that the custom splitter was actually used
        assert all("custom" in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata.get("custom") is True for chunk in chunks)

    async def test_integration_file_splitting_with_metadata(self, tmp_path):
        """Test splitting a file with metadata generation."""
        file_path = tmp_path / "test.md"
        # Create content with multiple sections that will be split
        content = "\n\n".join([f"# Section {i}\n\n{'Introduction text ' * 100} {i}" for i in range(5)])
        file_path.write_text(content)

        generator = MockAsyncMetadataGenerator()
        chunker = AsyncChunker(metadata_generators=generator)
        chunks = await chunker.split(file_path, metadata={"source": str(file_path)})

        assert len(chunks) >= 1
        assert all("context" in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata.get("source") == str(file_path) for chunk in chunks)

    async def test_integration_with_rate_limiting_and_metadata(self):
        """Test complete workflow with rate limiting, metadata generation, and custom metadata."""

        class RateLimitedGenerator:
            def __init__(self):
                self.call_count = 0

            def get_max_concurrency(self) -> int | None:
                return 2  # Generator-level rate limiting

            async def generate_metadata(self, text: str, chunk_text: str) -> dict:
                self.call_count += 1
                await asyncio.sleep(0.01)
                return {"context": f"Context: {chunk_text[:50]}"}

        generator = RateLimitedGenerator()
        chunker = AsyncChunker(metadata_generators=generator)

        # Create content that will be split into multiple chunks
        text = "\n\n".join([f"# Section {i}\n\n{'Content text ' * 100} {i}" for i in range(4)])
        metadata = {"document_id": "test_123", "author": "Test Author"}
        chunks = await chunker.split(text, metadata=metadata)

        assert len(chunks) >= 1
        assert all("context" in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata.get("document_id") == "test_123" for chunk in chunks)
        assert all(chunk.metadata.get("author") == "Test Author" for chunk in chunks)
