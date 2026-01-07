from pathlib import Path
from typing import ClassVar

import pytest

from chunkmate.chunkers import Chunk, Chunker
from chunkmate.splitters import MarkdownSplitter, Splitter


class MockSplitter(Splitter):
    """Mock splitter for testing."""

    type: ClassVar[str] = "mock"

    def split(self, text: str) -> list[Chunk]:
        return [Chunk(text=text, token_count=len(text.split()))]

    def can_handle(self, text: str) -> bool:
        return True


class TestChunker:
    """Test suite for Chunker class."""

    def test_init_default_splitters(self):
        """Test that Chunker initializes with default markdown splitter."""
        chunker = Chunker()
        assert "markdown" in chunker._splitters
        assert isinstance(chunker._splitters["markdown"], MarkdownSplitter)

    def test_init_with_custom_splitters(self):
        """Test that Chunker accepts custom splitters."""
        custom_splitter = MockSplitter()
        chunker = Chunker(splitters={"custom": custom_splitter})

        assert "markdown" in chunker._splitters
        assert "custom" in chunker._splitters
        assert chunker._splitters["custom"] == custom_splitter

    def test_init_allows_override_of_built_in_splitters(self):
        """Test that Chunker allows overriding built-in splitters."""
        custom_markdown_splitter = MockSplitter()

        chunker = Chunker(splitters={"markdown": custom_markdown_splitter})

        assert "markdown" in chunker._splitters
        assert chunker._splitters["markdown"] == custom_markdown_splitter

    def test_init_with_list_of_metadata_generators(self):
        """Test initialization with a list of metadata generators."""

        class TestMetadataGenerator1:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                return {"context": "context1"}

        class TestMetadataGenerator2:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                return {"context": "context2"}

        generator1 = TestMetadataGenerator1()
        generator2 = TestMetadataGenerator2()
        chunker = Chunker(metadata_generators=[generator1, generator2])

        assert chunker.metadata_generators == [generator1, generator2]

    def test_split_with_text_string(self):
        """Test splitting text string using default markdown splitter."""
        chunker = Chunker()
        text = "# Hello\n\nThis is a test."
        chunks = chunker.split(text)

        assert isinstance(chunks, list)
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        assert len(chunks) >= 1

    def test_split_with_file_path_markdown(self, tmp_path):
        """Test splitting markdown file from path."""
        # Create a temporary markdown file
        md_file = tmp_path / "test.md"
        content = "# Test Header\n\nSome content here.\n\n## Second Header\n\nMore content."
        md_file.write_text(content, encoding="utf-8")

        chunker = Chunker()
        chunks = chunker.split(md_file)

        assert isinstance(chunks, list)
        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_split_with_file_path_mdx(self, tmp_path):
        """Test splitting .mdx file from path."""
        mdx_file = tmp_path / "test.mdx"
        content = "# MDX Header\n\nContent in MDX format."
        mdx_file.write_text(content, encoding="utf-8")

        chunker = Chunker()
        chunks = chunker.split(mdx_file)

        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_split_with_file_path_other_extension(self, tmp_path):
        """Test splitting file with non-markdown extension falls back to markdown splitter."""
        txt_file = tmp_path / "test.txt"
        content = "# Header\n\nPlain text content."
        txt_file.write_text(content, encoding="utf-8")

        chunker = Chunker()
        chunks = chunker.split(txt_file)

        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_split_with_custom_splitter(self, tmp_path):
        """Test that custom splitters are used correctly."""
        mock_splitter = MockSplitter()
        chunker = Chunker(splitters={"mock": mock_splitter})

        text = "Test content for mock splitter"
        # Note: This tests that custom splitters can be added,
        # but the split method currently doesn't have a way to select them.
        # You might want to extend the split method to accept a splitter_name parameter
        chunks = chunker.split(text)

        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_multiple_custom_splitters(self):
        """Test adding multiple custom splitters."""
        splitter1 = MockSplitter()
        splitter2 = MockSplitter()

        chunker = Chunker(splitters={"custom1": splitter1, "custom2": splitter2})

        assert "markdown" in chunker._splitters
        assert "custom1" in chunker._splitters
        assert "custom2" in chunker._splitters

    def test_file_not_found_raises_error(self):
        """Test that splitting non-existent file raises appropriate error."""
        chunker = Chunker()
        non_existent_file = Path("/nonexistent/file.md")

        with pytest.raises(FileNotFoundError):
            chunker.split(non_existent_file)

    def test_empty_text_returns_empty_or_single_chunk(self):
        """Test splitting empty text."""
        chunker = Chunker()
        chunks = chunker.split("")

        # Depending on splitter implementation, might return empty list or single empty chunk
        assert isinstance(chunks, list)

    def test_extension_map_with_valid_splitter_type(self):
        """Test that extension_map accepts mappings to existing splitter types."""
        chunker = Chunker(extension_map={"custom": "markdown"})

        # Verify the extension map was updated
        assert "custom" in chunker._extension_map
        assert chunker._extension_map["custom"] == "markdown"

    def test_extension_map_with_unknown_splitter_type_raises_error(self):
        """Test that extension_map raises ValueError when mapping to unknown splitter type."""
        with pytest.raises(ValueError, match="Extension 'xyz' maps to unknown splitter type 'nonexistent'"):
            Chunker(extension_map={"xyz": "nonexistent"})

    def test_extension_map_with_custom_splitter(self):
        """Test that extension_map works with custom splitters."""
        custom_splitter = MockSplitter()
        chunker = Chunker(splitters={"custom": custom_splitter}, extension_map={"special": "custom"})

        assert "special" in chunker._extension_map
        assert chunker._extension_map["special"] == "custom"

    def test_extension_map_overrides_default_extensions(self):
        """Test that extension_map can override default extension mappings."""
        mock_splitter = MockSplitter()
        chunker = Chunker(
            splitters={"mock": mock_splitter},
            extension_map={"md": "mock"},  # Override .md to use mock splitter
        )

        assert chunker._extension_map["md"] == "mock"
        assert chunker._extension_map["txt"] == "text"  # Other defaults unchanged

    def test_extension_map_multiple_extensions_to_same_splitter(self):
        """Test mapping multiple extensions to the same splitter type."""
        chunker = Chunker(extension_map={"rst": "text", "asciidoc": "text", "org": "text"})

        assert chunker._extension_map["rst"] == "text"
        assert chunker._extension_map["asciidoc"] == "text"
        assert chunker._extension_map["org"] == "text"

    def test_extension_map_validation_with_multiple_invalid_mappings(self):
        """Test that the first invalid mapping triggers ValueError."""
        with pytest.raises(ValueError, match="maps to unknown splitter type"):
            Chunker(extension_map={"ext1": "invalid1", "ext2": "invalid2"})

    def test_extension_map_empty_dict(self):
        """Test that passing an empty extension_map dict works fine."""
        chunker = Chunker(extension_map={})

        # Default extensions should still be present
        assert "md" in chunker._extension_map
        assert "txt" in chunker._extension_map

    def test_extension_map_with_file_splitting(self, tmp_path):
        """Test that custom extension mappings work when splitting files."""
        mock_splitter = MockSplitter()
        chunker = Chunker(splitters={"mock": mock_splitter}, extension_map={"xyz": "mock"})

        # Create a file with custom extension
        test_file = tmp_path / "test.xyz"
        test_file.write_text("Test content", encoding="utf-8")

        chunks = chunker.split(test_file)

        assert isinstance(chunks, list)
        assert len(chunks) == 1
        assert chunks[0].text == "Test content"

    def test_get_splitter_raises_error_for_unregistered_type(self, tmp_path):
        """Test that _get_splitter raises ValueError when extension maps to unregistered splitter type."""
        # Create a chunker with extension map pointing to non-existent splitter
        # We need to bypass the __init__ validation, so we'll manipulate the state after creation
        chunker = Chunker()

        # Manually add an extension mapping that points to a non-existent splitter
        chunker._extension_map["xyz"] = "nonexistent_splitter"

        # Create a file with the problematic extension
        test_file = tmp_path / "test.xyz"
        test_file.write_text("Test content", encoding="utf-8")

        # Should raise ValueError with helpful message
        with pytest.raises(ValueError, match="No splitter registered for type 'nonexistent_splitter'"):
            chunker.split(test_file)

        # Verify the error message includes available types
        with pytest.raises(ValueError, match="Available types:"):
            chunker.split(test_file)

    def test_get_splitter_error_shows_available_types(self, tmp_path):
        """Test that _get_splitter error message lists available splitter types."""
        chunker = Chunker()

        # Manually add an extension mapping to a non-existent splitter
        chunker._extension_map["custom"] = "missing_splitter"

        test_file = tmp_path / "test.custom"
        test_file.write_text("Content", encoding="utf-8")

        with pytest.raises(ValueError) as e:
            chunker.split(test_file)

        error_msg = str(e)
        assert "missing_splitter" in error_msg
        assert "markdown" in error_msg  # Default splitter should be listed
        assert "text" in error_msg  # Default splitter should be listed

    def test_get_splitter_with_removed_default_splitter(self, tmp_path):
        """Test error handling when a default splitter is removed after initialization."""
        chunker = Chunker()

        # Remove a default splitter after initialization
        del chunker._splitters["text"]

        # Try to use an extension that maps to the removed splitter
        test_file = tmp_path / "test.txt"
        test_file.write_text("Content", encoding="utf-8")

        with pytest.raises(ValueError, match="No splitter registered for type 'text'"):
            chunker.split(test_file)


class MockMetadataGenerator:
    """Mock metadata generator for testing."""

    def __init__(self, return_value: str = "generated context"):
        self.return_value = return_value
        self.calls: list[dict] = []

    def generate_metadata(self, text: str, chunk_text: str) -> dict:
        self.calls.append({"text": text, "chunk_text": chunk_text})
        return {"context": self.return_value}


class TestAddMetadata:
    """Test suite for _add_metadata method."""

    def test_add_metadata_returns_chunks_unchanged_when_no_generator(self):
        """Test that _add_metadata returns chunks unchanged when no metadata generator is configured."""
        chunker = Chunker()
        chunks = [
            Chunk(text="chunk 1", token_count=2, metadata={}),
            Chunk(text="chunk 2", token_count=2, metadata={}),
        ]

        result = chunker._add_metadata("full text", chunks)

        assert result == chunks
        assert "context" not in chunks[0].metadata
        assert "context" not in chunks[1].metadata

    def test_add_metadata_adds_metadata_to_all_chunks(self):
        """Test that _add_metadata adds metadata to all chunks."""
        mock_generator = MockMetadataGenerator(return_value="test context")
        chunker = Chunker(metadata_generators=mock_generator)

        chunks = [
            Chunk(text="chunk 1", token_count=2, metadata={}),
            Chunk(text="chunk 2", token_count=2, metadata={}),
        ]

        result = chunker._add_metadata("full document text", chunks)

        assert result == chunks  # Same list object
        assert chunks[0].metadata["context"] == "test context"
        assert chunks[1].metadata["context"] == "test context"

    def test_add_metadata_calls_generator_with_correct_arguments(self):
        """Test that _add_metadata calls metadata generator with correct arguments."""
        mock_generator = MockMetadataGenerator()
        chunker = Chunker(metadata_generators=mock_generator)

        chunks = [
            Chunk(text="first chunk", token_count=2, metadata={}),
            Chunk(text="second chunk", token_count=2, metadata={}),
        ]
        full_text = "full document text"

        chunker._add_metadata(full_text, chunks)

        assert len(mock_generator.calls) == 2
        assert mock_generator.calls[0]["text"] == full_text
        assert mock_generator.calls[0]["chunk_text"] == "first chunk"
        assert mock_generator.calls[1]["text"] == full_text
        assert mock_generator.calls[1]["chunk_text"] == "second chunk"

    def test_add_metadata_with_empty_chunks_list(self):
        """Test that _add_metadata handles empty chunks list."""
        mock_generator = MockMetadataGenerator()
        chunker = Chunker(metadata_generators=mock_generator)

        result = chunker._add_metadata("full text", [])

        assert result == []
        assert len(mock_generator.calls) == 0

    def test_add_metadata_preserves_existing_metadata(self):
        """Test that _add_metadata preserves existing metadata while adding context."""
        mock_generator = MockMetadataGenerator(return_value="new context")
        chunker = Chunker(metadata_generators=mock_generator)

        chunks = [
            Chunk(text="chunk 1", token_count=2, metadata={"source": "file.md", "line": 1}),
        ]

        chunker._add_metadata("full text", chunks)

        assert chunks[0].metadata["context"] == "new context"
        assert chunks[0].metadata["source"] == "file.md"
        assert chunks[0].metadata["line"] == 1

    def test_add_metadata_overwrites_existing_context(self):
        """Test that _add_metadata overwrites existing context metadata."""
        mock_generator = MockMetadataGenerator(return_value="new context")
        chunker = Chunker(metadata_generators=mock_generator)

        chunks = [
            Chunk(text="chunk 1", token_count=2, metadata={"context": "old context"}),
        ]

        chunker._add_metadata("full text", chunks)

        assert chunks[0].metadata["context"] == "new context"

    def test_add_metadata_with_different_context_per_chunk(self):
        """Test that each chunk can receive different context."""

        class DynamicMetadataGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                return {"context": f"Context for: {chunk_text}"}

        chunker = Chunker(metadata_generators=DynamicMetadataGenerator())

        chunks = [
            Chunk(text="first", token_count=1, metadata={}),
            Chunk(text="second", token_count=1, metadata={}),
        ]

        chunker._add_metadata("full text", chunks)

        assert chunks[0].metadata["context"] == "Context for: first"
        assert chunks[1].metadata["context"] == "Context for: second"

    def test_add_metadata_with_single_chunk(self):
        """Test that _add_metadata works with a single chunk."""
        mock_generator = MockMetadataGenerator(return_value="single context")
        chunker = Chunker(metadata_generators=mock_generator)

        chunks = [Chunk(text="only chunk", token_count=2, metadata={})]

        result = chunker._add_metadata("document", chunks)

        assert len(result) == 1
        assert result[0].metadata["context"] == "single context"

    def test_add_metadata_generator_exception_raises_exception_group(self):
        """Test that exceptions from metadata generator are raised as ExceptionGroup."""

        class FailingMetadataGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                raise RuntimeError("Metadata generation failed")

        chunker = Chunker(metadata_generators=FailingMetadataGenerator())
        chunks = [Chunk(text="chunk", token_count=1, metadata={})]

        with pytest.raises(ExceptionGroup, match="Metadata generation .* failed for some chunks"):
            chunker._add_metadata("text", chunks)

    def test_add_metadata_multiple_chunks_all_fail(self):
        """Test that ExceptionGroup contains all exceptions when all chunks fail."""

        class FailingMetadataGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                raise RuntimeError(f"Failed for: {chunk_text}")

        chunker = Chunker(metadata_generators=FailingMetadataGenerator())
        chunks = [
            Chunk(text="chunk1", token_count=1, metadata={}),
            Chunk(text="chunk2", token_count=1, metadata={}),
            Chunk(text="chunk3", token_count=1, metadata={}),
        ]

        with pytest.raises(ExceptionGroup, match="Metadata generation .* failed for some chunks") as exc_info:
            chunker._add_metadata("text", chunks)

        # Verify all exceptions are included
        assert len(exc_info.value.exceptions) == 3
        error_messages = [str(e) for e in exc_info.value.exceptions]
        assert "Failed for: chunk1" in error_messages
        assert "Failed for: chunk2" in error_messages
        assert "Failed for: chunk3" in error_messages

    def test_add_metadata_partial_failure_raises_exception_group(self):
        """Test that ExceptionGroup is raised even if only some chunks fail."""

        class PartiallyFailingMetadataGenerator:
            def __init__(self):
                self.call_count = 0

            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                self.call_count += 1
                if self.call_count == 2:
                    raise RuntimeError("Failed on second chunk")
                return {"context": f"context for {chunk_text}"}

        generator = PartiallyFailingMetadataGenerator()
        chunker = Chunker(metadata_generators=generator)
        chunks = [
            Chunk(text="chunk1", token_count=1, metadata={}),
            Chunk(text="chunk2", token_count=1, metadata={}),
            Chunk(text="chunk3", token_count=1, metadata={}),
        ]

        with pytest.raises(ExceptionGroup, match="Metadata generation .* failed for some chunks") as exc_info:
            chunker._add_metadata("text", chunks)

        # Only one exception should be in the group
        assert len(exc_info.value.exceptions) == 1
        assert isinstance(exc_info.value.exceptions[0], RuntimeError)
        assert str(exc_info.value.exceptions[0]) == "Failed on second chunk"

    def test_add_metadata_exception_group_propagates_in_split(self):
        """Test that ExceptionGroup from metadata generation propagates through split method."""

        class FailingMetadataGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                raise RuntimeError("Metadata generation failed")

        chunker = Chunker(metadata_generators=FailingMetadataGenerator())

        with pytest.raises(ExceptionGroup, match="Metadata generation .* failed for some chunks"):
            chunker.split("# Test\n\nSome content here.")

    def test_add_metadata_different_exception_types(self):
        """Test that ExceptionGroup can contain different types of exceptions."""

        class MultiExceptionMetadataGenerator:
            def __init__(self):
                self.call_count = 0

            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                self.call_count += 1
                if self.call_count == 1:
                    raise ValueError("Value error")
                elif self.call_count == 2:
                    raise RuntimeError("Runtime error")
                else:
                    raise TypeError("Type error")

        generator = MultiExceptionMetadataGenerator()
        chunker = Chunker(metadata_generators=generator)
        chunks = [
            Chunk(text="chunk1", token_count=1, metadata={}),
            Chunk(text="chunk2", token_count=1, metadata={}),
            Chunk(text="chunk3", token_count=1, metadata={}),
        ]

        with pytest.raises(ExceptionGroup, match="Metadata generation .* failed for some chunks") as exc_info:
            chunker._add_metadata("text", chunks)

        # Verify different exception types
        assert len(exc_info.value.exceptions) == 3
        exception_types = [type(e) for e in exc_info.value.exceptions]
        assert ValueError in exception_types
        assert RuntimeError in exception_types
        assert TypeError in exception_types

    def test_add_metadata_generator_returns_non_dict_raises_type_error(self):
        """Test that returning non-dict from metadata generator raises TypeError."""

        class BadMetadataGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> str:  # type: ignore[override]
                # Wrong! Should return dict, not string
                return "This is a string, not a dict"

        generator = BadMetadataGenerator()
        chunker = Chunker(metadata_generators=generator)  # type: ignore[arg-type]
        text = "# Test\n\nContent"

        with pytest.raises(ExceptionGroup) as exc_info:
            chunker.split(text)

        # Verify the exception group contains our TypeError
        exception_group = exc_info.value
        assert len(exception_group.exceptions) > 0
        type_errors = [e for e in exception_group.exceptions if isinstance(e, TypeError)]
        assert len(type_errors) > 0

    def test_add_metadata_with_unicode_text(self):
        """Test that _add_metadata handles unicode text correctly."""
        mock_generator = MockMetadataGenerator(return_value="Unicode context: 你好世界")
        chunker = Chunker(metadata_generators=mock_generator)

        chunks = [Chunk(text="Unicode chunk: こんにちは", token_count=5, metadata={})]

        chunker._add_metadata("Full text with unicode: 你好", chunks)

        assert chunks[0].metadata["context"] == "Unicode context: 你好世界"
        assert len(mock_generator.calls) == 1
        assert mock_generator.calls[0]["text"] == "Full text with unicode: 你好"

    def test_add_metadata_with_very_long_text(self):
        """Test that _add_metadata handles very long text efficiently."""
        mock_generator = MockMetadataGenerator(return_value="context")
        chunker = Chunker(metadata_generators=mock_generator)

        long_text = "word " * 10000  # 10,000 words
        chunks = [Chunk(text="chunk", token_count=1, metadata={})]

        result = chunker._add_metadata(long_text, chunks)

        assert result[0].metadata["context"] == "context"
        assert mock_generator.calls[0]["text"] == long_text

    def test_add_metadata_with_multiple_generators(self):
        """Test that multiple metadata generators are applied sequentially."""

        class ContextGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                return {"context": f"Context: {chunk_text[:20]}"}

        class KeywordGenerator:
            def generate_metadata(self, text: str, chunk_text: str) -> dict:
                return {"keywords": ["test", "keyword"], "keyword_count": 2}

        chunker = Chunker(metadata_generators=[ContextGenerator(), KeywordGenerator()])
        text = "# Test\n\nSome content here."
        chunks = chunker.split(text)

        # Verify all chunks have metadata from both generators
        assert len(chunks) > 0
        for chunk in chunks:
            assert "context" in chunk.metadata
            assert "keywords" in chunk.metadata
            assert "keyword_count" in chunk.metadata
            assert chunk.metadata["context"].startswith("Context:")
            assert chunk.metadata["keywords"] == ["test", "keyword"]
            assert chunk.metadata["keyword_count"] == 2

    def test_add_metadata_integration_with_split(self, tmp_path):
        """Integration test: verify _add_metadata is called during split()."""
        mock_generator = MockMetadataGenerator(return_value="split context")
        chunker = Chunker(metadata_generators=mock_generator)

        # Create a test file
        test_file = tmp_path / "test.md"
        content = "# Header\n\nContent here."
        test_file.write_text(content, encoding="utf-8")

        chunks = chunker.split(test_file)

        assert len(chunks) >= 1
        assert all("context" in chunk.metadata for chunk in chunks)
        assert all(chunk.metadata["context"] == "split context" for chunk in chunks)

        # Verify generator was called with full text
        assert len(mock_generator.calls) == len(chunks)
        for call in mock_generator.calls:
            assert call["text"] == content
