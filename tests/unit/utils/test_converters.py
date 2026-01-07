import pytest

from chunkmate.chunkers import Chunk
from chunkmate.utils.converters import chunks_to_dict, chunks_to_langchain, chunks_to_llamaindex


class TestChunksToLangchain:
    """Test suite for chunks_to_langchain converter function."""

    def test_converts_single_chunk(self):
        """Test converting a single chunk to LangChain document."""
        chunk = Chunk(
            text="Test content",
            token_count=2,
            metadata={"source": "test"},
        )

        try:
            from langchain_core.documents import Document

            docs = chunks_to_langchain([chunk])

            assert len(docs) == 1
            assert isinstance(docs[0], Document)
            assert docs[0].page_content == "Test content"
            assert docs[0].metadata == {"source": "test"}
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_converts_multiple_chunks(self):
        """Test converting multiple chunks to LangChain documents."""
        chunks = [
            Chunk(text="First chunk", token_count=2, metadata={"index": 0}),
            Chunk(text="Second chunk", token_count=2, metadata={"index": 1}),
            Chunk(text="Third chunk", token_count=2, metadata={"index": 2}),
        ]

        try:
            from langchain_core.documents import Document

            docs = chunks_to_langchain(chunks)

            assert len(docs) == 3
            for i, doc in enumerate(docs):
                assert isinstance(doc, Document)
                assert doc.metadata["index"] == i
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_preserves_text_content(self):
        """Test that text content is preserved during conversion."""
        chunk = Chunk(
            text="This is a longer piece of text\nwith multiple lines\nand special chars: @#$%",
            token_count=15,
            metadata={},
        )

        try:
            docs = chunks_to_langchain([chunk])
            assert docs[0].page_content == chunk.text
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_preserves_metadata(self):
        """Test that all metadata is preserved during conversion."""
        chunk = Chunk(
            text="Content",
            token_count=1,
            metadata={
                "source": "document.md",
                "context": "This is context",
                "page": 5,
                "custom_field": "custom_value",
            },
        )

        try:
            docs = chunks_to_langchain([chunk])
            assert docs[0].metadata == chunk.metadata
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_empty_metadata(self):
        """Test converting chunk with empty metadata."""
        chunk = Chunk(text="Content", token_count=1, metadata={})

        try:
            docs = chunks_to_langchain([chunk])
            assert docs[0].metadata == {}
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_empty_list(self):
        """Test converting empty list of chunks."""
        try:
            docs = chunks_to_langchain([])
            assert docs == []
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_unicode_content(self):
        """Test converting chunks with unicode content."""
        chunk = Chunk(
            text="Hello 世界 Привет κόσμε",
            token_count=5,
            metadata={"language": "mixed"},
        )

        try:
            docs = chunks_to_langchain([chunk])
            assert docs[0].page_content == "Hello 世界 Привет κόσμε"
            assert docs[0].metadata["language"] == "mixed"
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_raises_import_error_when_langchain_not_installed(self, monkeypatch):
        """Test that ImportError is raised when langchain-core is not installed."""
        # Mock the import to fail
        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "langchain_core.documents":
                raise ImportError("No module named 'langchain_core'")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        chunk = Chunk(text="Test", token_count=1, metadata={})

        with pytest.raises(ImportError) as exc_info:
            chunks_to_langchain([chunk])

        assert "langchain-core is required" in str(exc_info.value)
        assert "pip install langchain-core" in str(exc_info.value)

    def test_large_number_of_chunks(self):
        """Test converting a large number of chunks."""
        chunks = [Chunk(text=f"Chunk {i}", token_count=2, metadata={"id": i}) for i in range(1000)]

        try:
            docs = chunks_to_langchain(chunks)
            assert len(docs) == 1000
            assert docs[0].metadata["id"] == 0
            assert docs[999].metadata["id"] == 999
        except ImportError:
            pytest.skip("langchain-core not installed")

    def test_chunk_with_complex_metadata(self):
        """Test converting chunk with complex nested metadata."""
        chunk = Chunk(
            text="Content",
            token_count=1,
            metadata={
                "nested": {"key": "value", "number": 42},
                "list": [1, 2, 3],
                "boolean": True,
                "null": None,
            },
        )

        try:
            docs = chunks_to_langchain([chunk])
            assert docs[0].metadata == chunk.metadata
        except ImportError:
            pytest.skip("langchain-core not installed")


class TestChunksToLlamaindex:
    """Test suite for chunks_to_llamaindex converter function."""

    def test_converts_single_chunk(self):
        """Test converting a single chunk to LlamaIndex document."""
        chunk = Chunk(
            text="Test content",
            token_count=2,
            metadata={"source": "test"},
        )

        try:
            from llama_index.core.schema import Document

            docs = chunks_to_llamaindex([chunk])

            assert len(docs) == 1
            assert isinstance(docs[0], Document)
            assert docs[0].text == "Test content"
            assert docs[0].metadata == {"source": "test"}
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_converts_multiple_chunks(self):
        """Test converting multiple chunks to LlamaIndex documents."""
        chunks = [
            Chunk(text="First chunk", token_count=2, metadata={"index": 0}),
            Chunk(text="Second chunk", token_count=2, metadata={"index": 1}),
            Chunk(text="Third chunk", token_count=2, metadata={"index": 2}),
        ]

        try:
            from llama_index.core.schema import Document

            docs = chunks_to_llamaindex(chunks)

            assert len(docs) == 3
            for i, doc in enumerate(docs):
                assert isinstance(doc, Document)
                assert doc.metadata["index"] == i
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_preserves_text_content(self):
        """Test that text content is preserved during conversion."""
        chunk = Chunk(
            text="This is a longer piece of text\nwith multiple lines\nand special chars: @#$%",
            token_count=15,
            metadata={},
        )

        try:
            docs = chunks_to_llamaindex([chunk])
            assert docs[0].text == chunk.text
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_preserves_metadata(self):
        """Test that all metadata is preserved during conversion."""
        chunk = Chunk(
            text="Content",
            token_count=1,
            metadata={
                "source": "document.md",
                "context": "This is context",
                "page": 5,
                "custom_field": "custom_value",
            },
        )

        try:
            docs = chunks_to_llamaindex([chunk])
            assert docs[0].metadata == chunk.metadata
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_empty_metadata(self):
        """Test converting chunk with empty metadata."""
        chunk = Chunk(text="Content", token_count=1, metadata={})

        try:
            docs = chunks_to_llamaindex([chunk])
            assert docs[0].metadata == {}
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_empty_list(self):
        """Test converting empty list of chunks."""
        try:
            docs = chunks_to_llamaindex([])
            assert docs == []
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_unicode_content(self):
        """Test converting chunks with unicode content."""
        chunk = Chunk(
            text="Hello 世界 Привет κόσμε",
            token_count=5,
            metadata={"language": "mixed"},
        )

        try:
            docs = chunks_to_llamaindex([chunk])
            assert docs[0].text == "Hello 世界 Привет κόσμε"
            assert docs[0].metadata["language"] == "mixed"
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_raises_import_error_when_llamaindex_not_installed(self, monkeypatch):
        """Test that ImportError is raised when llama-index-core is not installed."""
        # Mock the import to fail
        import builtins

        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "llama_index.core.schema":
                raise ImportError("No module named 'llama_index'")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", mock_import)

        chunk = Chunk(text="Test", token_count=1, metadata={})

        with pytest.raises(ImportError) as exc_info:
            chunks_to_llamaindex([chunk])

        assert "llama-index-core is required" in str(exc_info.value)
        assert "pip install llama-index-core" in str(exc_info.value)

    def test_large_number_of_chunks(self):
        """Test converting a large number of chunks."""
        chunks = [Chunk(text=f"Chunk {i}", token_count=2, metadata={"id": i}) for i in range(1000)]

        try:
            docs = chunks_to_llamaindex(chunks)
            assert len(docs) == 1000
            assert docs[0].metadata["id"] == 0
            assert docs[999].metadata["id"] == 999
        except ImportError:
            pytest.skip("llama-index-core not installed")

    def test_chunk_with_complex_metadata(self):
        """Test converting chunk with complex nested metadata."""
        chunk = Chunk(
            text="Content",
            token_count=1,
            metadata={
                "nested": {"key": "value", "number": 42},
                "list": [1, 2, 3],
                "boolean": True,
                "null": None,
            },
        )

        try:
            docs = chunks_to_llamaindex([chunk])
            assert docs[0].metadata == chunk.metadata
        except ImportError:
            pytest.skip("llama-index-core not installed")


class TestChunksToDict:
    """Test suite for chunks_to_dict converter function."""

    def test_converts_single_chunk(self):
        """Test converting a single chunk to dictionary."""
        chunk = Chunk(
            text="Test content",
            token_count=2,
            metadata={"source": "test"},
        )

        result = chunks_to_dict([chunk])

        assert len(result) == 1
        assert isinstance(result[0], dict)
        assert result[0]["text"] == "Test content"
        assert result[0]["token_count"] == 2
        assert result[0]["metadata"] == {"source": "test"}

    def test_converts_multiple_chunks(self):
        """Test converting multiple chunks to dictionaries."""
        chunks = [
            Chunk(text="First chunk", token_count=2, metadata={"index": 0}),
            Chunk(text="Second chunk", token_count=3, metadata={"index": 1}),
            Chunk(text="Third chunk", token_count=4, metadata={"index": 2}),
        ]

        result = chunks_to_dict(chunks)

        assert len(result) == 3
        for i, dict_chunk in enumerate(result):
            assert isinstance(dict_chunk, dict)
            assert dict_chunk["metadata"]["index"] == i
            assert dict_chunk["token_count"] == i + 2

    def test_preserves_text_content(self):
        """Test that text content is preserved during conversion."""
        chunk = Chunk(
            text="This is a longer piece of text\nwith multiple lines\nand special chars: @#$%",
            token_count=15,
            metadata={},
        )

        result = chunks_to_dict([chunk])
        assert result[0]["text"] == chunk.text

    def test_preserves_metadata(self):
        """Test that all metadata is preserved during conversion."""
        chunk = Chunk(
            text="Content",
            token_count=1,
            metadata={
                "source": "document.md",
                "context": "This is context",
                "page": 5,
                "custom_field": "custom_value",
            },
        )

        result = chunks_to_dict([chunk])
        assert result[0]["metadata"] == chunk.metadata

    def test_includes_token_count(self):
        """Test that token_count is included in the output."""
        chunks = [
            Chunk(text="Short", token_count=1, metadata={}),
            Chunk(text="A bit longer text", token_count=10, metadata={}),
            Chunk(text="Very long text " * 100, token_count=500, metadata={}),
        ]

        result = chunks_to_dict(chunks)
        assert result[0]["token_count"] == 1
        assert result[1]["token_count"] == 10
        assert result[2]["token_count"] == 500

    def test_empty_metadata(self):
        """Test converting chunk with empty metadata."""
        chunk = Chunk(text="Content", token_count=1, metadata={})

        result = chunks_to_dict([chunk])
        assert result[0]["metadata"] == {}

    def test_empty_list(self):
        """Test converting empty list of chunks."""
        result = chunks_to_dict([])
        assert result == []

    def test_unicode_content(self):
        """Test converting chunks with unicode content."""
        chunk = Chunk(
            text="Hello 世界 Привет κόσμε",
            token_count=5,
            metadata={"language": "mixed"},
        )

        result = chunks_to_dict([chunk])
        assert result[0]["text"] == "Hello 世界 Привет κόσμε"
        assert result[0]["metadata"]["language"] == "mixed"

    def test_large_number_of_chunks(self):
        """Test converting a large number of chunks."""
        chunks = [Chunk(text=f"Chunk {i}", token_count=2, metadata={"id": i}) for i in range(1000)]

        result = chunks_to_dict(chunks)
        assert len(result) == 1000
        assert result[0]["metadata"]["id"] == 0
        assert result[999]["metadata"]["id"] == 999

    def test_chunk_with_complex_metadata(self):
        """Test converting chunk with complex nested metadata."""
        chunk = Chunk(
            text="Content",
            token_count=1,
            metadata={
                "nested": {"key": "value", "number": 42},
                "list": [1, 2, 3],
                "boolean": True,
                "null": None,
            },
        )

        result = chunks_to_dict([chunk])
        assert result[0]["metadata"] == chunk.metadata

    def test_dict_has_all_required_keys(self):
        """Test that each dictionary has all required keys."""
        chunk = Chunk(text="Test", token_count=5, metadata={"key": "value"})

        result = chunks_to_dict([chunk])
        assert "text" in result[0]
        assert "token_count" in result[0]
        assert "metadata" in result[0]
        assert len(result[0]) == 3  # Only these three keys

    def test_json_serializable(self):
        """Test that the output can be serialized to JSON."""
        import json

        chunks = [
            Chunk(
                text="First chunk",
                token_count=2,
                metadata={"source": "test.md", "page": 1},
            ),
            Chunk(
                text="Second chunk",
                token_count=3,
                metadata={"source": "test.md", "page": 2},
            ),
        ]

        result = chunks_to_dict(chunks)
        # Should not raise an exception
        json_string = json.dumps(result)
        # Should be able to deserialize back
        deserialized = json.loads(json_string)
        assert len(deserialized) == 2
        assert deserialized[0]["text"] == "First chunk"
        assert deserialized[1]["token_count"] == 3

    def test_different_token_counts(self):
        """Test chunks with varying token counts."""
        chunks = [
            Chunk(text="x", token_count=0, metadata={}),
            Chunk(text="y", token_count=1, metadata={}),
            Chunk(text="z", token_count=1000000, metadata={}),
        ]

        result = chunks_to_dict(chunks)
        assert result[0]["token_count"] == 0
        assert result[1]["token_count"] == 1
        assert result[2]["token_count"] == 1000000


class TestConverterIntegration:
    """Integration tests for both converter functions."""

    def test_langchain_and_llamaindex_produce_compatible_output(self):
        """Test that both converters handle the same input consistently."""
        chunks = [
            Chunk(
                text="First chunk content",
                token_count=3,
                metadata={"source": "test.md", "index": 0},
            ),
            Chunk(
                text="Second chunk content",
                token_count=3,
                metadata={"source": "test.md", "index": 1},
            ),
        ]

        try:
            langchain_docs = chunks_to_langchain(chunks)
            llamaindex_docs = chunks_to_llamaindex(chunks)

            # Both should produce the same number of documents
            assert len(langchain_docs) == len(llamaindex_docs) == 2

            # Both should preserve the same text and metadata
            for i in range(2):
                assert langchain_docs[i].page_content == chunks[i].text
                assert llamaindex_docs[i].text == chunks[i].text
                assert langchain_docs[i].metadata == chunks[i].metadata
                assert llamaindex_docs[i].metadata == chunks[i].metadata
        except ImportError:
            pytest.skip("langchain-core or llama-index-core not installed")

    def test_converters_with_real_chunker_output(self):
        """Test converters with actual output from Chunker."""
        from chunkmate.chunkers.chunker import Chunker

        chunker = Chunker()
        text = """## Section One

This is some content in section one.

## Section Two

This is content in section two."""

        chunks = chunker.split(text, metadata={"document": "test.md"})

        try:
            # Test LangChain conversion
            langchain_docs = chunks_to_langchain(chunks)
            assert len(langchain_docs) == len(chunks)
            for doc in langchain_docs:
                assert "document" in doc.metadata
                assert doc.metadata["document"] == "test.md"
        except ImportError:
            pass

        try:
            # Test LlamaIndex conversion
            llamaindex_docs = chunks_to_llamaindex(chunks)
            assert len(llamaindex_docs) == len(chunks)
            for doc in llamaindex_docs:
                assert "document" in doc.metadata
                assert doc.metadata["document"] == "test.md"
        except ImportError:
            pass

    def test_chunks_to_dict_with_real_chunker_output(self):
        """Test chunks_to_dict with actual output from Chunker."""
        from chunkmate.chunkers.chunker import Chunker

        chunker = Chunker()
        text = """## Section One

This is some content in section one.

## Section Two

This is content in section two."""

        chunks = chunker.split(text, metadata={"document": "test.md"})

        # Test dict conversion
        result = chunks_to_dict(chunks)
        assert len(result) == len(chunks)
        for dict_chunk in result:
            assert "document" in dict_chunk["metadata"]
            assert dict_chunk["metadata"]["document"] == "test.md"
            assert "text" in dict_chunk
            assert "token_count" in dict_chunk
            assert isinstance(dict_chunk["token_count"], int)
            assert dict_chunk["token_count"] > 0
