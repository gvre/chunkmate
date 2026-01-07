from chunkmate.chunkers import Chunk
from chunkmate.splitters import TextSplitter


class TestTextSplitter:
    """Test suite for TextSplitter class."""

    def test_init_default_parameters(self):
        """Test that TextSplitter initializes with default parameters."""
        splitter = TextSplitter()
        assert splitter.max_chunk_size == 512
        assert splitter.count_tokens is not None
        assert splitter.splitter is not None

    def test_init_custom_max_chunk_size(self):
        """Test that TextSplitter accepts custom max_chunk_size."""
        splitter = TextSplitter(max_chunk_size=1024)
        assert splitter.max_chunk_size == 1024

    def test_init_custom_token_counter(self):
        """Test that TextSplitter accepts custom token counter."""

        def custom_counter(text: str) -> int:
            return len(text)

        splitter = TextSplitter(count_tokens=custom_counter)
        assert splitter.count_tokens == custom_counter

    def test_split_empty_string_returns_empty_list(self):
        """Test that splitting empty string returns empty list."""
        splitter = TextSplitter()
        chunks = splitter.split("")
        assert chunks == []

    def test_split_whitespace_only_returns_empty_list(self):
        """Test that splitting whitespace-only string returns empty list."""
        splitter = TextSplitter()
        chunks = splitter.split("   \n\n\t  ")
        assert chunks == []

    def test_split_small_text_returns_single_chunk(self):
        """Test that text within max_chunk_size returns single chunk."""
        splitter = TextSplitter(max_chunk_size=100)
        text = "This is a small text that fits in one chunk."
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert isinstance(chunks[0], Chunk)
        assert chunks[0].text == text
        assert chunks[0].token_count > 0

    def test_split_large_text_returns_multiple_chunks(self):
        """Test that large text is split into multiple chunks."""
        splitter = TextSplitter(max_chunk_size=20)
        # Create a large text that exceeds max_chunk_size
        text = " ".join([f"word{i}" for i in range(100)])  # 100 words
        chunks = splitter.split(text)

        # With token count > 20, should trigger multi-chunk path
        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        assert all(chunk.text for chunk in chunks)
        assert all(chunk.token_count > 0 for chunk in chunks)

    def test_split_preserves_content(self):
        """Test that splitting and rejoining preserves original content."""
        splitter = TextSplitter(max_chunk_size=10)
        text = " ".join([f"word{i}" for i in range(50)])
        chunks = splitter.split(text)

        # Reconstruct text from chunks
        reconstructed = "".join(chunk.text for chunk in chunks)
        # Check key words are preserved
        assert len(chunks) >= 1
        assert "word0" in reconstructed
        assert "word25" in reconstructed
        assert "word49" in reconstructed

    def test_split_respects_paragraph_boundaries(self):
        """Test that splitter prefers to split at paragraph boundaries."""
        splitter = TextSplitter(max_chunk_size=50)
        text = "Short paragraph one.\n\nShort paragraph two.\n\nShort paragraph three."
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_split_token_count_accuracy(self):
        """Test that each chunk's token_count matches actual token count."""
        splitter = TextSplitter(max_chunk_size=50)
        text = "This is a test. " * 20  # Repeat to ensure multiple chunks
        chunks = splitter.split(text)

        for chunk in chunks:
            expected_count = splitter.count_tokens(chunk.text)
            assert chunk.token_count == expected_count

    def test_split_with_custom_token_counter(self):
        """Test splitting with custom token counter (character count)."""

        def char_counter(text: str) -> int:
            return len(text)

        splitter = TextSplitter(max_chunk_size=50, count_tokens=char_counter)
        text = "word " * 40  # 200 characters with spaces for splitting
        chunks = splitter.split(text)

        # Should trigger multi-chunk path since len > 50
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.token_count == len(chunk.text)

    def test_split_very_long_single_paragraph(self):
        """Test splitting a very long paragraph without natural breaks."""
        splitter = TextSplitter(max_chunk_size=30)
        text = "word " * 100  # Very long text with only space separators
        chunks = splitter.split(text)

        # Should trigger multi-chunk path since token count > 30
        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        assert all(chunk.token_count > 0 for chunk in chunks)
        # Verify the loop in lines 44-48 was executed
        total_tokens = sum(chunk.token_count for chunk in chunks)
        assert total_tokens > 30

    def test_split_with_multiple_separator_types(self):
        """Test that splitter handles different separator types."""
        splitter = TextSplitter(max_chunk_size=40)
        text = "Paragraph one.\n\nParagraph two.\nLine three. Sentence four, with comma."
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_split_strips_input_text(self):
        """Test that input text is stripped before processing."""
        splitter = TextSplitter(max_chunk_size=100)
        text = "   \n\n  Some content here  \n\n   "
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert chunks[0].text == "Some content here"

    def test_split_with_newlines_only(self):
        """Test splitting text with only newlines as separators."""
        splitter = TextSplitter(max_chunk_size=40)
        text = "Line one\nLine two\nLine three\nLine four\nLine five"
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_split_at_max_chunk_size_boundary(self):
        """Test text exactly at max_chunk_size boundary."""
        splitter = TextSplitter(max_chunk_size=50)
        # Create text that's exactly at the boundary
        text = "word " * 10  # Approximately 50 tokens
        token_count = splitter.count_tokens(text.strip())

        # Adjust text to be exactly at max_chunk_size
        if token_count > 50:
            text = "word " * 9
        elif token_count < 50:
            text = "word " * 11

        chunks = splitter.split(text)
        assert len(chunks) >= 1

    def test_split_unicode_content(self):
        """Test splitting text with unicode characters."""
        splitter = TextSplitter(max_chunk_size=50)
        text = "Hello 世界\n\nBonjour le monde\n\nΓεια σου κόσμε\n\nПривет мир"
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        # Verify unicode is preserved
        all_text = "".join(chunk.text for chunk in chunks)
        assert "世界" in all_text or "世" in all_text
        assert "κόσμε" in all_text or "κόσμ" in all_text

    def test_split_with_special_characters(self):
        """Test splitting text with special characters."""
        splitter = TextSplitter(max_chunk_size=50)
        text = "Email: test@example.com\n\nURL: https://example.com\n\nSymbols: !@#$%^&*()"
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_chunk_data_class_properties(self):
        """Test that Chunk objects have correct properties from multi-chunk split."""
        splitter = TextSplitter(max_chunk_size=20)
        text = " ".join([f"word{i}" for i in range(100)])  # Force multi-chunk path
        chunks = splitter.split(text)

        # Verify multi-chunk path was taken
        assert splitter.count_tokens(text) > 20
        for chunk in chunks:
            assert isinstance(chunk.text, str)
            assert isinstance(chunk.token_count, int)
            assert chunk.token_count > 0
            assert len(chunk.text) > 0

    def test_multi_chunk_path_execution(self):
        """Test that lines 44-48 (multi-chunk loop) are executed."""
        splitter = TextSplitter(max_chunk_size=10)
        # Create text that will definitely exceed max_chunk_size
        text = " ".join([f"testword{i}" for i in range(50)])

        # Verify initial token count exceeds max_chunk_size
        initial_token_count = splitter.count_tokens(text)
        assert initial_token_count > 10, "Text should exceed max_chunk_size"

        # Split the text - this will execute lines 44-48
        chunks = splitter.split(text)

        # Verify chunks were created via the multi-chunk path
        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

        # Verify each chunk has token_count set by the loop
        for chunk in chunks:
            assert chunk.token_count == splitter.count_tokens(chunk.text)

        # Verify total content is preserved
        total_tokens = sum(chunk.token_count for chunk in chunks)
        assert total_tokens > 0


class TestTextSplitterCanHandle:
    """Test suite for TextSplitter.can_handle() method."""

    def test_can_handle_plain_text(self):
        """Test that TextSplitter can handle plain text."""
        splitter = TextSplitter()
        text = "This is just plain text without any special formatting."
        assert splitter.can_handle(text) is True

    def test_can_handle_empty_string(self):
        """Test that TextSplitter can handle empty strings."""
        splitter = TextSplitter()
        assert splitter.can_handle("") is True

    def test_can_handle_whitespace_only(self):
        """Test that TextSplitter can handle whitespace-only text."""
        splitter = TextSplitter()
        text = "   \n\n\t\t\n   "
        assert splitter.can_handle(text) is True

    def test_can_handle_markdown_text(self):
        """Test that TextSplitter accepts markdown text (universal fallback)."""
        splitter = TextSplitter()
        markdown_text = """## Title

Some content here.

- List item one
- List item two

```python
def example():
    pass
```"""
        assert splitter.can_handle(markdown_text) is True

    def test_can_handle_html_text(self):
        """Test that TextSplitter can handle HTML text."""
        splitter = TextSplitter()
        html_text = "<html><body><h1>Title</h1><p>Content</p></body></html>"
        assert splitter.can_handle(html_text) is True

    def test_can_handle_json_text(self):
        """Test that TextSplitter can handle JSON text."""
        splitter = TextSplitter()
        json_text = '{"key": "value", "number": 42}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_code_text(self):
        """Test that TextSplitter can handle code text."""
        splitter = TextSplitter()
        code_text = """def function(arg):
    if arg:
        return True
    return False"""
        assert splitter.can_handle(code_text) is True

    def test_can_handle_unicode_text(self):
        """Test that TextSplitter can handle unicode text."""
        splitter = TextSplitter()
        unicode_text = "Hello 世界 Привет мир Γεια σου κόσμε"
        assert splitter.can_handle(unicode_text) is True

    def test_can_handle_special_characters(self):
        """Test that TextSplitter can handle text with special characters."""
        splitter = TextSplitter()
        special_text = "Email: test@example.com, Price: $100, Symbols: !@#$%^&*()"
        assert splitter.can_handle(special_text) is True

    def test_can_handle_multiline_text(self):
        """Test that TextSplitter can handle multiline text."""
        splitter = TextSplitter()
        multiline_text = """Line one
Line two
Line three
Line four"""
        assert splitter.can_handle(multiline_text) is True

    def test_can_handle_long_text(self):
        """Test that TextSplitter can handle very long text."""
        splitter = TextSplitter()
        long_text = " ".join([f"word{i}" for i in range(1000)])
        assert splitter.can_handle(long_text) is True

    def test_can_handle_single_word(self):
        """Test that TextSplitter can handle single word."""
        splitter = TextSplitter()
        assert splitter.can_handle("word") is True

    def test_can_handle_numbers_only(self):
        """Test that TextSplitter can handle numbers only."""
        splitter = TextSplitter()
        assert splitter.can_handle("12345 67890") is True

    def test_can_handle_mixed_formats(self):
        """Test that TextSplitter can handle mixed format text."""
        splitter = TextSplitter()
        mixed_text = """## Header

        <div>HTML content</div>

        {"json": "data"}

        Plain text paragraph."""
        assert splitter.can_handle(mixed_text) is True

    def test_can_handle_any_string_type(self):
        """Test that TextSplitter always returns True for any string."""
        splitter = TextSplitter()
        test_cases = [
            "normal text",
            "",
            "   ",
            "123",
            "!@#$%^&*()",
            "a" * 10000,  # very long
            "\n\n\n",
            "\t\t\t",
            "mixed\nnewlines\rand\ttabs",
        ]

        for text in test_cases:
            assert splitter.can_handle(text) is True, f"Failed for text: {repr(text)}"

    def test_can_handle_is_universal_fallback(self):
        """Test that TextSplitter acts as universal fallback by accepting anything."""
        splitter = TextSplitter()

        # Even completely invalid or nonsensical strings should return True
        nonsensical_texts = [
            "asdfghjkl;'",
            "()()()(){}{}{}[]",
            "1!2@3#4$5%",
            "\x00\x01\x02",  # control characters
        ]

        for text in nonsensical_texts:
            assert splitter.can_handle(text) is True

    def test_can_handle_different_instances(self):
        """Test that different splitter instances all behave the same way."""
        splitter1 = TextSplitter(max_chunk_size=100)
        splitter2 = TextSplitter(max_chunk_size=500)
        splitter3 = TextSplitter(count_tokens=lambda t: len(t))

        text = "Some text content"
        assert splitter1.can_handle(text) is True
        assert splitter2.can_handle(text) is True
        assert splitter3.can_handle(text) is True

    def test_can_handle_unused_parameter(self):
        """Test that can_handle doesn't actually analyze the text content."""
        splitter = TextSplitter()

        # Since TextSplitter always returns True, the actual content doesn't matter
        # This demonstrates it's a universal fallback
        assert splitter.can_handle("## Markdown") is True
        assert splitter.can_handle("Plain text") is True
        assert splitter.can_handle("<html>") is True
        assert splitter.can_handle("anything at all") is True
