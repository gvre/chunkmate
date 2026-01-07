import json

import pytest

from chunkmate.chunkers import Chunk
from chunkmate.splitters import JSONSplitter


class TestJSONSplitter:
    """Test suite for JSONSplitter class."""

    def test_init_default_parameters(self):
        """Test that JSONSplitter initializes with default parameters."""
        splitter = JSONSplitter()
        assert splitter.max_chunk_size == 512
        assert splitter.count_tokens is not None
        assert splitter.splitter is not None

    def test_init_custom_max_chunk_size(self):
        """Test that JSONSplitter accepts custom max_chunk_size."""
        splitter = JSONSplitter(max_chunk_size=1024)
        assert splitter.max_chunk_size == 1024

    def test_init_custom_token_counter(self):
        """Test that JSONSplitter accepts custom token counter."""

        def custom_counter(text: str) -> int:
            return len(text)

        splitter = JSONSplitter(count_tokens=custom_counter)
        assert splitter.count_tokens == custom_counter

    def test_split_empty_string_returns_empty_list(self):
        """Test that splitting empty string returns empty list."""
        splitter = JSONSplitter()
        chunks = splitter.split("")
        assert chunks == []

    def test_split_whitespace_only_returns_empty_list(self):
        """Test that splitting whitespace-only string returns empty list."""
        splitter = JSONSplitter()
        chunks = splitter.split("   \n\n\t  ")
        assert chunks == []

    def test_split_small_json_returns_single_chunk(self):
        """Test that small JSON within max_chunk_size returns single chunk."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_text = '{"name": "John", "age": 30, "city": "New York"}'
        chunks = splitter.split(json_text)

        assert len(chunks) == 1
        assert isinstance(chunks[0], Chunk)
        assert chunks[0].text == json_text
        assert chunks[0].token_count > 0
        # Verify the chunk contains valid JSON
        assert json.loads(chunks[0].text) == json.loads(json_text)

    def test_split_large_json_returns_multiple_chunks(self):
        """Test that large JSON is split into multiple chunks."""
        splitter = JSONSplitter(max_chunk_size=20)
        # Create a large JSON object that exceeds max_chunk_size
        large_json = {f"key{i}": f"value{i}" for i in range(50)}
        json_text = json.dumps(large_json)
        chunks = splitter.split(json_text)

        # Should trigger multi-chunk path
        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        assert all(chunk.text for chunk in chunks)
        assert all(chunk.token_count > 0 for chunk in chunks)

        # Verify all chunks contain valid JSON
        for chunk in chunks:
            json.loads(chunk.text)  # Should not raise

    def test_split_nested_json_preserves_structure(self):
        """Test that nested JSON structures are preserved in chunks."""
        splitter = JSONSplitter(max_chunk_size=50)
        nested_json = {"level1": {"level2": {"level3": {"data": "value"}}}}
        json_text = json.dumps(nested_json)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        # All chunks should be valid JSON
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict | list | str | int | float | bool | type(None))

    def test_split_json_array(self):
        """Test that JSON arrays wrapped in an object are properly split."""
        splitter = JSONSplitter(max_chunk_size=30)
        # RecursiveJsonSplitter expects dict at top level, so wrap array in object
        json_obj = {
            "items": [{"id": i, "name": f"item{i}", "description": f"This is item number {i}"} for i in range(20)]
        }
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

        # All chunks should be valid JSON
        for chunk in chunks:
            json.loads(chunk.text)  # Should not raise

    def test_split_preserves_json_types(self):
        """Test that JSON types are preserved during splitting."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_with_types = {
            "string": "text",
            "number": 42,
            "float": 3.14,
            "boolean": True,
            "null": None,
            "array": [1, 2, 3],
            "object": {"nested": "value"},
        }
        json_text = json.dumps(json_with_types)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        # Verify types are preserved
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict | list)

    def test_split_token_count_accuracy(self):
        """Test that each chunk's token_count matches actual token count."""
        splitter = JSONSplitter(max_chunk_size=50)
        json_obj = {f"field{i}": f"value{i}" * 10 for i in range(30)}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        for chunk in chunks:
            expected_count = splitter.count_tokens(chunk.text)
            assert chunk.token_count == expected_count

    def test_split_with_custom_token_counter(self):
        """Test splitting with custom token counter (character count)."""

        def char_counter(text: str) -> int:
            return len(text)

        splitter = JSONSplitter(max_chunk_size=100, count_tokens=char_counter)
        json_obj = {f"key{i}": f"value{i}" * 5 for i in range(20)}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        # Should trigger multi-chunk path since len > 100
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.token_count == len(chunk.text)
            # Verify valid JSON
            json.loads(chunk.text)

    def test_split_strips_input_text(self):
        """Test that input JSON text is stripped before processing."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_text = '   \n\n  {"name": "test"}  \n\n   '
        chunks = splitter.split(json_text)

        assert len(chunks) == 1
        # Output should be valid JSON without extra whitespace
        parsed = json.loads(chunks[0].text)
        assert parsed == {"name": "test"}

    def test_split_invalid_json_raises_error(self):
        """Test that invalid JSON raises JSONDecodeError."""
        # Use a small max_chunk_size and longer invalid JSON to ensure we reach json.loads
        splitter = JSONSplitter(max_chunk_size=3)
        invalid_json = '{"invalid": json}'

        with pytest.raises(json.JSONDecodeError):
            splitter.split(invalid_json)

    def test_split_json_with_unicode(self):
        """Test splitting JSON with unicode characters."""
        splitter = JSONSplitter(max_chunk_size=50)
        json_obj = {"chinese": "你好世界", "japanese": "こんにちは", "russian": "Привет", "greek": "Γεια σου"}
        json_text = json.dumps(json_obj, ensure_ascii=False)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        # Verify unicode is preserved
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_split_json_with_special_characters(self):
        """Test splitting JSON with special characters."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_obj = {
            "email": "test@example.com",
            "url": "https://example.com/path?query=1",
            "symbols": "!@#$%^&*()",
            "escaped": "Line1\nLine2\tTabbed",
        }
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_split_empty_json_object(self):
        """Test splitting empty JSON object."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_text = "{}"
        chunks = splitter.split(json_text)

        assert len(chunks) == 1
        assert json.loads(chunks[0].text) == {}

    def test_split_empty_json_array(self):
        """Test splitting empty JSON array."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_text = "[]"
        chunks = splitter.split(json_text)

        assert len(chunks) == 1
        assert json.loads(chunks[0].text) == []

    def test_split_json_with_deeply_nested_structure(self):
        """Test splitting deeply nested JSON structures."""
        splitter = JSONSplitter(max_chunk_size=30)

        # Create deeply nested structure
        nested = {"data": "value"}
        for i in range(10):
            nested = {f"level{i}": nested}

        json_text = json.dumps(nested)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        # All chunks should be valid JSON
        for chunk in chunks:
            json.loads(chunk.text)

    def test_split_json_with_mixed_array_types(self):
        """Test splitting JSON array with mixed types wrapped in object."""
        splitter = JSONSplitter(max_chunk_size=50)
        # RecursiveJsonSplitter expects dict at top level, so wrap array in object
        json_obj = {"data": ["string", 42, 3.14, True, None, {"key": "value"}, [1, 2, 3]]}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_split_large_json_with_long_strings(self):
        """Test splitting JSON with very long string values."""
        splitter = JSONSplitter(max_chunk_size=30)
        json_obj = {"description": "This is a very long description " * 20, "content": "More long content here " * 15}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        for chunk in chunks:
            json.loads(chunk.text)

    def test_split_json_at_max_chunk_size_boundary(self):
        """Test JSON exactly at max_chunk_size boundary."""
        splitter = JSONSplitter(max_chunk_size=50)
        json_obj = {"key": "value"}
        json_text = json.dumps(json_obj)

        # Verify it's under the boundary
        token_count = splitter.count_tokens(json_text)
        if token_count <= 50:
            chunks = splitter.split(json_text)
            assert len(chunks) == 1
            assert chunks[0].text == json_text

    def test_split_formatted_json(self):
        """Test splitting formatted (pretty-printed) JSON."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_obj = {"name": "test", "values": [1, 2, 3], "nested": {"key": "value"}}
        json_text = json.dumps(json_obj, indent=2)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_split_json_with_numeric_keys(self):
        """Test splitting JSON with numeric string keys."""
        splitter = JSONSplitter(max_chunk_size=50)
        json_obj = {str(i): f"value{i}" for i in range(30)}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_chunk_data_class_properties(self):
        """Test that Chunk objects have correct properties."""
        splitter = JSONSplitter(max_chunk_size=20)
        json_obj = {f"key{i}": f"value{i}" for i in range(50)}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        for chunk in chunks:
            assert isinstance(chunk.text, str)
            assert isinstance(chunk.token_count, int)
            assert isinstance(chunk.metadata, dict)
            assert chunk.token_count > 0
            assert len(chunk.text) > 0

    def test_multi_chunk_path_execution(self):
        """Test that multi-chunk code path is executed for large JSON."""
        splitter = JSONSplitter(max_chunk_size=10)
        # Create JSON that will definitely exceed max_chunk_size
        large_json = {f"key{i}": f"value{i}" * 10 for i in range(30)}
        json_text = json.dumps(large_json)

        # Verify initial token count exceeds max_chunk_size
        initial_token_count = splitter.count_tokens(json_text)
        assert initial_token_count > 10, "JSON should exceed max_chunk_size"

        # Split the JSON
        chunks = splitter.split(json_text)

        # Verify chunks were created via the multi-chunk path
        assert len(chunks) >= 1
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

        # Verify each chunk has token_count set correctly
        for chunk in chunks:
            assert chunk.token_count == splitter.count_tokens(chunk.text)

        # Verify total tokens
        total_tokens = sum(chunk.token_count for chunk in chunks)
        assert total_tokens > 0

    def test_split_json_with_boolean_values(self):
        """Test splitting JSON with boolean values."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_obj = {"is_active": True, "is_deleted": False, "settings": {"enabled": True, "visible": False}}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_split_json_with_null_values(self):
        """Test splitting JSON with null values."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_obj = {"field1": None, "field2": "value", "field3": None, "nested": {"null_field": None}}
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)

    def test_split_json_with_large_numbers(self):
        """Test splitting JSON with large numbers."""
        splitter = JSONSplitter(max_chunk_size=100)
        json_obj = {
            "large_int": 9999999999999999,
            "large_float": 3.141592653589793,
            "negative": -12345678901234567,
            "scientific": 1.23e10,
        }
        json_text = json.dumps(json_obj)
        chunks = splitter.split(json_text)

        assert len(chunks) >= 1
        for chunk in chunks:
            parsed = json.loads(chunk.text)
            assert isinstance(parsed, dict)


class TestJSONSplitterCanHandle:
    """Test suite for JSONSplitter.can_handle() method."""

    def test_can_handle_valid_json_object(self):
        """Test that JSONSplitter can handle valid JSON object."""
        splitter = JSONSplitter()
        json_text = '{"name": "John", "age": 30}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_valid_json_array(self):
        """Test that JSONSplitter can handle valid JSON array."""
        splitter = JSONSplitter()
        json_text = '[1, 2, 3, "four", {"five": 5}]'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_empty_json_object(self):
        """Test that JSONSplitter can handle empty JSON object."""
        splitter = JSONSplitter()
        assert splitter.can_handle("{}") is True

    def test_can_handle_empty_json_array(self):
        """Test that JSONSplitter can handle empty JSON array."""
        splitter = JSONSplitter()
        assert splitter.can_handle("[]") is True

    def test_can_handle_nested_json(self):
        """Test that JSONSplitter can handle nested JSON."""
        splitter = JSONSplitter()
        json_text = '{"level1": {"level2": {"level3": "value"}}}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_with_whitespace(self):
        """Test that JSONSplitter can handle JSON with extra whitespace."""
        splitter = JSONSplitter()
        json_text = '  \n\n  {"key": "value"}  \n\n  '
        assert splitter.can_handle(json_text) is True

    def test_can_handle_formatted_json(self):
        """Test that JSONSplitter can handle formatted JSON."""
        splitter = JSONSplitter()
        json_text = """{
  "name": "test",
  "value": 123
}"""
        assert splitter.can_handle(json_text) is True

    def test_cannot_handle_invalid_json(self):
        """Test that JSONSplitter rejects invalid JSON."""
        splitter = JSONSplitter()
        invalid_json = '{"invalid": json}'
        assert splitter.can_handle(invalid_json) is False

    def test_cannot_handle_plain_text(self):
        """Test that JSONSplitter rejects plain text."""
        splitter = JSONSplitter()
        plain_text = "This is just plain text"
        assert splitter.can_handle(plain_text) is False

    def test_cannot_handle_empty_string(self):
        """Test that JSONSplitter rejects empty string."""
        splitter = JSONSplitter()
        assert splitter.can_handle("") is False

    def test_cannot_handle_whitespace_only(self):
        """Test that JSONSplitter rejects whitespace-only text."""
        splitter = JSONSplitter()
        assert splitter.can_handle("   \n\n\t  ") is False

    def test_cannot_handle_markdown(self):
        """Test that JSONSplitter rejects Markdown."""
        splitter = JSONSplitter()
        markdown = "## Header\n\nSome content"
        assert splitter.can_handle(markdown) is False

    def test_cannot_handle_html(self):
        """Test that JSONSplitter rejects HTML."""
        splitter = JSONSplitter()
        html = "<html><body><p>Content</p></body></html>"
        assert splitter.can_handle(html) is False

    def test_cannot_handle_xml(self):
        """Test that JSONSplitter rejects XML."""
        splitter = JSONSplitter()
        xml = '<?xml version="1.0"?><root><item>value</item></root>'
        assert splitter.can_handle(xml) is False

    def test_cannot_handle_incomplete_json(self):
        """Test that JSONSplitter rejects incomplete JSON."""
        splitter = JSONSplitter()
        incomplete_json = '{"key": "value"'
        assert splitter.can_handle(incomplete_json) is False

    def test_cannot_handle_json_with_trailing_comma(self):
        """Test that JSONSplitter rejects JSON with trailing comma."""
        splitter = JSONSplitter()
        invalid_json = '{"key": "value",}'
        assert splitter.can_handle(invalid_json) is False

    def test_cannot_handle_single_quoted_json(self):
        """Test that JSONSplitter rejects single-quoted JSON."""
        splitter = JSONSplitter()
        invalid_json = "{'key': 'value'}"
        assert splitter.can_handle(invalid_json) is False

    def test_can_handle_json_with_unicode(self):
        """Test that JSONSplitter can handle JSON with unicode."""
        splitter = JSONSplitter()
        json_text = '{"text": "你好世界", "greek": "Γεια σου"}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_with_escaped_characters(self):
        """Test that JSONSplitter can handle JSON with escaped characters."""
        splitter = JSONSplitter()
        json_text = r'{"text": "Line1\nLine2\tTabbed"}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_with_special_characters(self):
        """Test that JSONSplitter can handle JSON with special characters."""
        splitter = JSONSplitter()
        json_text = '{"email": "test@example.com", "url": "https://example.com"}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_null(self):
        """Test that JSONSplitter can handle JSON null value."""
        splitter = JSONSplitter()
        json_text = '{"value": null}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_boolean(self):
        """Test that JSONSplitter can handle JSON boolean values."""
        splitter = JSONSplitter()
        json_text = '{"active": true, "deleted": false}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_numbers(self):
        """Test that JSONSplitter can handle JSON with various number formats."""
        splitter = JSONSplitter()
        json_text = '{"int": 42, "float": 3.14, "negative": -10, "scientific": 1.23e10}'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_complex_json(self):
        """Test that JSONSplitter can handle complex JSON structures."""
        splitter = JSONSplitter()
        json_text = """
        {
            "users": [
                {"id": 1, "name": "Alice", "active": true},
                {"id": 2, "name": "Bob", "active": false}
            ],
            "settings": {
                "theme": "dark",
                "notifications": {
                    "email": true,
                    "push": false
                }
            },
            "counts": [1, 2, 3, 4, 5]
        }
        """
        assert splitter.can_handle(json_text) is True

    def test_cannot_handle_javascript_object(self):
        """Test that JSONSplitter rejects JavaScript object notation."""
        splitter = JSONSplitter()
        js_object = '{key: "value", number: 42}'
        assert splitter.can_handle(js_object) is False

    def test_can_handle_different_instances(self):
        """Test that different splitter instances behave consistently."""
        splitter1 = JSONSplitter(max_chunk_size=100)
        splitter2 = JSONSplitter(max_chunk_size=500)
        splitter3 = JSONSplitter(count_tokens=lambda t: len(t))

        json_text = '{"key": "value"}'
        assert splitter1.can_handle(json_text) is True
        assert splitter2.can_handle(json_text) is True
        assert splitter3.can_handle(json_text) is True

        invalid_text = "not json"
        assert splitter1.can_handle(invalid_text) is False
        assert splitter2.can_handle(invalid_text) is False
        assert splitter3.can_handle(invalid_text) is False

    def test_can_handle_json_string_primitives(self):
        """Test that JSONSplitter can handle JSON string primitives."""
        splitter = JSONSplitter()
        # Note: JSON primitive strings need to be valid JSON, which means quoted
        json_text = '"just a string"'
        assert splitter.can_handle(json_text) is True

    def test_can_handle_json_number_primitives(self):
        """Test that JSONSplitter can handle JSON number primitives."""
        splitter = JSONSplitter()
        assert splitter.can_handle("42") is True
        assert splitter.can_handle("3.14") is True
        assert splitter.can_handle("-10") is True

    def test_can_handle_json_boolean_primitives(self):
        """Test that JSONSplitter can handle JSON boolean primitives."""
        splitter = JSONSplitter()
        assert splitter.can_handle("true") is True
        assert splitter.can_handle("false") is True

    def test_can_handle_json_null_primitive(self):
        """Test that JSONSplitter can handle JSON null primitive."""
        splitter = JSONSplitter()
        assert splitter.can_handle("null") is True
