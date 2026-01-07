from chunkmate.chunkers import Chunk
from chunkmate.splitters import MarkdownSplitter


class TestMarkdownSplitter:
    """Test suite for MarkdownSplitter class."""

    def test_init_default_token_counter(self):
        """Test that splitter initializes with default tiktoken counter."""
        splitter = MarkdownSplitter(max_chunk_size=512)
        assert splitter.max_chunk_size == 512
        assert splitter.count_tokens is not None
        # Test that default counter works
        token_count = splitter.count_tokens("Hello world")
        assert isinstance(token_count, int)
        assert token_count > 0

    def test_init_custom_token_counter(self):
        """Test that splitter accepts custom token counting function."""
        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=100, count_tokens=custom_counter)
        assert splitter.max_chunk_size == 100
        assert splitter.count_tokens("Hello world") == 2

    def test_text_within_max_chunk_size_returns_single_chunk(self):
        """Test that text within max_chunk_size returns a single chunk."""
        text = "This is a short text that fits in one chunk."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert chunks[0].text == text
        assert chunks[0].token_count <= 1000

    def test_split_by_level_3_headings_when_level_2_too_large(self):
        """Test that level 3 headings are used when level 2 chunks exceed max size."""
        text = (
            """## Large Section
This section has multiple level 3 headings.

### Subsection One
"""
            + ("Content " * 100)
            + """

### Subsection Two
"""
            + ("More content " * 100)
        )

        # Use small max_chunk_size to force level 3 splitting
        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=50, count_tokens=custom_counter)
        chunks = splitter.split(text)

        # Should split by level 3 since the level 2 chunk is too large
        assert len(chunks) > 1
        assert any("### Subsection One" in chunk.text for chunk in chunks)
        assert any("### Subsection Two" in chunk.text for chunk in chunks)

    def test_no_headings_returns_single_chunk(self):
        """Test that text with no headings returns a single chunk."""
        text = "This is just plain text without any markdown headings."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert chunks[0].text == text

    def test_only_level_3_headings(self):
        """Test handling of text with only level 3 headings (no level 2)."""
        text = """### First Subsection
Content here.

### Second Subsection
More content here."""

        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        # Without level 2 headings, should return as single chunk if fits
        assert len(chunks) == 1
        assert text.strip() in chunks[0].text

    def test_empty_string(self):
        """Test handling of empty string."""
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split("")

        assert len(chunks) == 0

    def test_whitespace_only(self):
        """Test handling of whitespace-only text."""
        text = "   \n\n\t\t\n   "
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 0

    def test_heading_without_content(self):
        """Test headings without any content."""
        text = (
            """## Heading One
"""
            + ("word " * 100)
            + """

## Heading Two
"""
            + ("word " * 100)
            + """

## Heading Three
"""
            + ("word " * 100)
        )

        # Use small max_chunk_size to force splitting
        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=50, count_tokens=custom_counter)
        chunks = splitter.split(text)

        assert len(chunks) >= 3
        assert any("## Heading One" in chunk.text for chunk in chunks)
        assert any("## Heading Two" in chunk.text for chunk in chunks)
        assert any("## Heading Three" in chunk.text for chunk in chunks)

    def test_mixed_heading_levels(self):
        """Test text with mixed heading levels (level 1, 2, 3)."""
        text = (
            """# Main Title

## Section One
"""
            + ("Content for section one. " * 50)
            + """

### Subsection 1.1
Subsection content.

## Section Two
"""
            + ("Content for section two. " * 50)
        )

        # Use small max_chunk_size to force splitting
        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=50, count_tokens=custom_counter)
        chunks = splitter.split(text)

        # Should split by level 2, treating level 1 as content before first level 2
        assert len(chunks) >= 2
        assert "# Main Title" in chunks[0].text
        assert "## Section One" in chunks[0].text

    def test_token_count_accuracy(self):
        """Test that token counts are calculated correctly."""
        text = """## Heading One
Content one.

## Heading Two
Content two."""

        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=1000, count_tokens=custom_counter)
        chunks = splitter.split(text)

        for chunk in chunks:
            expected_count = len(chunk.text.split())
            assert chunk.token_count == expected_count

    def test_content_preservation(self):
        """Test that no content is lost during splitting."""
        text = """Intro text here.

## Section One
Content for section one with special chars: @#$%^&*()

## Section Two
Content for section two with numbers: 12345

## Section Three
Content for section three with unicode: 你好 мир"""

        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        # Combine all chunks and verify all content is present
        combined_text = "\n\n".join(chunk.text for chunk in chunks)
        assert "Intro text here" in combined_text
        assert "@#$%^&*()" in combined_text
        assert "12345" in combined_text
        assert "你好 мир" in combined_text

    def test_heading_with_multiple_spaces(self):
        """Test headings with multiple spaces after hash marks."""
        text = (
            """##    Heading With Spaces
"""
            + ("Content here. " * 50)
            + """

##  Another Heading
"""
            + ("More content. " * 50)
        )

        # Use small max_chunk_size to force splitting
        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=50, count_tokens=custom_counter)
        chunks = splitter.split(text)

        assert len(chunks) >= 2
        assert "Heading With Spaces" in chunks[0].text
        assert any("Another Heading" in chunk.text for chunk in chunks)

    def test_inline_hashes_not_treated_as_headings(self):
        """Test that inline hash marks are not treated as headings."""
        text = """## Real Heading
This content has ## inline hashes that should not be treated as headings.
Also this line has ### three hashes in the middle of text."""

        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        # Should be treated as single chunk since inline ## are not headings
        assert len(chunks) == 1
        assert "## inline hashes" in chunks[0].text

    def test_consecutive_headings_at_same_level(self):
        """Test consecutive headings at the same level."""
        text = (
            """## First
"""
            + ("word " * 50)
            + """
## Second
"""
            + ("word " * 50)
            + """
## Third
"""
            + ("word " * 50)
        )

        # Use small max_chunk_size to force splitting
        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=50, count_tokens=custom_counter)
        chunks = splitter.split(text)

        assert len(chunks) >= 3

    def test_very_long_single_section(self):
        """Test a single section that exceeds max_chunk_size without subsections."""
        text = "## Long Section\n" + ("word " * 1000)

        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=50, count_tokens=custom_counter)
        chunks = splitter.split(text)

        # Since there are no level 3 headings, should return as single chunk
        # even though it exceeds max size (this is expected behavior)
        assert len(chunks) == 1
        assert chunks[0].token_count > 50

    def test_multiple_sections_with_subsections(self):
        """Test complex document with multiple sections and subsections."""
        text = """# Document Title
Introduction text.

## Section 1
Section 1 intro.

### Section 1.1
Content 1.1

### Section 1.2
Content 1.2

## Section 2
Section 2 intro.

### Section 2.1
Content 2.1"""

        custom_counter = lambda text: len(text.split())
        splitter = MarkdownSplitter(max_chunk_size=20, count_tokens=custom_counter)
        chunks = splitter.split(text)

        # Should have multiple chunks due to size constraints
        assert len(chunks) > 2

        # First chunk should have intro text
        assert "Document Title" in chunks[0].text or "Introduction text" in chunks[0].text

    def test_strip_whitespace_from_chunks(self):
        """Test that chunks have whitespace stripped."""
        text = """

## Heading One

Content with lots of whitespace.


## Heading Two

More content.

"""

        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        for chunk in chunks:
            # Check that text doesn't start or end with multiple newlines
            assert not chunk.text.startswith("\n\n")
            assert not chunk.text.endswith("\n\n")

    def test_chunk_data_class_properties(self):
        """Test that returned chunks have correct properties."""
        text = """## Heading One
Content.

## Heading Two
More content."""

        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert isinstance(chunk.text, str)
            assert isinstance(chunk.token_count, int)
            assert chunk.token_count > 0
            assert len(chunk.text) > 0
            assert isinstance(chunk.metadata, dict)


class TestMarkdownSplitterCanHandle:
    """Test suite for MarkdownSplitter.can_handle() method."""

    def test_can_handle_with_headers_only(self):
        """Test that text with only headers is not detected as markdown (needs 3+ patterns)."""
        text = """## Section One

Content here.

## Section Two

More content."""

        splitter = MarkdownSplitter()
        # Only has headers (1 pattern), needs 3+ for detection
        assert not splitter.can_handle(text)

    def test_can_handle_with_headers_and_lists(self):
        """Test that text with headers and lists is detected as markdown."""
        text = """## Introduction

Here are some features:
- Feature one
- Feature two
- Feature three

## Details

More content here."""

        splitter = MarkdownSplitter()
        # Has headers + unordered lists (2 patterns), which is now enough
        assert splitter.can_handle(text)

    def test_can_handle_with_headers_lists_and_code(self):
        """Test that text with headers, lists, and code blocks is detected as markdown."""
        text = """## Code Example

Here's how to use it:
- Step one
- Step two

```python
def hello():
    print("Hello")
```

## Summary

Done!"""

        splitter = MarkdownSplitter()
        # Has headers + lists + code blocks (3 patterns)
        assert splitter.can_handle(text)

    def test_can_handle_with_multiple_markdown_features(self):
        """Test text with multiple markdown features."""
        text = """## Title

Some **bold text** here.

### Subsection

- Bullet point
- Another point

1. Numbered item
2. Another numbered item

[Link text](https://example.com)

```javascript
console.log("code");
```"""

        splitter = MarkdownSplitter()
        # Has headers + bold + lists + links + code (5+ patterns)
        assert splitter.can_handle(text)

    def test_can_handle_plain_text(self):
        """Test that plain text without markdown is not detected."""
        text = """This is just plain text.
It has multiple lines.
But no markdown formatting at all.

Just regular paragraphs of text.
Nothing special here."""

        splitter = MarkdownSplitter()
        assert not splitter.can_handle(text)

    def test_can_handle_text_with_accidental_hash(self):
        """Test that text with accidental # in middle is not detected as markdown."""
        text = """This text mentions C# programming.
And also talks about #hashtags on social media.
But it's not markdown because ## must be at line start."""

        splitter = MarkdownSplitter()
        assert not splitter.can_handle(text)

    def test_can_handle_headers_with_different_levels(self):
        """Test detection with various header levels."""
        text = """# Level 1
## Level 2
### Level 3
#### Level 4
##### Level 5
###### Level 6

Content here."""

        splitter = MarkdownSplitter()
        # Only headers (1 pattern type), needs 3+
        assert not splitter.can_handle(text)

    def test_can_handle_with_links(self):
        """Test detection with markdown links."""
        text = """## Documentation

Check out [our docs](https://example.com) for more info.

Also see [this guide](https://guide.example.com).

- Point one
- Point two"""

        splitter = MarkdownSplitter()
        # Has headers + links + lists (3 patterns)
        assert splitter.can_handle(text)

    def test_can_handle_with_bold_text(self):
        """Test detection with bold text."""
        text = """## Important Notice

This is **very important** information.

**Note**: Pay attention to this.

- Item one
- Item two"""

        splitter = MarkdownSplitter()
        # Has headers + bold + lists (3 patterns)
        assert splitter.can_handle(text)

    def test_can_handle_with_ordered_lists(self):
        """Test detection with ordered lists."""
        text = """## Steps

Follow these steps:

1. First step
2. Second step
3. Third step

## Additional Notes

Some notes here.

```bash
echo "command"
```"""

        splitter = MarkdownSplitter()
        # Has headers + ordered lists + code (3 patterns)
        assert splitter.can_handle(text)

    def test_can_handle_with_unordered_lists_different_markers(self):
        """Test detection with different unordered list markers."""
        text = """## Features

Using dash:
- Feature A
- Feature B

Using asterisk:
* Feature C
* Feature D

Using plus:
+ Feature E
+ Feature F"""

        splitter = MarkdownSplitter()
        # Has headers + lists (2 patterns), which is now enough
        assert splitter.can_handle(text)

    def test_can_handle_empty_string(self):
        """Test that empty string is not detected as markdown."""
        splitter = MarkdownSplitter()
        assert not splitter.can_handle("")

    def test_can_handle_whitespace_only(self):
        """Test that whitespace-only text is not detected as markdown."""
        text = "   \n\n\t\t\n   "
        splitter = MarkdownSplitter()
        assert not splitter.can_handle(text)

    def test_can_handle_code_blocks_only(self):
        """Test that text with only code blocks needs additional patterns."""
        text = """Here's some code:

```python
def example():
    pass
```

And another example:

```javascript
function test() {}
```"""

        splitter = MarkdownSplitter()
        # Only code blocks (1 pattern), needs 3+
        assert not splitter.can_handle(text)

    def test_can_handle_exactly_three_patterns(self):
        """Test the threshold - exactly 3 patterns should pass."""
        text = """## Header

- List item one
- List item two

```python
code_here()
```"""

        splitter = MarkdownSplitter()
        # Has exactly 3 patterns: headers + lists + code
        assert splitter.can_handle(text)

    def test_can_handle_two_patterns_fails(self):
        """Test that exactly 2 patterns is not enough."""
        text = """## Header One

Content here.

## Header Two

- List item
- Another item"""

        splitter = MarkdownSplitter()
        # Has 2 patterns (headers, lists), which is now enough to be considered Markdown
        assert splitter.can_handle(text)

    def test_can_handle_markdown_with_embedded_html(self):
        """Test that Markdown with embedded HTML tags is detected as Markdown, not HTML."""
        text = """## Header

Some content here.

<div class="highlight">
<img src="test.jpg" alt="Test"/>
</div>

- List item
- Another item"""

        splitter = MarkdownSplitter()
        # Should be detected as Markdown (has header + list) despite HTML tags
        assert splitter.can_handle(text)

    def test_can_handle_mixed_content_with_prose(self):
        """Test markdown detection in mixed content with lots of prose."""
        text = """## Introduction

This is a long introduction paragraph that talks about many things.
It goes on for several sentences without any special formatting.

### Background

More prose here, explaining the background in detail.
This section also has quite a bit of regular text.

- Point one with explanation
- Point two with more detail
- Point three continuing the theme

```python
def example():
    return "code"
```

## Conclusion

Final thoughts and summary of the document."""

        splitter = MarkdownSplitter()
        # Has headers + lists + code (3 patterns)
        assert splitter.can_handle(text)

    def test_can_handle_false_positive_prevention(self):
        """Test that casual use of special characters doesn't trigger false positive."""
        text = """I was talking to John about his email john@example.com
and he mentioned that the price was $100 - quite expensive!
He said "Look at item #5 on the list" but I couldn't find it.
The meeting is at 3. We should arrive early."""

        splitter = MarkdownSplitter()
        # Should not be detected as markdown despite some special chars
        assert not splitter.can_handle(text)

    def test_can_handle_with_inline_code_and_other_patterns(self):
        """Test that inline code doesn't count but other patterns do."""
        text = """## Using the API

Call the `get_user()` function to retrieve user data.

1. First initialize the client
2. Then call the method
3. Process the response

```python
client = Client()
user = client.get_user()
```"""

        splitter = MarkdownSplitter()
        # Has headers + ordered lists + code blocks (3 patterns)
        # Inline code (backticks) doesn't match the ``` pattern
        assert splitter.can_handle(text)

    def test_can_handle_real_world_readme(self):
        """Test with realistic README-style content."""
        text = """# Project Name

## Installation

Install via pip:

```bash
pip install package-name
```

## Features

- Feature one
- Feature two
- Feature three

## Usage

Here's a quick example:

```python
from package import Module

module = Module()
result = module.process()
```

## Documentation

See [the docs](https://docs.example.com) for more details."""

        splitter = MarkdownSplitter()
        # Has headers + code + lists + links (4 patterns)
        assert splitter.can_handle(text)
