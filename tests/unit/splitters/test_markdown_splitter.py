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
        """Test that text with only headers is not detected as markdown (needs 2+ patterns)."""
        text = """## Section One

Content here.

## Section Two

More content."""

        splitter = MarkdownSplitter()
        # Only has headers (1 pattern), needs 2+ for detection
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

    def test_can_handle_with_frontmatter_and_headers(self):
        """Test that YAML frontmatter counts as a Markdown indicator.

        Docs with frontmatter but only plain-prose body (e.g. only ### headers,
        no links or lists) previously scored 1 and fell through to TextSplitter.
        Frontmatter is exclusively a Markdown convention, so it must count.
        """
        text = (
            "---\n"
            "id: my-doc\n"
            "title: My Guide\n"
            "tags:\n"
            "  - engineering\n"
            "---\n"
            "\n"
            "### Overview\n"
            "\n"
            "Some plain prose without links or lists."
        )
        splitter = MarkdownSplitter()
        # Frontmatter (1) + headers (1) = 2 patterns → True
        assert splitter.can_handle(text)

    def test_can_handle_frontmatter_alone_not_enough(self):
        """Frontmatter alone (score 1) should not trigger MarkdownSplitter."""
        text = "---\ntitle: Bare Frontmatter\n---\n\nJust plain prose. No Markdown."
        splitter = MarkdownSplitter()
        assert not splitter.can_handle(text)


class TestMarkdownSplitterContext:
    """Test suite for MarkdownSplitter contextual enrichment and frontmatter handling."""

    def _word_counter(self, text: str) -> int:
        return len(text.split())

    def test_context_includes_document_title(self):
        """Test that context contains the H1 document title."""
        text = "# API Reference\n\nSome introductory content here."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert "Document: API Reference" in chunks[0].metadata["context"]

    def test_context_includes_header_breadcrumb(self):
        """Test that context contains the header hierarchy as a breadcrumb."""
        text = (
            "# User Guide\n\n"
            "## Installation\n"
            + ("word " * 100)
            + "\n\n### Prerequisites\n"
            + ("word " * 100)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        prereq_chunk = next(c for c in chunks if "Prerequisites" in c.text)
        ctx = prereq_chunk.metadata["context"]
        assert "Section: Installation > Prerequisites" in ctx
        assert "Document: User Guide" in ctx

    def test_context_with_h2_only_breadcrumb(self):
        """Test context when chunk falls under H2 without H3."""
        text = (
            "# Getting Started\n\n"
            "## Quick Start\n"
            + ("content " * 100)
            + "\n\n## Advanced Usage\n"
            + ("content " * 100)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        quick_chunk = next(c for c in chunks if "Quick Start" in c.text)
        ctx = quick_chunk.metadata["context"]
        assert "Section: Quick Start" in ctx
        assert "Document: Getting Started" in ctx

    def test_context_stored_in_metadata(self):
        """Test that context is stored in metadata['context'] as a string."""
        text = "# Title\n\n## Section\nContent here."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert "context" in chunks[0].metadata
        assert isinstance(chunks[0].metadata["context"], str)

    def test_chunks_without_headers_get_document_context(self):
        """Test that chunks with no headers still get document-level context."""
        text = "# My Document\n\nJust some plain content without any section headers."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert "Document: My Document" in chunks[0].metadata["context"]

    def test_document_without_h1(self):
        """Test graceful handling when document has no H1 heading."""
        text = (
            "## Section One\n"
            + ("word " * 100)
            + "\n\n## Section Two\n"
            + ("word " * 100)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        for chunk in chunks:
            ctx = chunk.metadata["context"]
            assert "context" in chunk.metadata
            assert "Document:" not in ctx
            assert "Section:" in ctx

    def test_document_without_h1_uses_section_breadcrumb(self):
        """Test that documents without H1 still produce section breadcrumbs."""
        text = (
            "## Authentication\n"
            + ("word " * 100)
            + "\n\n### OAuth\n"
            + ("word " * 100)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        oauth_chunk = next(c for c in chunks if "OAuth" in c.text)
        ctx = oauth_chunk.metadata["context"]
        assert "Section: Authentication > OAuth" in ctx

    def test_empty_string_returns_empty_list(self):
        """Test that empty input returns empty list (inherited behavior)."""
        splitter = MarkdownSplitter(max_chunk_size=1000)
        assert splitter.split("") == []

    def test_whitespace_only_returns_empty_list(self):
        """Test that whitespace-only input returns empty list."""
        splitter = MarkdownSplitter(max_chunk_size=1000)
        assert splitter.split("   \n\n\t  ") == []

    def test_can_handle_delegates_to_parent(self):
        """Test that can_handle() uses the inherited MarkdownSplitter logic."""
        splitter = MarkdownSplitter()

        md_text = "## Title\n\n- Item\n- Item\n\n```python\ncode()\n```"
        assert splitter.can_handle(md_text)

        plain_text = "Just some plain text."
        assert not splitter.can_handle(plain_text)

    def test_no_headers_no_title_fallback_context(self):
        """Test fallback context when there are no headers and no H1."""
        text = "Just plain content with no markdown structure at all."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert chunks[0].metadata["context"] == ""

    def test_all_chunks_have_context(self):
        """Test that every chunk produced has a context field."""
        text = (
            "# Full Guide\n\n"
            "## Part One\n"
            + ("alpha " * 80)
            + "\n\n### Sub A\n"
            + ("beta " * 80)
            + "\n\n## Part Two\n"
            + ("gamma " * 80)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        assert len(chunks) >= 3
        for chunk in chunks:
            assert "context" in chunk.metadata
            assert isinstance(chunk.metadata["context"], str)
            assert len(chunk.metadata["context"]) > 0

    def test_chunk_text_is_not_modified(self):
        """Test that the chunk text itself is unchanged (context is metadata only)."""
        text = "# Doc\n\n## Section\nHello world content here."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert "Hello world content here" in chunks[0].text
        assert "Document:" not in chunks[0].text

    def test_single_chunk_with_title_and_headers(self):
        """Test a small document that fits in one chunk still gets context."""
        text = "# API Docs\n\n## Overview\n\nThis API provides REST endpoints."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert "Document: API Docs" in chunks[0].metadata["context"]

    def test_token_counts_are_correct(self):
        """Test that token counts match the chunk text (not inflated by context)."""
        text = (
            "# Guide\n\n"
            "## Setup\n"
            + ("word " * 100)
            + "\n\n## Usage\n"
            + ("word " * 100)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        for chunk in chunks:
            assert chunk.token_count == self._word_counter(chunk.text)

    def test_frontmatter_stripped_from_chunks(self):
        """Test that YAML frontmatter does not appear in chunk text."""
        text = "---\ntitle: My API\ndescription: A REST API\n---\n\n## Endpoints\n\nGET /users"
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        for chunk in chunks:
            assert "---" not in chunk.text
            assert "title:" not in chunk.text
            assert "description: A REST API" not in chunk.text

    def test_frontmatter_title_used_in_context(self):
        """Test that frontmatter title is preferred over H1."""
        text = "---\ntitle: Frontmatter Title\n---\n\n# H1 Title\n\nContent here."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert "Document: Frontmatter Title" in chunks[0].metadata["context"]
        assert "H1 Title" not in chunks[0].metadata["context"]

    def test_frontmatter_falls_back_to_h1_when_no_title(self):
        """Test fallback to H1 when frontmatter has no title field."""
        text = "---\ndescription: Some desc\n---\n\n# Fallback Title\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert "Document: Fallback Title" in chunks[0].metadata["context"]

    def test_frontmatter_description_not_in_context(self):
        """Test that frontmatter description does not appear in context."""
        text = "---\ntitle: Guide\ndescription: Complete API reference\n---\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        ctx = chunks[0].metadata["context"]
        assert "Description" not in ctx
        assert "Complete API reference" not in ctx
        assert "Document: Guide" in ctx

    def test_frontmatter_tags_not_in_context(self):
        """Test that frontmatter tags do not appear in context."""
        text = "---\ntitle: Guide\ntags:\n  - auth\n  - rest\n  - api\n---\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        ctx = chunks[0].metadata["context"]
        assert "Tags" not in ctx
        assert "auth" not in ctx
        assert "Document: Guide" in ctx

    def test_frontmatter_tags_inline_list_not_in_context(self):
        """Test that inline YAML tags do not appear in context."""
        text = "---\ntitle: Guide\ntags: [auth, rest]\n---\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        ctx = chunks[0].metadata["context"]
        assert "Tags" not in ctx
        assert "Document: Guide" in ctx

    def test_frontmatter_fields_excluded_from_context(self):
        """Test that frontmatter fields other than title are not in context."""
        text = "---\ntitle: Guide\nslug: /guide\nid: doc-123\nauthor: Jane\ndescription: Desc\n---\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        ctx = chunks[0].metadata["context"]
        assert ctx == "Document: Guide"

    def test_invalid_frontmatter_ignored(self):
        """Test that malformed YAML frontmatter is treated as regular content."""
        text = "---\n: invalid yaml [[\n---\n\n## Section\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) >= 1

    def test_frontmatter_only_document(self):
        """Test a document with only frontmatter and no body content."""
        text = "---\ntitle: Empty Doc\n---\n"
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 0

    def test_frontmatter_with_multi_chunk_split(self):
        """Test that frontmatter context applies to all chunks after splitting."""
        text = (
            "---\ntitle: API Reference\ndescription: REST API docs\n---\n\n"
            "## Authentication\n"
            + ("auth content " * 50)
            + "\n\n## Endpoints\n"
            + ("endpoint content " * 50)
        )
        splitter = MarkdownSplitter(
            max_chunk_size=50, count_tokens=self._word_counter
        )
        chunks = splitter.split(text)

        assert len(chunks) >= 2
        for chunk in chunks:
            ctx = chunk.metadata["context"]
            assert "Document: API Reference" in ctx
            assert "Description" not in ctx
            assert "---" not in chunk.text

    def test_no_frontmatter_works_as_before(self):
        """Test that documents without frontmatter still work normally."""
        text = "# Title\n\nContent here."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) == 1
        assert "Document: Title" in chunks[0].metadata["context"]

    def test_frontmatter_non_dict_ignored(self):
        """Test that frontmatter parsing to a non-dict (e.g. a string) is ignored."""
        text = "---\njust a string\n---\n\n## Section\n\nContent."
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        assert "just a string" in chunks[0].text

    def test_h1_inside_code_block_not_used_as_title(self):
        """H1-like lines inside fenced code blocks must not be picked up as the document title."""
        text = (
            "## Overview\n\nSome content.\n\n"
            "```bash\n# /etc/yum.repos.d/8.x-yum.repo\nbaseurl=https://example.com\n```\n\n"
            "## Conclusion\n\nDone."
        )
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        ctx = chunks[0].metadata["context"]
        assert "/etc/yum.repos.d/8.x-yum.repo" not in ctx
        assert "Document:" not in ctx

    def test_frontmatter_title_picked_for_minimal_markdown_body(self):
        """Frontmatter title must be used even when body has only H3 headers and prose.

        Previously, such documents scored only 1 Markdown indicator (headers),
        falling below the threshold so TextSplitter was selected instead of
        MarkdownSplitter, causing the frontmatter to appear raw in chunk text
        and context to be None.
        """
        text = (
            "---\n"
            "id: widget-deployment-guide\n"
            "slug: /platform/services/widget-deployment\n"
            "title: Widget Deployment Operations Guide\n"
            "tags:\n"
            "  - 'platform engineering'\n"
            "---\n"
            "\n"
            "### Deployment Overview\n"
            "\n"
            "This document outlines the process for deploying widgets to the production environment.\n"
            "\n"
            "### Widget Configuration\n"
            "\n"
            "A new bot user account has been created specifically for automated widget deployments.\n"
        )
        splitter = MarkdownSplitter(max_chunk_size=1000)
        chunks = splitter.split(text)

        assert len(chunks) >= 1
        for chunk in chunks:
            assert "Document: Widget Deployment Operations Guide" in chunk.metadata["context"]
            assert "---" not in chunk.text
