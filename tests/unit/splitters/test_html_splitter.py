from chunkmate.chunkers import Chunk
from chunkmate.splitters import HTMLSplitter


class TestHTMLSplitter:
    """Test suite for HTMLSplitter class."""

    def test_init_default_token_counter(self):
        """Test that splitter initializes with default token counter."""
        splitter = HTMLSplitter(max_chunk_size=512)
        assert splitter.max_chunk_size == 512
        assert splitter.count_tokens is not None
        # Test that default counter works
        token_count = splitter.count_tokens("Hello world")
        assert isinstance(token_count, int)
        assert token_count > 0

    def test_init_custom_token_counter(self):
        """Test that splitter accepts custom token counting function."""
        custom_counter = lambda text: len(text.split())
        splitter = HTMLSplitter(max_chunk_size=100, count_tokens=custom_counter)
        assert splitter.max_chunk_size == 100
        assert splitter.count_tokens("Hello world") == 2

    def test_empty_string(self):
        """Test that empty string returns empty list."""
        splitter = HTMLSplitter()
        chunks = splitter.split("")
        assert chunks == []

    def test_whitespace_only(self):
        """Test that whitespace-only string returns empty list."""
        splitter = HTMLSplitter()
        chunks = splitter.split("   \n\t  ")
        assert chunks == []

    def test_simple_html_within_max_chunk_size(self):
        """Test that simple HTML within max_chunk_size returns single chunk."""
        html = "<html><body><p>This is a short paragraph.</p></body></html>"
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) == 1
        assert isinstance(chunks[0], Chunk)
        assert "short paragraph" in chunks[0].text
        assert chunks[0].token_count <= 1000

    def test_html_to_markdown_conversion(self):
        """Test that HTML is properly converted to Markdown."""
        html = "<h1>Title</h1><p>Paragraph text.</p>"
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) == 1
        # html2text converts h1 to # Title format
        assert "Title" in chunks[0].text
        assert "Paragraph text" in chunks[0].text

    def test_split_by_h2_headings(self):
        """Test that content is split by H2 headings when exceeding max size."""
        html = (
            """
        <html>
            <body>
                <h2>Section One</h2>
                <p>"""
            + ("Content " * 100)
            + """</p>
                <h2>Section Two</h2>
                <p>"""
            + ("More content " * 100)
            + """</p>
            </body>
        </html>
        """
        )
        splitter = HTMLSplitter(max_chunk_size=50)
        chunks = splitter.split(html)

        assert len(chunks) >= 2
        assert all(isinstance(chunk, Chunk) for chunk in chunks)
        assert all(chunk.token_count > 0 for chunk in chunks)

    def test_split_by_h3_headings(self):
        """Test that content is split by H3 headings."""
        html = (
            """
        <html>
            <body>
                <h2>Main Section</h2>
                <h3>Subsection One</h3>
                <p>"""
            + ("Content " * 100)
            + """</p>
                <h3>Subsection Two</h3>
                <p>"""
            + ("More content " * 100)
            + """</p>
            </body>
        </html>
        """
        )
        splitter = HTMLSplitter(max_chunk_size=50)
        chunks = splitter.split(html)

        assert len(chunks) >= 2
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_nested_html_structure(self):
        """Test handling of nested HTML structure."""
        html = """
        <div class="container">
            <div class="header">
                <h2>Title</h2>
            </div>
            <div class="content">
                <p>Paragraph 1</p>
                <p>Paragraph 2</p>
            </div>
        </div>
        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        assert "Title" in chunks[0].text
        assert "Paragraph" in chunks[0].text

    def test_html_with_links(self):
        """Test HTML with anchor tags."""
        html = '<p>Check out <a href="https://example.com">this link</a> for more info.</p>'
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) == 1
        assert "link" in chunks[0].text

    def test_html_with_lists(self):
        """Test HTML with ordered and unordered lists."""
        html = """
        <h2>Features</h2>
        <ul>
            <li>Feature 1</li>
            <li>Feature 2</li>
            <li>Feature 3</li>
        </ul>
        <ol>
            <li>Step 1</li>
            <li>Step 2</li>
        </ol>
        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        assert "Feature" in chunks[0].text
        assert "Step" in chunks[0].text

    def test_html_with_table(self):
        """Test HTML with table structure."""
        html = """
        <table>
            <tr>
                <td>Cell 1</td>
                <td>Cell 2</td>
            </tr>
            <tr>
                <td>Cell 3</td>
                <td>Cell 4</td>
            </tr>
        </table>
        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        assert "Cell" in chunks[0].text

    def test_html_with_special_characters(self):
        """Test HTML with special characters and entities."""
        html = "<p>Special chars: &lt; &gt; &amp; &quot;</p>"
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) == 1
        assert chunks[0].text is not None

    def test_html_with_line_breaks(self):
        """Test HTML with br tags."""
        html = "<p>Line 1<br>Line 2<br/>Line 3</p>"
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) == 1
        assert "Line" in chunks[0].text

    def test_token_count_accuracy(self):
        """Test that token counts are accurate for each chunk."""
        html = "<h2>Section</h2><p>Some content here.</p>"
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        for chunk in chunks:
            # Verify token count matches actual count
            actual_count = splitter.count_tokens(chunk.text)
            assert chunk.token_count == actual_count

    def test_chunk_data_class_properties(self):
        """Test that Chunk objects have correct properties."""
        html = "<h2>Test</h2><p>Content</p>"
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        chunk = chunks[0]
        assert isinstance(chunk, Chunk)
        assert isinstance(chunk.text, str)
        assert isinstance(chunk.token_count, int)
        assert chunk.token_count > 0
        assert len(chunk.text) > 0

    def test_multiple_sections_exceeding_max_size(self):
        """Test multiple sections that each exceed max chunk size."""
        html = (
            """
        <h2>Section One</h2>
        <p>"""
            + ("Long content " * 200)
            + """</p>
        <h2>Section Two</h2>
        <p>"""
            + ("More long content " * 200)
            + """</p>
        <h2>Section Three</h2>
        <p>"""
            + ("Even more content " * 200)
            + """</p>
        """
        )
        splitter = HTMLSplitter(max_chunk_size=100)
        chunks = splitter.split(html)

        assert len(chunks) >= 3
        assert all(isinstance(chunk, Chunk) for chunk in chunks)

    def test_html_with_inline_styles(self):
        """Test HTML with inline styles."""
        html = '<p style="color: red; font-size: 14px;">Styled text</p>'
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        assert "Styled text" in chunks[0].text

    def test_html_with_script_tags(self):
        """Test HTML with script tags (should be removed by html2text)."""
        html = """
        <html>
            <head>
                <script>console.log('test');</script>
            </head>
            <body>
                <p>Visible content</p>
            </body>
        </html>
        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        assert "Visible content" in chunks[0].text

    def test_html_with_comments(self):
        """Test HTML with comments."""
        html = """
        <!-- This is a comment -->
        <p>Actual content</p>
        <!-- Another comment -->
        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        assert "Actual content" in chunks[0].text

    def test_malformed_html(self):
        """Test handling of malformed HTML."""
        html = "<p>Unclosed paragraph<div>Nested without close"
        splitter = HTMLSplitter(max_chunk_size=1000)
        # Should not raise an exception
        chunks = splitter.split(html)
        assert len(chunks) >= 1

    def test_html_with_multiple_header_levels(self):
        """Test HTML with h1-h6 tags."""
        html = """
        <h1>H1 Title</h1>
        <h2>H2 Section</h2>
        <h3>H3 Subsection</h3>
        <h4>H4 Detail</h4>
        <h5>H5 Sub-detail</h5>
        <h6>H6 Finest detail</h6>
        <p>Content</p>
        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        # Headers should be preserved in markdown format
        assert any("Title" in chunk.text for chunk in chunks)

    def test_whitespace_stripped_from_chunks(self):
        """Test that leading/trailing whitespace is handled properly."""
        html = """


        <h2>Section</h2>
        <p>Content</p>


        """
        splitter = HTMLSplitter(max_chunk_size=1000)
        chunks = splitter.split(html)

        assert len(chunks) >= 1
        # Chunks should not be empty
        assert all(chunk.text.strip() for chunk in chunks)


class TestHTMLSplitterCanHandle:
    """Test suite for HTMLSplitter.can_handle() method."""

    def test_can_handle_basic_html(self):
        """Test detection of basic HTML document."""
        html = "<html><head><title>Test</title></head><body><p>Content</p></body></html>"
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_div_and_class(self):
        """Test detection of HTML with div tags and class attributes."""
        html = '<div class="container"><div class="content"><p>Text</p></div></div>'
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_multiple_elements(self):
        """Test detection of HTML with various elements."""
        html = """
        <div>
            <p>Paragraph</p>
            <ul>
                <li>Item 1</li>
                <li>Item 2</li>
            </ul>
            <a href="/link">Link</a>
        </div>
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html5_doctype(self):
        """Test detection of HTML5 doctype."""
        html = """<!DOCTYPE html>
        <html>
            <body>
                <h1>Title</h1>
            </body>
        </html>"""
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_table(self):
        """Test detection of HTML with table structure."""
        html = """
        <div class="container">
            <table>
                <tr><td>Cell 1</td><td>Cell 2</td></tr>
                <tr><td>Cell 3</td><td>Cell 4</td></tr>
            </table>
        </div>
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_images(self):
        """Test detection of HTML with image tags."""
        html = '<div><img src="image.jpg" alt="Image"/><p>Caption</p></div>'
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_self_closing_tags(self):
        """Test detection of HTML with self-closing tags."""
        html = '<div class="content"><p>Line 1<br/>Line 2<hr/>Separated content</p></div>'
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_script_style(self):
        """Test detection of HTML with script and style tags."""
        html = """
        <html>
            <head>
                <style>body { color: red; }</style>
                <script>alert('test');</script>
            </head>
            <body><p>Content</p></body>
        </html>
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_plain_text(self):
        """Test that plain text without HTML is not detected as HTML."""
        text = "This is just plain text without any HTML tags."
        splitter = HTMLSplitter()
        assert splitter.can_handle(text) is False

    def test_can_handle_markdown(self):
        """Test that Markdown content is not detected as HTML."""
        markdown = """
        # Heading

        This is a paragraph with **bold** and *italic* text.

        - List item 1
        - List item 2
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(markdown) is False

    def test_can_handle_text_with_angle_brackets(self):
        """Test that text with angle brackets is not falsely detected as HTML."""
        text = "The value x < 5 and y > 10 are compared."
        splitter = HTMLSplitter()
        assert splitter.can_handle(text) is False

    def test_can_handle_text_with_single_html_tag(self):
        """Test that text with only one HTML tag is not detected (threshold = 3)."""
        text = "This text has one <p> tag but is mostly plain text."
        splitter = HTMLSplitter()
        assert splitter.can_handle(text) is False

    def test_can_handle_text_with_two_html_patterns(self):
        """Test that text with only two HTML patterns is not detected (threshold = 3)."""
        text = "Text with <div> and <p> but not enough to be HTML."
        splitter = HTMLSplitter()
        assert splitter.can_handle(text) is False

    def test_can_handle_exactly_three_patterns(self):
        """Test that text with exactly three HTML patterns is detected."""
        text = '<div class="test"><p>Content</p></div>'
        splitter = HTMLSplitter()
        assert splitter.can_handle(text) is True

    def test_can_handle_empty_string(self):
        """Test that empty string is not detected as HTML."""
        splitter = HTMLSplitter()
        assert splitter.can_handle("") is False

    def test_can_handle_whitespace_only(self):
        """Test that whitespace-only string is not detected as HTML."""
        splitter = HTMLSplitter()
        assert splitter.can_handle("   \n\t  ") is False

    def test_can_handle_json_content(self):
        """Test that JSON content is not detected as HTML."""
        json = '{"key": "value", "array": [1, 2, 3]}'
        splitter = HTMLSplitter()
        assert splitter.can_handle(json) is False

    def test_can_handle_xml_like_content(self):
        """Test handling of XML-like content (may be detected depending on structure)."""
        xml = "<root><item>Value</item><item>Another value</item></root>"
        splitter = HTMLSplitter()
        # XML may or may not be detected depending on patterns
        # Just ensure it doesn't raise an exception
        result = splitter.can_handle(xml)
        assert isinstance(result, bool)

    def test_can_handle_html_fragment(self):
        """Test detection of HTML fragment without full document structure."""
        html = '<div id="content"><h2>Title</h2><p>Paragraph</p></div>'
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_case_insensitive(self):
        """Test that HTML detection is case-insensitive."""
        html = "<HTML><BODY><P>Content</P></BODY></HTML>"
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_attributes(self):
        """Test detection of HTML with various attributes."""
        html = """
        <div id="main" class="container">
            <a href="https://example.com">Link</a>
            <img src="image.png" alt="Image"/>
        </div>
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_mixed_content_with_code(self):
        """Test text with code snippets mentioning HTML."""
        text = """
        This is a tutorial about HTML.
        You can use tags like <p> for paragraphs.
        But this is mostly plain text.
        """
        splitter = HTMLSplitter()
        # Should not be detected as HTML (not enough patterns)
        assert splitter.can_handle(text) is False

    def test_can_handle_real_world_html(self):
        """Test detection of realistic HTML document."""
        html = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <title>Sample Page</title>
            <style>
                body { font-family: Arial; }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>Welcome</h1>
                <nav>
                    <ul>
                        <li><a href="/">Home</a></li>
                        <li><a href="/about">About</a></li>
                    </ul>
                </nav>
            </div>
            <div class="content">
                <p>This is the main content.</p>
                <img src="banner.jpg" alt="Banner"/>
            </div>
            <footer>
                <p>&copy; 2024</p>
            </footer>
        </body>
        </html>
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_html_with_forms(self):
        """Test detection of HTML with form elements."""
        html = """
        <div class="form-container">
            <form action="/submit" method="post">
                <p>Please enter your credentials:</p>
                <input type="text" name="username"/>
                <input type="password" name="password"/>
                <button type="submit">Submit</button>
            </form>
        </div>
        """
        splitter = HTMLSplitter()
        assert splitter.can_handle(html) is True

    def test_can_handle_scoring_threshold(self):
        """Test that scoring threshold of 3 is properly enforced."""
        splitter = HTMLSplitter()

        # Test with progressively more HTML indicators
        text_1_pattern = "<p>text</p>"  # Only p tag
        text_2_patterns = '<p class="test">text</p>'  # p tag + class attribute
        text_3_patterns = '<div class="test"><p>text</p></div>'  # div, p, class

        # Manually count expected matches for verification
        score_1 = sum(
            1
            for pattern in splitter._HTML_INDICATORS
            if __import__("re").search(pattern, text_1_pattern, __import__("re").IGNORECASE)
        )
        score_2 = sum(
            1
            for pattern in splitter._HTML_INDICATORS
            if __import__("re").search(pattern, text_2_patterns, __import__("re").IGNORECASE)
        )
        score_3 = sum(
            1
            for pattern in splitter._HTML_INDICATORS
            if __import__("re").search(pattern, text_3_patterns, __import__("re").IGNORECASE)
        )

        assert score_1 < 3
        assert score_2 < 3
        assert score_3 >= 3

        assert splitter.can_handle(text_3_patterns) is True
