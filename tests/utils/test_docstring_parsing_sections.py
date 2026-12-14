from __future__ import annotations

from transformers.utils.chat_template_utils import get_json_schema, parse_google_format_docstring


def test_parse_google_docstring_inline_section_keyword_not_truncated() -> None:
    """Mentioning 'Args:' inline in a summary must not truncate the description."""
    doc = "Builds a query using Args: style syntax.\n\nArgs:\n    x: The query string.\n"
    desc, args, returns = parse_google_format_docstring(doc)
    assert desc == "Builds a query using Args: style syntax."
    assert args == {"x": "The query string."}
    assert returns is None


def test_parse_google_docstring_args_without_summary_line() -> None:
    """A docstring starting directly with 'Args:' must still extract arguments."""
    def fn(x: int, y: str = "a") -> None:
        """Args:
            x: The x value.
            y: The y value.
        """

    schema = get_json_schema(fn)
    props = schema["function"]["parameters"]["properties"]
    assert props["x"]["description"] == "The x value."
    assert props["y"]["description"] == "The y value."


def test_parse_google_docstring_stops_at_examples_and_notes_sections() -> None:
    """Trailing Google sections (Examples:, Notes:, Yields:) must not be parsed as args."""
    doc = (
        "Compute result.\n\n"
        "Args:\n"
        "    x: Input integer.\n\n"
        "Examples:\n"
        "    >>> compute(1)\n"
        "    2\n\n"
        "Notes:\n"
        "    Always returns positive.\n"
    )
    desc, args, returns = parse_google_format_docstring(doc)
    assert desc == "Compute result."
    assert args == {"x": "Input integer."}
    assert returns is None
