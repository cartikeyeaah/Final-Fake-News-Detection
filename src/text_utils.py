"""Shared text cleaning and formatting utilities for training and inference."""

import re

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
REUTERS_PREFIX_PATTERN = re.compile(
    r"^\s*(?:[A-Z][A-Za-z.\-\s/]{1,40}\s*)?\(\s*Reuters\s*\)\s*[-–—:]\s*",
    re.IGNORECASE,
)
REUTERS_TAG_PATTERN = re.compile(r"\(\s*Reuters\s*\)", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str, strip_source_leakage: bool = True) -> str:
    """Clean raw news text while preserving syntax for transformer tokenizers.

    Transformer models rely on punctuation and function words for contextual
    attention, so we intentionally avoid stopword removal or stemming here.
    """
    if not isinstance(text, str):
        return ""

    cleaned = HTML_TAG_PATTERN.sub(" ", text)
    cleaned = URL_PATTERN.sub(" ", cleaned)

    if strip_source_leakage:
        cleaned = REUTERS_PREFIX_PATTERN.sub("", cleaned)
        cleaned = REUTERS_TAG_PATTERN.sub(" ", cleaned)

    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def combine_title_and_text(
    title: str, text: str, strip_source_leakage: bool = True
) -> str:
    """Combine article headline and body into a single cleaned input string."""
    clean_title = clean_text(title, strip_source_leakage=strip_source_leakage)
    clean_body = clean_text(text, strip_source_leakage=strip_source_leakage)

    if clean_title and clean_body:
        return f"{clean_title}. {clean_body}"
    return clean_title or clean_body
