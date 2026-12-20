
import pandas as pd

from src.recommendation_engine.feature_engineering import clean_text


def test_clean_text_lowercase():
    assert clean_text("STRANGER THINGS") == "stranger things"


def test_clean_text_removes_special_characters():
    assert clean_text("Hello@World!") == "hello world"


def test_clean_text_removes_extra_spaces():
    assert clean_text("Hello    World") == "hello world"


def test_clean_text_handles_missing_values():
    assert clean_text(None) == ""


def test_clean_text_handles_empty_string():
    assert clean_text("") == ""
