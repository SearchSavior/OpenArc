"""``openarc add --max-model-len`` validates the value and writes it to load_config as given."""

import click
import pytest

from src.cli.groups.add import MaxModelLenType


@pytest.mark.parametrize("value, written", [("4096", 4096), ("32k", "32k"), ("1M", "1M"), ("auto", "auto"), ("-1", -1)])
def test_max_model_len_is_written_as_given(value, written):
    assert MaxModelLenType().convert(value, None, None) == written


@pytest.mark.parametrize("value", ["0", "lots", "-5"])
def test_bad_max_model_len_is_a_usage_error(value):
    with pytest.raises(click.UsageError, match="max_model_len"):
        MaxModelLenType().convert(value, None, None)
