# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
import random
import re

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.columns import ColumnSettings
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.column_settings import Classification, resolve_column_settings
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, build_profile
from nemo_safe_synthesizer.evaluation.components.pii_replay import (
    PIIReplay,
    _EmbeddedValueIndex,
    _synthetic_replay_counts,
)
from nemo_safe_synthesizer.pii_replacer.transform_result import ColumnStatistics

from ..conftest import profile_frames

logger = logging.getLogger(__name__)


def _replay(
    training: pd.DataFrame,
    synthetic: pd.DataFrame,
    column_statistics: dict[str, ColumnStatistics] | None = None,
    config: SafeSynthesizerParameters | None = None,
    dataset_profile: DatasetProfile | None = None,
) -> PIIReplay:
    """Run PII replay on frames profiled as the evaluation report profiles them."""
    training, synthetic, _, profile = profile_frames(training, synthetic, None, dataset_profile)
    return PIIReplay.from_frames(training, synthetic, profile, column_statistics, config)


@pytest.mark.slow
def test_pii_replay(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_column_statistics):
    """PII analysis on 5k rows - computationally expensive."""
    pii_replay = _replay(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_column_statistics)

    # Detected entities of small_cat and other. The free-text column, which detection didn't scan, isn't checked:
    # its whole values are notes, not PII.
    assert len(pii_replay.pii_replay_data) == 3
    assert "text" not in {datum.column_name for datum in pii_replay.pii_replay_data}

    assert pii_replay.pii_replay_data[0].column_name == "small_cat"
    assert pii_replay.pii_replay_data[0].pii_type == "some_cats"
    assert pii_replay.pii_replay_data[0].total_training_data == 1988
    assert pii_replay.pii_replay_data[0].unique_training_data == 2
    assert pii_replay.pii_replay_data[0].total_synthetic_data == 2044
    assert pii_replay.pii_replay_data[0].unique_synthetic_data == 2
    assert pii_replay.pii_replay_data[0].unique_synthetic_data_percentage == 100.0


def test_pii_replay_column_name_with_apostrophe():
    """Regression: a classified column whose name contains an apostrophe must not crash.

    PII replay previously filtered the synthetic column via ``DataFrame.query`` with a
    backtick-quoted column name. Under Python 3.12+ the query parser routes the backtick
    contents through CPython's tokenizer, so a name like ``judge's score`` raised
    ``SyntaxError: Failed to parse backticks`` (unterminated string literal).
    """
    col = "judge's score"
    training = pd.DataFrame({col: ["foo", "bar", "foo", "baz", "bar"]})
    synthetic = pd.DataFrame({col: ["foo", "foo", "bar", "qux", "qux"]})
    column_statistics = {
        col: ColumnStatistics(
            assigned_type="text",
            assigned_entity="name",
            detected_entity_counts={"name": 4},
            detected_entity_values={"name": {"foo", "bar"}},
            is_transformed=True,
            transform_functions={"fake"},
        )
    }

    pii_replay = _replay(training, synthetic, column_statistics)

    assert len(pii_replay.pii_replay_data) == 1
    datum = pii_replay.pii_replay_data[0]
    assert datum.column_name == col
    assert datum.pii_type == "name"
    assert datum.total_training_data == 4
    assert datum.unique_training_data == 2
    # synthetic values in {"foo", "bar"}: foo, foo, bar -> 3 rows, 2 unique
    assert datum.total_synthetic_data == 3
    assert datum.unique_synthetic_data == 2
    assert datum.unique_synthetic_data_percentage == 100.0


def test_pii_replay_matches_a_phone_number_written_another_way():
    training_phones = ["(555) 123-4567", "555.123.4567", "202-555-0101"]
    training = pd.DataFrame({"phone": training_phones})
    synthetic = pd.DataFrame({"phone": ["555-123-4567", 5551234567, "+1 202 555 0199", "(555) 123-4567"]})
    column_statistics = {
        "phone": ColumnStatistics(
            assigned_type="structured",
            assigned_entity="phone_number",
            detected_entity_counts={"phone_number": 3},
            detected_entity_values={"phone_number": set(training_phones)},
            is_transformed=True,
            transform_functions={"faker"},
        )
    }
    pii_replay = _replay(training, synthetic, column_statistics, SafeSynthesizerParameters())

    datum = pii_replay.pii_replay_data[0]
    # (555) 123-4567 and 555.123.4567 are one number, written two ways.
    assert datum.unique_training_data == 2
    assert datum.total_synthetic_data == 3
    assert datum.unique_synthetic_data == 1
    assert datum.unique_synthetic_data_percentage == 50.0


def test_pii_replay_percentage_rounds_up_to_one_decimal_place():
    training = pd.DataFrame({"name": ["Ada", "Grace", "Katherine"]})
    synthetic = pd.DataFrame({"name": ["Ada", "Margaret"]})
    column_statistics = {
        "name": ColumnStatistics(
            assigned_type="name",
            assigned_entity="name",
            detected_entity_counts={"name": 3},
            detected_entity_values={"name": {"Ada", "Grace", "Katherine"}},
            is_transformed=True,
            transform_functions={"fake"},
        )
    }
    pii_replay = _replay(training, synthetic, column_statistics)

    assert pii_replay.pii_replay_data[0].unique_synthetic_data_percentage == 33.4


def test_pii_replay_matches_numeric_columns_read_back_as_numbers():
    # Detected values are text; the synthetic column reads digits back as integers, or floats with blanks.
    training = pd.DataFrame({"ssn": [123456789, 987654321]})
    synthetic = pd.DataFrame({"ssn": [123456789.0, None, 555443333.0]})
    column_statistics = {
        "ssn": ColumnStatistics(
            assigned_type="structured",
            assigned_entity="national_id",
            detected_entity_counts={"national_id": 2},
            detected_entity_values={"national_id": {"123456789", "987654321"}},
            is_transformed=False,
            transform_functions=set(),
        )
    }
    datum = _replay(training, synthetic, column_statistics).pii_replay_data[0]

    assert datum.total_synthetic_data == 1
    assert datum.unique_synthetic_data == 1


def test_pii_replay_ignores_letter_case_and_checks_only_columns_with_detected_pii():
    training = pd.DataFrame({"name": ["Kenneth", "KENNETH", "Ada"], "city": ["Boston", "Austin", "Boston"]})
    synthetic = pd.DataFrame({"name": ["kenneth", "Grace"], "city": ["Boston", "Denver"]})
    column_statistics = {
        "name": ColumnStatistics(
            assigned_type="structured",
            assigned_entity="first_name",
            detected_entity_counts={"first_name": 3},
            detected_entity_values={"first_name": {"Kenneth", "KENNETH", "Ada"}},
            is_transformed=False,
            transform_functions=set(),
        )
    }
    data = {
        datum.column_name: datum
        for datum in _replay(training, synthetic, column_statistics, SafeSynthesizerParameters()).pii_replay_data
    }

    # "Kenneth" and "KENNETH" are one value, and "kenneth" replays it. "city" has no detected PII.
    assert (data["name"].unique_training_data, data["name"].unique_synthetic_data) == (2, 1)
    assert "city" not in data


def test_pii_replay_finds_detected_values_embedded_in_free_text():
    training = pd.DataFrame({"notes": ["Ada met Grace", "Call Ada"]})
    synthetic = pd.DataFrame({"notes": ["Ada appeared inside a sentence", "Grace and Ada", "No replay here", None]})
    column_statistics = {
        "notes": ColumnStatistics(
            assigned_type="text",
            assigned_entity="free_text",
            detected_entity_counts={"first_name": 3},
            detected_entity_values={"first_name": {"Ada", "Grace"}},
            is_transformed=True,
            transform_functions={"gliner"},
        )
    }
    datum = _replay(training, synthetic, column_statistics).pii_replay_data[0]

    assert datum.total_synthetic_data == 2
    assert datum.unique_synthetic_data == 2
    assert datum.unique_synthetic_data_percentage == 100.0


def test_pii_replay_ignores_detected_values_inside_longer_words():
    training = pd.DataFrame({"notes": ["Ada met Ann"]})
    synthetic = pd.DataFrame({"notes": ["Flights to Canada", "Annual review", "Ada's file"]})
    column_statistics = {
        "notes": ColumnStatistics(
            assigned_type="text",
            assigned_entity="free_text",
            detected_entity_counts={"first_name": 2},
            detected_entity_values={"first_name": {"Ada", "Ann"}},
            is_transformed=True,
            transform_functions={"gliner"},
        )
    }
    datum = _replay(training, synthetic, column_statistics).pii_replay_data[0]

    assert datum.total_synthetic_data == 1
    assert datum.unique_synthetic_data == 1
    assert datum.unique_synthetic_data_percentage == 50.0


_REFERENCE_WORD_CHARACTER = re.compile(r"\w")


def _reference_replayed_values(text: str, values: set[str]) -> set[str]:
    """The original one-regex-per-value search that ``_EmbeddedValueIndex`` must match exactly."""

    def pattern(value: str) -> re.Pattern[str]:
        start = r"(?<!\w)" if _REFERENCE_WORD_CHARACTER.match(value[0]) else ""
        end = r"(?!\w)" if _REFERENCE_WORD_CHARACTER.match(value[-1]) else ""
        return re.compile(f"{start}{re.escape(value)}{end}")

    return {value for value in values if pattern(value).search(text)}


def _random_text(rng: random.Random, max_length: int) -> str:
    # Word characters (ASCII, accented, digit, underscore) and non-word characters (space, punctuation, newline).
    alphabet = ["a", "b", "A", "é", "1", "_", " ", " ", "'", "-", ".", "\n", "@"]
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(1, max_length)))


@pytest.mark.parametrize("seed", range(20))
def test_embedded_value_index_matches_the_regex_search(seed: int):
    rng = random.Random(seed)
    texts = [_random_text(rng, 40) for _ in range(30)]
    values = {_random_text(rng, 4) for _ in range(40)}
    # Add substrings of the texts so many values do occur, including ones that start or end mid-word.
    for _ in range(40):
        text = rng.choice(texts)
        start = rng.randrange(len(text))
        values.add(text[start : rng.randint(start + 1, len(text))])
    index = _EmbeddedValueIndex(values)

    for text in texts:
        assert index.find(text) == _reference_replayed_values(text, values), (text, values)
    # Counting ignores letter case: keys and synthetic text are compared case-folded.
    keys = {value.casefold() for value in values}
    folded_texts = [text.casefold() for text in texts]
    expected_rows = sum(1 for text in folded_texts if _reference_replayed_values(text, keys))
    expected_values = set().union(*(_reference_replayed_values(text, keys) for text in folded_texts))
    assert _synthetic_replay_counts(pd.Series(texts), keys, substring_match=True) == (
        expected_rows,
        len(expected_values),
    )


@pytest.mark.parametrize(
    ("text", "value", "matches"),
    [
        ("Flights to Canada", "Ada", False),
        ("Ada's file", "Ada", True),
        ("x-7 left", "-7", True),
        ("x-7y", "-7", False),
        ("call (555)", "(555)", True),
        ("a.b.", ".b.", True),
        ("ab.", "b.", False),
    ],
)
def test_embedded_value_index_respects_word_boundaries(text: str, value: str, matches: bool):
    assert (value in _EmbeddedValueIndex([value]).find(text)) is matches


def test_pii_replay_checks_pii_columns_from_the_profile_and_skips_kept_ones():
    # Replacement replaced nothing here, so detection recorded nothing; the profile still says which columns are PII.
    training = pd.DataFrame(
        {
            "email": [f"user{i}@example.com" for i in range(29)] + [None],
            "doctor": ["Dr. Ada Lovelace", "Dr. Grace Hopper", "Dr. Alan Turing"] * 10,
            "account_id": [f"ACCT-{i:04d}" for i in range(30)],
            "state": ["CA", "NY", "TX"] * 10,
            "notes": [f"Patient {i} called about a refill and asked for a follow-up visit." for i in range(30)],
        }
    )
    synthetic = pd.DataFrame(
        {
            "email": ["user1@example.com", "new@example.com"],
            "doctor": ["Dr. Grace Hopper", "Dr. New"],
            "account_id": ["ACCT-0001", "ACCT-9999"],
            "state": ["CA"] * 2,
            "notes": ["Patient 1 called about a refill and asked for a follow-up visit."] * 2,
        }
    )
    # The user keeps doctor with replace: false; LLM classification keeps account_id, whose replace is auto.
    df, profile = build_profile(training)
    settings, profile = resolve_column_settings(
        profile,
        {"doctor": ColumnSettings(replace=False)},
        data=df,
        classification=Classification(
            entity_types={
                "email": EntityType.EMAIL,
                "doctor": EntityType.FULL_NAME,
                "account_id": EntityType.UNIQUE_IDENTIFIER,
                "state": EntityType.STATE,
                "notes": EntityType.FREE_TEXT,
            },
            replace={"account_id": False, "notes": True},
        ),
    )
    assert (settings["doctor"].replace, settings["account_id"].replace) == (False, False)
    config = SafeSynthesizerParameters()
    config = config.model_copy(update={"data": config.data.model_copy(update={"columns": settings})})
    replay = _replay(training, synthetic, config=config, dataset_profile=profile)
    data = {datum.column_name: datum for datum in replay.pii_replay_data}
    assert replay.kept_columns == ["doctor", "account_id"]

    # Kept columns aren't checked, state is context, not PII, and whole notes aren't PII values, so without
    # detection the free-text column isn't checked either.
    assert sorted(data) == ["email"]
    assert (data["email"].pii_type, data["email"].unique_synthetic_data) == ("email", 1)
    # The blank email isn't a training PII value.
    assert (data["email"].total_training_data, data["email"].unique_training_data) == (29, 29)
