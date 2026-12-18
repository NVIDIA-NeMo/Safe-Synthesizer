# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``finalize_profile`` and the steps that read its decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.columns import ColumnSettings, ValueType
from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.column_settings import (
    Classification,
    check_column_names,
    columns_to_read_as_text,
    resolve_column_settings,
)
from nemo_safe_synthesizer.data_processing.dataset import make_json_schema
from nemo_safe_synthesizer.data_processing.dataset_profile import (
    ColumnProfile,
    DatasetProfile,
    apply_value_types,
    build_profile,
    finalize_profile,
    quality_skip_reason,
    read_as_text,
    read_columns,
)
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.evaluation.components.column_distribution import ColumnDistribution
from nemo_safe_synthesizer.evaluation.components.privacy_metric_utils import column_roles
from nemo_safe_synthesizer.evaluation.components.sqs_score import SQSScore
from nemo_safe_synthesizer.evaluation.components.text_structure_similarity import TextStructureSimilarity
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import EvaluationDatasets
from nemo_safe_synthesizer.evaluation.data_model.evaluation_field import FieldType


def _finalize(
    columns: Mapping[str, Sequence[object]],
    *,
    settings: Mapping[str, Mapping[str, object]] | None = None,
) -> DatasetProfile:
    """Run ``read_columns`` and resolve the column settings on a CSV-like input whose cells are all text.

    Blanks are empty strings. ``settings`` holds ``data.columns`` entries, by column name. Columns
    whose entity type needs text are read as text first, as ``resolve_columns`` does.
    """
    text = pd.DataFrame(
        {name: ["" if value is None else str(value) for value in values] for name, values in columns.items()}
    )
    df, profile = read_columns(text, from_text=True)
    user = _settings(settings)
    check_column_names(user, profile_names(profile))
    _, profile = read_as_text(df, profile, columns_to_read_as_text(profile, user, Classification()))
    _, decided = resolve_column_settings(profile, user, classification=Classification())
    return decided


def _settings(settings: Mapping[str, Mapping[str, object]] | None) -> dict[str, ColumnSettings]:
    return {name: ColumnSettings.model_validate(values) for name, values in (settings or {}).items()}


def profile_names(profile: DatasetProfile) -> list[str]:
    return [column.name for column in profile.columns]


def _pii_settings() -> dict[str, dict[str, object]]:
    """Settings that replace a name column, conditioned on a sex column, a phone column, and a notes column."""
    return {
        "name": {"entity_type": "full_name", "depends_on": ["sex"]},
        "sex": {"entity_type": "gender"},
        "phone": {"entity_type": "phone_number"},
        "notes": {"entity_type": "free_text"},
    }


NOTES = [f"patient {i} said the visit went well today" for i in range(100)]


@pytest.mark.unit
class TestCategorical:
    def test_few_values_with_few_singletons_are_categorical(self):
        # 100 rows: at most 10 distinct values and at most 4 that appear once.
        profile = _finalize({"color": ["red", "green", "blue", "gray"] * 25})
        assert profile["color"].categorical

    def test_too_many_distinct_values_are_not_categorical(self):
        profile = _finalize({"code": [f"c{i % 11}" for i in range(100)]})
        assert not profile["code"].categorical

    def test_limits_are_exact_at_whole_roots(self):
        # 64 values allow 8 distinct values and 4 that appear once; 64 ** (1 / 3) as a float is just under 4.
        values = ["s1", "s2", "s3", "s4"] + [f"r{i % 3}" for i in range(60)]
        assert _finalize({"code": values})["code"].categorical

    def test_too_many_singletons_are_not_categorical(self):
        values = ["a"] * 95 + ["b", "c", "d", "e", "f"]
        assert not _finalize({"code": values})["code"].categorical

    def test_blanks_dont_count(self):
        # 10 values fit under sqrt(100) = 10; blanks add neither a value nor rows.
        values = [f"v{i % 10}" for i in range(100)]
        assert _finalize({"code": values + [None] * 50})["code"].categorical

    def test_mostly_blank_one_off_values_are_not_categorical(self):
        # 9 filled values out of 1,000, all different: sqrt(9) = 3 allows only 3 distinct values.
        amounts = [f"{100 + i * 7.31:.2f}" for i in range(9)] + [None] * 991
        assert not _finalize({"amount": amounts})["amount"].categorical
        assert not _finalize({"amount": [100 + i * 37 for i in range(9)] + [None] * 991})["amount"].categorical

    def test_mostly_blank_repeated_value_is_categorical(self):
        assert _finalize({"flag": ["Y"] * 5 + [None] * 995})["flag"].categorical

    def test_integer_columns_follow_the_same_rule(self):
        # 25 rows allow 5 distinct values, whatever the value type.
        assert _finalize({"rating": [i % 5 + 1 for i in range(25)]})["rating"].categorical
        assert not _finalize({"rating": [i % 8 for i in range(25)]})["rating"].categorical

    def test_empty_column_is_never_categorical(self):
        assert not _finalize({"empty": [None] * 100})["empty"].categorical

    def test_free_text_is_never_categorical(self):
        notes = ["the patient said the visit went well", "the patient asked for a second opinion"] * 50
        profile = _finalize({"notes": notes})
        assert profile["notes"].entity_type == "free_text"
        assert not profile["notes"].categorical

    def test_gender_is_always_categorical(self):
        # A conditioning column keeps its values; gender is categorical even with many distinct values.
        sex = [f"s{i}" for i in range(100)]
        profile = _finalize(
            {"name": ["Ann Lee"] * 100, "sex": sex, "phone": ["555"] * 100, "notes": NOTES}, settings=_pii_settings()
        )
        assert profile["sex"].entity_type == "gender"
        assert profile["sex"].categorical

    def test_replaced_column_is_never_categorical(self):
        profile = _finalize(
            {"name": ["Ann Lee"] * 100, "sex": ["F"] * 100, "phone": ["555"] * 100, "notes": NOTES},
            settings=_pii_settings(),
        )
        assert not profile["name"].categorical

    def test_user_override_wins(self):
        profile = _finalize(
            {"color": ["red", "green"] * 50, "code": [f"c{i}" for i in range(100)]},
            settings={"color": {"categorical": False}, "code": {"categorical": True}},
        )
        assert not profile["color"].categorical
        assert profile["code"].categorical

    def test_input_category_column_is_categorical(self):
        df = pd.DataFrame({"code": pd.Series([f"c{i}" for i in range(100)], dtype="category")})
        _, profile = read_columns(df, from_text=False)
        assert finalize_profile(profile)["code"].categorical

    def test_input_boolean_category_column_is_categorical(self):
        # Two values in two filled rows fail the count rule, so only the input category keeps it categorical.
        flags = pd.Series([True, False] + [None] * 98, dtype="category")
        _, profile = read_columns(pd.DataFrame({"flag": flags}), from_text=False)
        assert profile["flag"].input_dtype == "category[bool]"
        assert finalize_profile(profile)["flag"].categorical

    def test_replaced_input_category_column_is_not_categorical(self):
        df = pd.DataFrame(
            {
                "name": pd.Series(["Ann Lee", "Bo Chan"] * 50, dtype="category"),
                "sex": ["F", "M"] * 50,
                "phone": ["555"] * 100,
                "notes": NOTES,
            }
        )
        _, profile = read_columns(df, from_text=False)
        assert not finalize_profile(profile, settings=_settings(_pii_settings()))["name"].categorical

    def test_categorical_true_on_replaced_column_is_a_config_error(self):
        columns = {"name": ["Ann Lee"] * 100, "sex": ["F"] * 100, "phone": ["555"] * 100, "notes": NOTES}
        # replace is inferred from the entity type, so the combination is caught once it is decided.
        settings = {**_pii_settings(), "name": {"entity_type": "full_name", "categorical": True}}
        with pytest.raises(
            ParameterError, match="categorical: true on a replaced column.*replace was inferred as true"
        ):
            _finalize(columns, settings=settings)
        # Turning categorical off on a replaced column is allowed.
        settings["name"] = {"entity_type": "full_name", "categorical": False}
        assert not _finalize(columns, settings=settings)["name"].categorical

    def test_categorical_true_on_a_kept_name_column_is_allowed(self):
        doctors = ["Dr. Lee", "Dr. Chan"] * 50
        profile = _finalize({"doctor": doctors}, settings={"doctor": {"entity_type": "full_name", "replace": False}})
        assert profile["doctor"].categorical
        assert not profile["doctor"].replace

    def test_override_of_unknown_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="not in the data"):
            _finalize({"color": ["red"] * 10}, settings={"colour": {"categorical": True}})

    def test_enum_values_make_a_column_categorical(self):
        profile = _finalize({"code": [f"c{i}" for i in range(100)]}, settings={"code": {"enum_values": ["c1"]}})
        assert profile["code"].categorical


@pytest.mark.unit
class TestEvaluateQuality:
    def test_rules(self):
        profile = _finalize(
            {
                "name": [f"Person {i}" for i in range(100)],
                "sex": ["F", "M"] * 50,
                "phone": [f"555-{i:04d}" for i in range(100)],
                "notes": NOTES,
                "empty": [None] * 100,
                "code": [f"c{i}" for i in range(100)],
                "color": ["red", "green"] * 50,
                "age": list(range(100)),
                "price": [f"{i}.5" for i in range(100)],
                "visit": [f"2024-01-{i % 28 + 1:02d} 10:{i % 60:02d}" for i in range(100)],
                "month": ["2024-01-01", "2024-02-01"] * 50,
            },
            settings=_pii_settings(),
        )
        scored = {column.name: column.evaluate_quality for column in profile.columns}
        assert scored == {
            "name": False,  # TEXT, neither categorical nor free text (a replaced name)
            "sex": True,  # categorical
            "phone": False,  # identifier-like
            "notes": True,  # free text
            "empty": False,
            "code": False,  # TEXT, neither categorical nor free text
            "color": True,  # categorical TEXT
            "age": True,  # INTEGER
            "price": True,  # DECIMAL
            "visit": False,  # DATETIME that isn't categorical
            "month": True,  # categorical DATETIME
        }

    def test_identifier_like_number_is_not_scored(self):
        profile = _finalize({"id": list(range(100))}, settings={"id": {"entity_type": "unique_identifier"}})
        assert profile["id"].entity_type == "unique_identifier"
        assert not profile["id"].evaluate_quality

    def test_the_column_settings_override_the_default(self):
        profile = _finalize(
            {"code": [f"c{i}" for i in range(100)], "age": list(range(100))},
            settings={"code": {"evaluate_quality": True}, "age": {"evaluate_quality": False}},
        )
        assert quality_skip_reason(profile["code"]) is not None
        assert profile["code"].evaluate_quality
        assert not profile["age"].evaluate_quality

    @pytest.mark.parametrize(
        ("value_type", "entity_type", "categorical", "reason"),
        [
            (ValueType.EMPTY, EntityType.OTHER, False, "Every value is missing"),
            (
                ValueType.INTEGER,
                EntityType.UNIQUE_IDENTIFIER,
                False,
                "Identifier-like entity type: unique_identifier",
            ),
            (ValueType.TEXT, EntityType.OTHER, False, "Text that is neither categorical nor free text"),
            (ValueType.DATETIME, EntityType.OTHER, False, "Dates aren't scored unless the column is categorical"),
            (ValueType.TEXT, EntityType.OTHER, True, None),
            (ValueType.TEXT, EntityType.FREE_TEXT, False, None),
            (ValueType.DATETIME, EntityType.OTHER, True, None),
            (ValueType.INTEGER, EntityType.OTHER, False, None),
        ],
    )
    def test_skip_reason(self, value_type, entity_type, categorical, reason):
        column = ColumnProfile(name="c", value_type=value_type, entity_type=entity_type, categorical=categorical)
        assert quality_skip_reason(column) == reason

    @pytest.mark.parametrize(
        ("entity_type", "categorical", "reason"),
        [(EntityType.FREE_TEXT, False, "Holds JSON"), (EntityType.OTHER, True, None)],
    )
    def test_json_skip_reason(self, entity_type, categorical, reason):
        column = ColumnProfile(
            name="c", value_type=ValueType.TEXT, entity_type=entity_type, categorical=categorical, holds_json=True
        )
        assert quality_skip_reason(column) == reason


@pytest.mark.unit
class TestJsonColumns:
    def test_json_columns_with_few_values_are_categorical_and_scored(self):
        df = pd.DataFrame({"tags": [["a"], ["b", "c"]] * 50, "meta": [{"k": 1}, {"k": 2}] * 50})
        _, profile = read_columns(df, from_text=False)
        finalized = finalize_profile(profile)
        for name in ("tags", "meta"):
            assert finalized[name].holds_json
            assert finalized[name].categorical
            assert finalized[name].evaluate_quality

    def test_json_columns_that_arent_categorical_arent_scored(self):
        """These objects average more than 2 spaces, so they are free text, which would otherwise be scored."""
        df = pd.DataFrame({"meta": [f'{{"id": {i}, "note": "a b c"}}' for i in range(100)]})
        _, profile = read_columns(df, from_text=True)
        finalized = finalize_profile(profile)
        assert finalized["meta"].holds_json
        assert finalized["meta"].entity_type == EntityType.FREE_TEXT
        assert not finalized["meta"].categorical
        assert not finalized["meta"].evaluate_quality


@pytest.mark.unit
class TestEntityTypes:
    def test_without_settings_long_text_is_free_text_and_the_rest_other(self):
        profile = _finalize({"notes": NOTES, "name": [f"Ann Lee {i}" for i in range(100)], "age": list(range(100))})
        assert [column.entity_type for column in profile.columns] == ["free_text", "other", "other"]

    def test_a_set_entity_type_wins_over_the_free_text_rule(self):
        names = [f"Mary Ann de la Cruz {i}" for i in range(100)]  # more than 2 spaces on average
        profile = _finalize(
            {"name": names, "sex": ["F"] * 100, "phone": ["555"] * 100, "notes": NOTES}, settings=_pii_settings()
        )
        assert profile["name"].entity_type == "full_name"
        assert profile["notes"].entity_type == "free_text"


@pytest.mark.unit
class TestGenerationSchema:
    def test_only_categorical_columns_get_an_enum(self):
        df = pd.DataFrame({"color": ["red", "green"] * 50, "code": [f"c{i}" for i in range(100)]})
        _, profile = read_columns(df, from_text=False)

        schema = make_json_schema(df, finalize_profile(profile))
        assert schema["properties"]["color"] == {"enum": ["green", "red"]}
        assert "enum" not in schema["properties"]["code"]

        overridden = make_json_schema(
            df, finalize_profile(profile, settings={"color": ColumnSettings(categorical=False)})
        )
        assert "enum" not in overridden["properties"]["color"]

    def test_columns_the_profile_lacks_are_profiled_from_the_data(self):
        df = pd.DataFrame({"color": ["red", "green"] * 50})
        schema = make_json_schema(df, DatasetProfile(columns=[]))
        assert schema["properties"]["color"] == {"enum": ["green", "red"]}


def _evaluation_datasets(
    training: pd.DataFrame, synthetic: pd.DataFrame, dataset_profile: DatasetProfile | None = None
) -> EvaluationDatasets:
    """Profile ``training`` and convert ``synthetic`` with the profile, as a job does, then build the datasets."""
    training, profile = build_profile(training, dataset_profile)
    return EvaluationDatasets.from_dataframes(training, apply_value_types(synthetic, profile), dataset_profile=profile)


@pytest.mark.unit
class TestEvaluationReadsTheProfile:
    def test_notes_without_a_plan_get_text_metrics(self):
        training = pd.DataFrame({"notes": NOTES, "color": ["red", "green"] * 50})
        synthetic = pd.DataFrame({"notes": list(reversed(NOTES)), "color": ["green", "red"] * 50})
        datasets = _evaluation_datasets(training, synthetic, dataset_profile=build_profile(training)[1])

        assert datasets.get_text_columns() == ["notes"]
        text_structure = TextStructureSimilarity.from_evaluation_datasets(datasets)
        assert text_structure.score.score is not None
        column_distribution = ColumnDistribution.from_evaluation_datasets(datasets)
        sqs = SQSScore.from_components([column_distribution, text_structure])
        assert sqs.score.score is not None

    def test_training_and_synthetic_copies_share_one_type(self):
        # The synthetic copy looks like free text on its own; the profile of the training data decides.
        training = pd.DataFrame({"color": ["red", "green"] * 50})
        synthetic = pd.DataFrame({"color": [f"a b c d {i}" for i in range(100)]})
        field = _evaluation_datasets(training, synthetic).evaluation_fields[0]
        assert field.training_field_features.type == FieldType.CATEGORICAL
        assert field.synthetic_field_features.type == FieldType.CATEGORICAL

    def test_unscored_columns_get_no_distribution(self):
        training = pd.DataFrame({"code": [f"c{i}" for i in range(100)], "age": list(range(100))})
        datasets = _evaluation_datasets(training, training.copy())
        fields = {field.name: field for field in datasets.evaluation_fields}
        assert fields["code"].training_field_features.type == FieldType.OTHER
        assert fields["code"].distribution_distance is None
        assert fields["age"].training_field_features.type == FieldType.NUMERIC
        assert datasets.get_tabular_columns() == ["age"]

    def test_text_columns_keep_the_dataframe_labels(self):
        # The profile names columns as text; callers index df with its own labels.
        df = pd.DataFrame({0: NOTES, 1: ["red", "green"] * 50})
        text, _, label = column_roles(df, build_profile(df)[1])
        assert (text, label) == ([0], [1])
