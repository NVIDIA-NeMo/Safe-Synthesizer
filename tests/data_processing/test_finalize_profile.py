# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``finalize_profile`` and the steps that read its decisions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.artifacts.base.fields import FieldType
from nemo_safe_synthesizer.config.evaluate import EvaluationParameters
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.replace_pii import (
    ConditioningColumn,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
)
from nemo_safe_synthesizer.data_processing.dataset import make_json_schema
from nemo_safe_synthesizer.data_processing.dataset_profile import (
    DatasetProfile,
    build_profile,
    finalize_profile,
    read_columns,
)
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.evaluation.components.attribute_inference_protection import AttributeInferenceProtection
from nemo_safe_synthesizer.evaluation.components.column_distribution import ColumnDistribution
from nemo_safe_synthesizer.evaluation.components.pii_replay import PIIReplay
from nemo_safe_synthesizer.evaluation.components.privacy_metric_utils import find_text_fields
from nemo_safe_synthesizer.evaluation.components.sqs_score import SQSScore
from nemo_safe_synthesizer.evaluation.components.text_structure_similarity import TextStructureSimilarity
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import EvaluationDatasets
from nemo_safe_synthesizer.evaluation.reports.multimodal.multimodal_report import MultimodalReport
from nemo_safe_synthesizer.pii_replacer.transform_result import ColumnStatistics


def _finalize(
    columns: Mapping[str, Sequence[object]],
    *,
    plan: PiiReplacementPlan | None = None,
    categorical: dict[str, bool] | None = None,
) -> DatasetProfile:
    """Run ``read_columns`` and ``finalize_profile`` on a CSV-like input whose cells are all text, with blanks as empty strings."""
    text = pd.DataFrame(
        {name: ["" if value is None else str(value) for value in values] for name, values in columns.items()}
    )
    _, profile = read_columns(text, from_text=True)
    return finalize_profile(profile, plan=plan, categorical=categorical)


def _plan() -> PiiReplacementPlan:
    """A plan that replaces a name column, conditioned on a sex column, and rewrites a notes column."""
    return PiiReplacementPlan(
        columns_to_replace=[
            PiiColumnPlan(
                column_name="name",
                entity_type=EntityType.FULL_NAME,
                depends_on=[ConditioningColumn(column_name="sex", entity_type=EntityType.GENDER)],
            ),
            PiiColumnPlan(column_name="phone", entity_type=EntityType.PHONE_NUMBER),
            PiiColumnPlan(column_name="notes", entity_type=EntityType.FREE_TEXT),
        ]
    )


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

    def test_too_many_singletons_are_not_categorical(self):
        values = ["a"] * 95 + ["b", "c", "d", "e", "f"]
        assert not _finalize({"code": values})["code"].categorical

    def test_a_blank_counts_as_one_distinct_value(self):
        # 10 values fit under sqrt(100) = 10; a blank makes 11.
        values = [f"v{i % 10}" for i in range(100)]
        assert _finalize({"code": values})["code"].categorical
        assert not _finalize({"code": values[:-1] + [None]})["code"].categorical

    def test_integer_with_ten_values_is_categorical(self):
        # 25 rows allow only 5 distinct values, but an INTEGER column of up to 10 values is categorical.
        values = [i % 8 for i in range(25)]
        assert _finalize({"rating": values})["rating"].categorical
        # Negative values don't matter: a scale coded -4..4 is treated like one coded 1..9.
        assert _finalize({"scale": [i % 9 - 4 for i in range(25)]})["scale"].categorical
        assert not _finalize({"count": [i % 11 for i in range(25)]})["count"].categorical
        # A blank isn't counted as an extra value here, only in the sqrt(n) rule.
        assert _finalize({"rating": values[:-1] + [None]})["rating"].categorical

    def test_empty_column_is_never_categorical(self):
        assert not _finalize({"empty": [None] * 100})["empty"].categorical

    def test_free_text_is_never_categorical(self):
        notes = ["the patient said the visit went well", "the patient asked for a second opinion"] * 50
        profile = _finalize({"notes": notes})
        assert profile["notes"].entity_type == "free_text"
        assert not profile["notes"].categorical

    def test_gender_is_always_categorical(self):
        # A conditioning column of the plan keeps its values; gender is categorical even with many distinct values.
        sex = [f"s{i}" for i in range(100)]
        profile = _finalize(
            {"name": ["Ann Lee"] * 100, "sex": sex, "phone": ["555"] * 100, "notes": NOTES}, plan=_plan()
        )
        assert profile["sex"].entity_type == "gender"
        assert profile["sex"].categorical

    def test_replaced_column_is_never_categorical(self):
        profile = _finalize(
            {"name": ["Ann Lee"] * 100, "sex": ["F"] * 100, "phone": ["555"] * 100, "notes": NOTES}, plan=_plan()
        )
        assert profile["name"].replace
        assert not profile["name"].categorical

    def test_user_override_wins(self):
        profile = _finalize(
            {"color": ["red", "green"] * 50, "code": [f"c{i}" for i in range(100)]},
            categorical={"color": False, "code": True},
        )
        assert not profile["color"].categorical
        assert profile["code"].categorical

    def test_input_category_column_is_categorical(self):
        df = pd.DataFrame({"code": pd.Series([f"c{i}" for i in range(100)], dtype="category")})
        _, profile = read_columns(df, from_text=False)
        assert finalize_profile(profile)["code"].categorical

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
        assert not finalize_profile(profile, plan=_plan())["name"].categorical

    def test_categorical_true_on_replaced_column_is_a_config_error(self):
        columns = {"name": ["Ann Lee"] * 100, "sex": ["F"] * 100, "phone": ["555"] * 100, "notes": NOTES}
        with pytest.raises(ParameterError, match="'name' is replaced"):
            _finalize(columns, plan=_plan(), categorical={"name": True})
        # Turning categorical off on a replaced column is allowed.
        assert not _finalize(columns, plan=_plan(), categorical={"name": False})["name"].categorical

    def test_override_of_unknown_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="not in the data"):
            _finalize({"color": ["red"] * 10}, categorical={"colour": True})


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
            plan=_plan(),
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
        plan = PiiReplacementPlan(
            columns_to_replace=[PiiColumnPlan(column_name="id", entity_type=EntityType.UNIQUE_IDENTIFIER)]
        )
        profile = _finalize({"id": list(range(100))}, plan=plan)
        assert profile["id"].entity_type == "unique_identifier"
        assert not profile["id"].evaluate_quality


@pytest.mark.unit
class TestEntityTypes:
    def test_without_a_plan_long_text_is_free_text_and_the_rest_other(self):
        profile = _finalize({"notes": NOTES, "name": [f"Ann Lee {i}" for i in range(100)], "age": list(range(100))})
        assert [column.entity_type for column in profile.columns] == ["free_text", "other", "other"]
        assert not any(column.replace for column in profile.columns)

    def test_the_plan_wins_over_the_free_text_rule(self):
        names = [f"Mary Ann de la Cruz {i}" for i in range(100)]  # more than 2 spaces on average
        profile = _finalize({"name": names, "sex": ["F"] * 100, "phone": ["555"] * 100, "notes": NOTES}, plan=_plan())
        assert profile["name"].entity_type == "full_name"
        assert profile["notes"].entity_type == "free_text"
        assert [column.name for column in profile.columns if column.replace] == ["name", "phone", "notes"]


@pytest.mark.unit
class TestGenerationSchema:
    def test_only_categorical_columns_get_an_enum(self):
        df = pd.DataFrame({"color": ["red", "green"] * 50, "code": [f"c{i}" for i in range(100)]})
        _, profile = read_columns(df, from_text=False)

        schema = make_json_schema(df, finalize_profile(profile))
        assert schema["properties"]["color"] == {"enum": ["green", "red"]}
        assert "enum" not in schema["properties"]["code"]

        overridden = make_json_schema(df, finalize_profile(profile, categorical={"color": False}))
        assert "enum" not in overridden["properties"]["color"]

    def test_columns_the_profile_lacks_are_profiled_from_the_data(self):
        df = pd.DataFrame({"color": ["red", "green"] * 50})
        schema = make_json_schema(df, DatasetProfile(columns=[]))
        assert schema["properties"]["color"] == {"enum": ["green", "red"]}


@pytest.mark.unit
class TestEvaluationReadsTheProfile:
    def test_notes_without_a_plan_get_text_metrics(self):
        training = pd.DataFrame({"notes": NOTES, "color": ["red", "green"] * 50})
        synthetic = pd.DataFrame({"notes": list(reversed(NOTES)), "color": ["green", "red"] * 50})
        datasets = EvaluationDatasets.from_dataframes(training, synthetic, dataset_profile=build_profile(training))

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
        field = EvaluationDatasets.from_dataframes(training, synthetic).evaluation_fields[0]
        assert field.training_field_features.type == FieldType.CATEGORICAL
        assert field.synthetic_field_features.type == FieldType.CATEGORICAL

    def test_unscored_columns_get_no_distribution(self):
        training = pd.DataFrame({"code": [f"c{i}" for i in range(100)], "age": list(range(100))})
        datasets = EvaluationDatasets.from_dataframes(training, training.copy())
        fields = {field.name: field for field in datasets.evaluation_fields}
        assert fields["code"].training_field_features.type == FieldType.OTHER
        assert fields["code"].distribution_distance is None
        assert fields["age"].training_field_features.type == FieldType.NUMERIC
        assert datasets.get_tabular_columns() == ["age"]

    def test_text_columns_keep_the_dataframe_labels(self):
        # The profile names columns as text; callers index df with its own labels.
        df = pd.DataFrame({0: NOTES, 1: ["red", "green"] * 50})
        assert find_text_fields(df) == [0]


# 144 rows allow 12 distinct values, so the column is categorical.
MONTHS = [f"2024-{i % 12 + 1:02d}-01" for i in range(144)]
# Days after the 12th, so each value reads only month first.
BIRTH_DATES = [f"{i % 12 + 1:02d}/{i % 15 + 13:02d}/19{i % 40 + 50}" for i in range(120)]


def _typed(columns: Mapping[str, Sequence[str]]) -> tuple[pd.DataFrame, DatasetProfile]:
    """Read a CSV-like input as a job does at load: DATETIME columns become datetimes."""
    df, profile = read_columns(pd.DataFrame(columns), from_text=True)
    return df, finalize_profile(profile)


@pytest.mark.unit
class TestEvaluationReadsDatetimes:
    def test_report_fields_show_dates_as_the_input_wrote_them(self):
        df, profile = _typed({"month": MONTHS})
        assert pd.api.types.is_datetime64_any_dtype(df["month"])
        field = EvaluationDatasets.from_dataframes(df, df.copy(), dataset_profile=profile).evaluation_fields[0]
        assert field.training_field_features.type == FieldType.CATEGORICAL
        assert sorted(field.training_field_features.unique_values_list) == sorted(set(MONTHS))
        assert field.distribution_distance == 0

    def test_attribute_inference_treats_datetime_columns_as_labels(self):
        df, profile = _typed(
            {"month": MONTHS, "color": ["red", "green", "blue"] * 48, "age": [str(i % 50 + 20) for i in range(144)]}
        )
        synthetic = df.sample(frac=1, random_state=0).reset_index(drop=True)
        datasets = EvaluationDatasets.from_dataframes(df, synthetic, dataset_profile=profile, enable_sampling=False)
        attribute_inference = AttributeInferenceProtection.from_evaluation_datasets(
            datasets, SafeSynthesizerParameters()
        )
        assert attribute_inference.score.score is not None

    def test_pii_replay_matches_dates_as_detection_found_them(self):
        # Detection reads dates as text, so replay compares the synthetic datetimes written the same way.
        training, profile = _typed({"birth_date": BIRTH_DATES})
        synthetic, _ = _typed({"birth_date": BIRTH_DATES[:30] + [f"01/13/18{i % 90 + 10}" for i in range(90)]})
        statistics = {
            "birth_date": ColumnStatistics(
                assigned_type="text",
                assigned_entity="date_of_birth",
                detected_entity_counts={"date_of_birth": len(BIRTH_DATES)},
                detected_entity_values={"date_of_birth": set(BIRTH_DATES)},
            )
        }
        config = SafeSynthesizerParameters(evaluation=EvaluationParameters(mia_enabled=False, aia_enabled=False))
        report = MultimodalReport.from_dataframes(
            training, synthetic, column_statistics=statistics, config=config, dataset_profile=profile
        )
        replay = next(component for component in report.components if isinstance(component, PIIReplay))
        [datum] = replay.pii_replay_data
        assert datum.total_synthetic_data == 30
        assert datum.unique_synthetic_data == 30
