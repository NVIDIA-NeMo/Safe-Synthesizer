# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.replace_pii import (
    ConditioningColumn,
    DataToSamplerValueMapping,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
    PiiSamplerBackend,
    PiiSamplerConfig,
    ReplacePiiConfig,
)
from nemo_safe_synthesizer.data_processing.column_settings import replacement_plan
from nemo_safe_synthesizer.data_processing.dataset_profile import read_columns
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.pii_replacer.planning import ResolvedColumns, resolve_columns
from nemo_safe_synthesizer.pii_replacer.planning.dependency_mappings import mapping_inputs

_CATALOG = {EntityType.GENDER: ("female", "male"), EntityType.ETHNIC_BACKGROUND: ("white",)}


def _plan(data_to_sampler_value_mapping: DataToSamplerValueMapping | None = None) -> PiiReplacementPlan:
    return PiiReplacementPlan(
        columns_to_replace=[
            PiiColumnPlan(
                column_name="first_name",
                entity_type=EntityType.FIRST_NAME,
                depends_on=[
                    ConditioningColumn(column_name="sex", entity_type=EntityType.GENDER),
                    ConditioningColumn(column_name="race", entity_type=EntityType.ETHNIC_BACKGROUND),
                ],
            )
        ],
        data_to_sampler_value_mapping=data_to_sampler_value_mapping or {},
    )


def _resolve(
    dataframe: pd.DataFrame,
    *,
    sex_values: dict[str, list[str]] | None = None,
    race_values: dict[str, list[str]] | None = None,
    backend: PiiSamplerBackend = PiiSamplerBackend.NEMOTRON_PERSONAS,
    catalog: dict[EntityType, tuple[str, ...]] | None = None,
) -> ResolvedColumns:
    """Resolve a first name that depends on ``sex`` and ``race``, with rules only, so no value mapping is asked for."""
    columns: dict[str, dict[str, object]] = {
        "first_name": {"entity_type": "first_name", "depends_on": ["sex", "race"]},
        "sex": {"entity_type": "gender"},
        "race": {"entity_type": "ethnic_background"},
    }
    if sex_values is not None:
        columns["sex"]["sampler_values"] = sex_values
    if race_values is not None:
        columns["race"]["sampler_values"] = race_values
    config = SafeSynthesizerParameters.model_validate(
        {
            "data": {"columns": columns},
            "column_classification": {"use_llm": False},
            "replace_pii": ReplacePiiConfig(sampler=PiiSamplerConfig(backend=backend)),
        }
    )
    return resolve_columns(
        dataframe,
        read_columns(dataframe, from_text=False)[1],
        config,
        sampler_value_catalog=catalog if catalog is not None else _CATALOG,
    )


@pytest.mark.unit
class TestDependencyMappings:
    def test_mapping_inputs_report_non_string_values_in_their_mapping_key_form(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Grace"], "sex": [1.0, 2.0], "race": ["White"] * 2})

        inputs = mapping_inputs(
            dataframe,
            _plan(),
            {EntityType.GENDER: ("female", "male"), EntityType.ETHNIC_BACKGROUND: ("white",)},
        )

        assert [(item.column_name, item.source_values) for item in inputs] == [("sex", ("1.0", "2.0"))]

    def test_mapping_inputs_omit_case_insensitive_identity_values(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Grace"],
                "sex": ["Female", "Non-binary"],
                "race": ["White", "Asian"],
            }
        )

        inputs = mapping_inputs(
            dataframe,
            _plan(),
            {
                EntityType.GENDER: ("female", "male"),
                EntityType.ETHNIC_BACKGROUND: ("east asian", "white"),
            },
        )

        assert [(item.column_name, item.source_values) for item in inputs] == [
            ("sex", ("Non-binary",)),
            ("race", ("Asian",)),
        ]

    def test_auto_mapping_rejects_dependency_values_over_128_characters(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["x" * 129], "race": ["White"]})

        with pytest.raises(ParameterError, match="values longer than 128 characters"):
            mapping_inputs(
                dataframe,
                _plan(),
                {
                    EntityType.GENDER: ("female", "male"),
                    EntityType.ETHNIC_BACKGROUND: ("white",),
                },
            )

    def test_values_matching_the_sampler_need_no_mapping_entry(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["Female"], "race": ["WHITE"]})

        resolved = _resolve(dataframe)

        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {}
        assert resolved.settings["sex"].sampler_values == {}

    def test_unmatched_values_are_rejected(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Grace"], "sex": ["X", "Female"], "race": ["White"] * 2})

        with pytest.raises(ParameterError, match=r"counted by column: 'sex' \(1\)"):
            _resolve(dataframe)

    def test_blank_dependency_values_need_no_mapping_entry(self) -> None:
        # Replacement draws a row with a blank dependency cell without that dependency, so planning skips it.
        dataframe = pd.DataFrame(
            {"first_name": ["Ada", "Grace", "Alan"], "sex": ["Female", "", " "], "race": ["White"] * 3}
        )

        resolved = _resolve(dataframe)

        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {}

    def test_set_sampler_values_are_kept_and_reach_the_plan(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["Woman"], "race": ["White"]})

        resolved = _resolve(dataframe, sex_values={"Woman": ["female"]})

        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {"sex": {"Woman": ["female"]}}
        assert resolved.settings["sex"].sampler_values == {"Woman": ["female"]}

    def test_set_sampler_values_the_sampler_cannot_use_are_rejected(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["Female"], "race": ["White"]})

        with pytest.raises(ParameterError, match="maps to woman, which this sampler does not accept"):
            _resolve(dataframe, sex_values={"Woman": ["woman", "female"]})

    def test_mapping_for_a_column_the_sampler_cannot_condition_on_is_rejected(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["Female"], "race": ["Asian"]})

        with pytest.raises(ParameterError, match="column 'race' maps ethnic_background values"):
            _resolve(
                dataframe,
                race_values={"Asian": ["east asian"]},
                backend=PiiSamplerBackend.FAKER,
                catalog={EntityType.GENDER: ("female", "male")},
            )

    def test_a_non_categorical_dependency_is_ignored(self, caplog: pytest.LogCaptureFixture) -> None:
        dataframe = pd.DataFrame(
            {"first_name": ["Ada"] * 1001, "sex": [f"value {row}" for row in range(1001)], "race": ["White"] * 1001}
        )

        with caplog.at_level(logging.WARNING):
            resolved = _resolve(dataframe, sex_values={"value 0": ["female"]})

        assert [
            dependency.column_name
            for dependency in replacement_plan(resolved.settings).columns_to_replace[0].depends_on
        ] == ["race"]
        assert resolved.settings["first_name"].depends_on == ["race"]
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {}
        assert "Ignoring the dependency on column 'sex': has more than 1000 distinct values" in caplog.text

    def test_built_in_variants_resolve_without_an_llm_or_set_entries(self) -> None:
        dataframe = pd.DataFrame(
            {"first_name": ["Ada", "Grace", "Alan", "Mae"], "sex": ["F", "Woman", "M", "female"], "race": ["White"] * 4}
        )

        resolved = _resolve(dataframe)

        expected = {"F": ["female"], "Woman": ["female"], "M": ["male"]}
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {"sex": expected}
        assert resolved.settings["sex"].sampler_values == expected

    def test_built_in_variants_map_to_female_and_male_for_a_localized_persona_catalog(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Grace", "Alan", "Mae"],
                "sex": ["F", "Female", "Man", "Homme"],
                "race": ["White"] * 4,
            }
        )

        resolved = _resolve(
            dataframe,
            catalog={EntityType.GENDER: ("female", "femme", "homme", "male"), EntityType.ETHNIC_BACKGROUND: ("white",)},
        )

        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {
            "sex": {"F": ["female"], "Man": ["male"]}
        }

    def test_set_entries_take_precedence_over_built_in_variants(self) -> None:
        """The built-in spellings join the entries the user set, in the settings that give the plan."""
        dataframe = pd.DataFrame({"first_name": ["Ada", "Alan"], "sex": ["F", "M"], "race": ["White"] * 2})

        resolved = _resolve(dataframe, sex_values={"f": ["female", "male"]})

        expected = {"M": ["male"], "f": ["female", "male"]}
        assert resolved.settings["sex"].sampler_values == expected
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {"sex": expected}

    def test_mapping_inputs_reject_high_cardinality_dependency_columns(self) -> None:
        dataframe = pd.DataFrame(
            {"first_name": ["Ada"] * 1001, "sex": [f"value-{i}" for i in range(1001)], "race": ["White"] * 1001}
        )

        with pytest.raises(ParameterError, match="'sex' has more than 1000 distinct values"):
            mapping_inputs(
                dataframe,
                _plan(),
                {EntityType.GENDER: ("female", "male"), EntityType.ETHNIC_BACKGROUND: ("white",)},
            )
