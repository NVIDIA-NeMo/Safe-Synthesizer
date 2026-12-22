# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.column_classification import ColumnClassificationParameters
from nemo_safe_synthesizer.config.columns import SETTING_FIELDS, ValueType
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.replace_pii import (
    ConditioningColumn,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
    PiiSamplerBackend,
    PiiSamplerConfig,
    ReplacePiiConfig,
)
from nemo_safe_synthesizer.data_processing.column_settings import Classification, replacement_plan
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, read_columns
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.pii_replacer.llm_client import InferenceSettings
from nemo_safe_synthesizer.pii_replacer.planning import (
    PlanCompletion,
    PlanDiscoveryInput,
    PlanEnhancer,
    resolve_columns,
)
from nemo_safe_synthesizer.pii_replacer.planning.llm import _column_samples

from ..conftest import FakeLocalServer

_LLM_ENHANCER = "nemo_safe_synthesizer.pii_replacer.planning.llm.LLMPlanEnhancer"
_GENDER_CATALOG = {EntityType.GENDER: ("female", "male")}


class ScriptedClassifier(PlanEnhancer):
    """Stands in for the LLM: records each input, answers with fixed entity types, and completes plans from ``plan``.

    ``plan`` gives the patterns and dependencies the LLM would add, for the columns each completion asks about.
    """

    def __init__(
        self,
        entity_types: Mapping[str, EntityType] | None = None,
        plan: PiiReplacementPlan | None = None,
        *,
        servers: list[FakeLocalServer] | None = None,
        replace: Mapping[str, bool] | None = None,
    ) -> None:
        self.entity_types = dict(entity_types or {})
        self.replace = dict(replace or {})
        self.plan = plan or PiiReplacementPlan()
        self.servers = servers
        self.inputs: list[PlanDiscoveryInput] = []
        self.completions: list[PlanCompletion] = []
        self.running_during: dict[str, bool] = {}

    def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
        self.inputs.append(discovery_input)
        if self.servers:
            self.running_during["classify"] = self.servers[-1].running
        return Classification(entity_types=self.entity_types, replace=self.replace)

    def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
        self.completions.append(completion)
        scripted = {spec.column_name: spec for spec in self.plan.columns_to_replace}
        specs = []
        for spec in completion.plan.columns_to_replace:
            answer = scripted.get(spec.column_name)
            update: dict[str, object] = {}
            if answer is not None and spec.column_name in completion.propose_patterns:
                update["pattern"] = answer.pattern
            if answer is not None and spec.column_name in completion.select_dependencies:
                update["depends_on"] = answer.depends_on
            specs.append(spec.model_copy(update=update))
        return PiiReplacementPlan(
            columns_to_replace=specs, data_to_sampler_value_mapping=completion.plan.data_to_sampler_value_mapping
        )

    def discover_data_to_sampler_value_mapping(
        self, dataframe: pd.DataFrame, plan: PiiReplacementPlan, catalog: object
    ) -> dict[str, dict[str, list[str]]]:
        if self.servers:
            self.running_during["map"] = self.servers[-1].running
        return {"sex": {"X": ["female", "male"]}}


class RecordingMapper:
    """Value-mapping stand-in that records each call and answers with a fixed mapping."""

    def __init__(self, mapping: dict[str, dict[str, list[str]]]) -> None:
        self.mapping = mapping
        self.calls = 0

    def discover_data_to_sampler_value_mapping(
        self, dataframe: pd.DataFrame, plan: PiiReplacementPlan, catalog: object
    ) -> dict[str, dict[str, list[str]]]:
        self.calls += 1
        return self.mapping


class FailingClassifier(PlanEnhancer):
    def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
        raise AssertionError("LLM classification must not run")

    def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
        raise AssertionError("LLM plan completion must not run")

    def discover_data_to_sampler_value_mapping(
        self, dataframe: pd.DataFrame, plan: PiiReplacementPlan, catalog: object
    ) -> dict[str, dict[str, list[str]]]:
        raise AssertionError("value mapping must not run")


def _profile(dataframe: pd.DataFrame) -> DatasetProfile:
    return read_columns(dataframe, from_text=False)[1]


def _config(
    columns: Mapping[str, Mapping[str, object]] | None = None,
    *,
    replace_pii: ReplacePiiConfig | None = ReplacePiiConfig(sampler=PiiSamplerConfig(backend=PiiSamplerBackend.FAKER)),
    use_llm: bool = True,
    **data: object,
) -> SafeSynthesizerParameters:
    return SafeSynthesizerParameters.model_validate(
        {
            "data": {"columns": dict(columns or {}), **data},
            "column_classification": ColumnClassificationParameters(use_llm=use_llm),
            "replace_pii": replace_pii,
        }
    )


def _targets(plan: PiiReplacementPlan) -> list[str]:
    return [spec.column_name for spec in plan.columns_to_replace]


@pytest.fixture
def fixture_patient_df() -> pd.DataFrame:
    """Return grouped patient rows for column resolution tests."""
    return pd.DataFrame(
        {
            "patient_id": [1, 1, 2, 2],
            "event_index": [1, 2, 1, 2],
            "name": ["Ada Lovelace", "Ada Lovelace", "Grace Hopper", "Grace Hopper"],
            "email": ["ada@example.com", "ada@example.com", "grace@example.com", "grace@example.com"],
        }
    )


_CUSTOMER_IDS = [f"CUST-{100000 + row * 7}" for row in range(200)]
_EMAIL_PLAN = PiiReplacementPlan(columns_to_replace=[PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL)])


@pytest.mark.unit
class TestResolveColumns:
    def test_llm_classification_decides_every_auto_column(self, fixture_patient_df: pd.DataFrame) -> None:
        classifier = ScriptedClassifier({"name": EntityType.FULL_NAME, "email": EntityType.EMAIL}, _EMAIL_PLAN)

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), _config(), enhancer=classifier)

        assert classifier.inputs[0].classify == {"patient_id", "event_index", "name", "email"}
        assert resolved.used_llm
        assert resolved.settings["name"].entity_type is EntityType.FULL_NAME
        assert resolved.settings["name"].replace is True
        # The scripted LLM answers only name and email, so patient_id keeps the rule answer: an ID that repeats a little.
        assert resolved.settings["patient_id"].entity_type is EntityType.UNIQUE_IDENTIFIER
        assert resolved.profile["email"].entity_type is EntityType.EMAIL
        assert _targets(replacement_plan(resolved.settings)) == ["patient_id", "name", "email"]
        assert all(
            column.user_set() == frozenset(SETTING_FIELDS) or column.enum_values == "auto"
            for column in resolved.settings.values()
        )

    def test_user_set_entity_types_are_not_classified_again(self, fixture_patient_df: pd.DataFrame) -> None:
        classifier = ScriptedClassifier({"email": EntityType.EMAIL})
        config = _config({"name": {"entity_type": "full_name", "pattern": "{First} {Last}"}})

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config, enhancer=classifier)

        discovery_input = classifier.inputs[0]
        assert discovery_input.classify is not None
        assert "name" not in discovery_input.classify
        # A pattern the user set is never proposed again.
        assert all("name" not in completion.propose_patterns for completion in classifier.completions)
        assert resolved.settings["name"].pattern == "{First} {Last}"

    def test_explicit_null_pattern_is_not_proposed(self, fixture_patient_df: pd.DataFrame) -> None:
        name_plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="name", entity_type=EntityType.FULL_NAME, pattern="{Last}, {First}")
            ]
        )
        classifier = ScriptedClassifier({"name": EntityType.FULL_NAME}, name_plan)
        config = _config({"name": {"pattern": None}})

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config, enhancer=classifier)

        assert resolved.settings["name"].replace is True
        assert all("name" not in completion.propose_patterns for completion in classifier.completions)
        assert resolved.settings["name"].pattern is None

    def test_a_value_type_the_user_set_limits_the_llm_entity_types(self) -> None:
        # Read from a CSV, the INTEGER column could be read as text again for a text-only entity type, unless the
        # user set its value type.
        dataframe, profile = read_columns(pd.DataFrame({"contact": ["5550100000", "5550100001"]}), from_text=True)
        classifier = ScriptedClassifier({})

        resolve_columns(dataframe, profile, _config({"contact": {"value_type": "integer"}}), enhancer=classifier)

        discovery_input = classifier.inputs[0]
        assert discovery_input.fixed_value_types == {"contact"}
        assert EntityType.PHONE_NUMBER not in discovery_input.allowed_entity_types(profile["contact"])
        assert EntityType.PHONE_NUMBER in replace(discovery_input, fixed_value_types=frozenset()).allowed_entity_types(
            profile["contact"]
        )

    def test_every_entity_type_set_starts_no_llm(
        self, fixture_patient_df: pd.DataFrame, fixture_fake_local_servers: list[FakeLocalServer]
    ) -> None:
        config = _config({name: {"entity_type": "other"} for name in fixture_patient_df.columns})

        resolved = resolve_columns(
            fixture_patient_df, _profile(fixture_patient_df), config, mapping_discoverer=FailingClassifier()
        )

        assert not resolved.used_llm
        assert fixture_fake_local_servers == []
        assert replacement_plan(resolved.settings).columns_to_replace == []

    def test_use_llm_false_uses_rules_only(
        self, fixture_patient_df: pd.DataFrame, fixture_fake_local_servers: list[FakeLocalServer]
    ) -> None:
        dataframe = fixture_patient_df.assign(notes=[f"felt fine all week long, day {day}" for day in range(4)])

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(use_llm=False), enhancer=FailingClassifier())

        assert not resolved.used_llm
        assert fixture_fake_local_servers == []
        assert resolved.settings["notes"].entity_type is EntityType.FREE_TEXT
        assert resolved.settings["email"].entity_type is EntityType.EMAIL
        assert resolved.settings["name"].entity_type is EntityType.FULL_NAME
        assert resolved.settings["event_index"].entity_type is EntityType.OTHER
        assert _targets(replacement_plan(resolved.settings)) == ["patient_id", "name", "email", "notes"]

    def test_every_entity_type_set_still_proposes_patterns(self, fixture_patient_df: pd.DataFrame) -> None:
        name_plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="name", entity_type=EntityType.FULL_NAME, pattern="{Last}, {First}")
            ]
        )
        classifier = ScriptedClassifier(plan=name_plan)
        columns = {column: {"entity_type": "other"} for column in fixture_patient_df.columns}
        config = _config({**columns, "name": {"entity_type": "full_name"}})

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config, enhancer=classifier)

        assert not resolved.used_llm
        assert classifier.inputs == []
        assert [completion.propose_patterns for completion in classifier.completions] == [frozenset({"name"})]
        assert resolved.settings["name"].pattern == "{Last}, {First}"

    def test_use_llm_false_proposes_nothing_for_set_entity_types(
        self, fixture_patient_df: pd.DataFrame, fixture_fake_local_servers: list[FakeLocalServer]
    ) -> None:
        config = _config({"name": {"entity_type": "full_name"}}, use_llm=False)

        resolved = resolve_columns(
            fixture_patient_df,
            _profile(fixture_patient_df),
            config,
            enhancer=FailingClassifier(),
            mapping_discoverer=FailingClassifier(),
        )

        assert fixture_fake_local_servers == []
        assert resolved.settings["name"].replace is True
        assert resolved.settings["name"].pattern is None

    def test_kept_columns_are_not_replacement_targets(self, fixture_patient_df: pd.DataFrame) -> None:
        classifier = ScriptedClassifier({"name": EntityType.FULL_NAME, "email": EntityType.EMAIL}, _EMAIL_PLAN)
        config = _config({"name": {"replace": False}})

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config, enhancer=classifier)

        assert resolved.settings["name"].entity_type is EntityType.FULL_NAME
        assert resolved.settings["name"].replace is False
        assert _targets(replacement_plan(resolved.settings)) == ["patient_id", "email"]

    def test_user_depends_on_is_kept(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Alan"], "sex": ["female", "male"]})
        classifier = ScriptedClassifier({"first_name": EntityType.FIRST_NAME, "sex": EntityType.GENDER})
        config = _config({"first_name": {"depends_on": ["sex"]}})

        resolved = resolve_columns(
            dataframe, _profile(dataframe), config, enhancer=classifier, sampler_value_catalog=_GENDER_CATALOG
        )

        assert all("first_name" not in completion.select_dependencies for completion in classifier.completions)
        assert resolved.settings["first_name"].depends_on == ["sex"]
        assert [
            dependency.column_name
            for dependency in replacement_plan(resolved.settings).columns_to_replace[0].depends_on
        ] == ["sex"]

    def test_auto_sampler_values_get_built_ins_and_llm_entries_while_set_ones_are_kept(self) -> None:
        dataframe = pd.DataFrame(
            {"first_name": ["Ada", "Alan", "Sam"], "sex": ["F", "M", "X"], "race": ["Latino", "White", "White"]}
        )
        mapper = RecordingMapper({"sex": {"X": ["female", "male"]}, "race": {"Latino": ["white"]}})
        config = _config(
            {
                "first_name": {"entity_type": "first_name", "depends_on": ["sex", "race"]},
                "sex": {"entity_type": "gender"},
                "race": {"entity_type": "ethnic_background", "sampler_values": {"Latino": ["hispanic"]}},
            },
            replace_pii=ReplacePiiConfig(sampler=PiiSamplerConfig(backend=PiiSamplerBackend.NEMOTRON_PERSONAS)),
        )

        resolved = resolve_columns(
            dataframe,
            _profile(dataframe),
            config,
            enhancer=ScriptedClassifier(),
            mapping_discoverer=mapper,
            sampler_value_catalog={**_GENDER_CATALOG, EntityType.ETHNIC_BACKGROUND: ("hispanic", "white")},
        )

        assert mapper.calls == 1
        assert resolved.settings["sex"].sampler_values == {"F": ["female"], "M": ["male"], "X": ["female", "male"]}
        assert resolved.settings["race"].sampler_values == {"Latino": ["hispanic"]}
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping["race"] == {"Latino": ["hispanic"]}
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping["sex"]["X"] == ["female", "male"]

    def test_replacement_off_skips_value_mapping_and_leaves_sampler_values_auto(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Sam"], "sex": ["F", "X"]})
        config = _config(
            {"first_name": {"entity_type": "first_name", "depends_on": ["sex"]}, "sex": {"entity_type": "gender"}},
            replace_pii=None,
        )

        resolved = resolve_columns(
            dataframe,
            _profile(dataframe),
            config,
            enhancer=ScriptedClassifier(),
            mapping_discoverer=FailingClassifier(),
        )

        assert resolved.replace_pii is None
        assert {name: column.sampler_values for name, column in resolved.settings.items()} == {
            "first_name": "auto",
            "sex": "auto",
        }
        # The user's depends_on is kept as written.
        assert resolved.settings["first_name"].depends_on == ["sex"]
        assert resolved.settings["first_name"].replace is True

    def test_row_counters_keep_the_rule_entity_type(self) -> None:
        dataframe = pd.DataFrame(
            {"Unnamed: 0": [2, 0, 1], "customer_id": [1001, 1002, 1003], "name": ["Ada", "Grace", "Alan"]}
        )
        classifier = ScriptedClassifier(
            {
                "Unnamed: 0": EntityType.UNIQUE_IDENTIFIER,
                "customer_id": EntityType.UNIQUE_IDENTIFIER,
                "name": EntityType.FIRST_NAME,
            }
        )

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=classifier)

        assert resolved.settings["Unnamed: 0"].entity_type is EntityType.OTHER
        assert resolved.settings["Unnamed: 0"].replace is False
        assert _targets(replacement_plan(resolved.settings)) == ["customer_id", "name"]

    def test_rules_give_an_id_column_its_mask(self) -> None:
        dataframe = pd.DataFrame({"customer_id": _CUSTOMER_IDS})

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(use_llm=False))

        assert resolved.settings["customer_id"].pattern == "CUST-10[01]###"
        assert replacement_plan(resolved.settings).columns_to_replace[0].pattern == "CUST-10[01]###"

    def test_a_column_only_the_llm_types_as_an_id_gets_a_mask(self) -> None:
        dataframe = pd.DataFrame({"account": _CUSTOMER_IDS})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="account", entity_type=EntityType.UNIQUE_IDENTIFIER, pattern="CUST-######")
            ]
        )
        classifier = ScriptedClassifier({"account": EntityType.UNIQUE_IDENTIFIER}, plan)

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=classifier)

        assert resolved.settings["account"].pattern == "CUST-10[01]###"

    def test_the_llm_pattern_is_kept_when_no_mask_fits(self) -> None:
        mixed = [f"CUST-{100000 + row}" for row in range(180)] + [f"C-{row}" for row in range(20)]
        dataframe = pd.DataFrame({"customer_id": mixed})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="customer_id", entity_type=EntityType.UNIQUE_IDENTIFIER, pattern="CUST-######"
                )
            ]
        )
        classifier = ScriptedClassifier({"customer_id": EntityType.UNIQUE_IDENTIFIER}, plan)

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=classifier)

        assert resolved.settings["customer_id"].pattern == "CUST-######"

    def test_a_set_entity_type_gets_a_mask_but_a_set_pattern_wins(self) -> None:
        dataframe = pd.DataFrame({"ref": _CUSTOMER_IDS, "code": _CUSTOMER_IDS})
        config = _config(
            {
                "ref": {"entity_type": "unique_identifier"},
                "code": {"entity_type": "unique_identifier", "pattern": "CUST-######"},
            },
            use_llm=False,
        )

        resolved = resolve_columns(dataframe, _profile(dataframe), config)

        assert resolved.settings["ref"].pattern == "CUST-10[01]###"
        assert resolved.settings["code"].pattern == "CUST-######"

    def test_llm_answer_wins_where_it_differs_from_the_rules(self) -> None:
        dataframe = pd.DataFrame(
            {"email": [f"user{row}@example.com" for row in range(6)], "doctor": ["Ada Byron", "Grace Hopper"] * 3}
        )
        classifier = ScriptedClassifier({"email": EntityType.OTHER, "doctor": EntityType.FULL_NAME})

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=classifier)

        rules = classifier.inputs[0].rule_classifications
        assert (rules["email"], rules["doctor"]) == (EntityType.EMAIL, EntityType.OTHER)
        # ``other`` from the LLM wins over the rules' email too.
        assert resolved.settings["email"].entity_type is EntityType.OTHER
        assert resolved.settings["email"].replace is False
        assert resolved.settings["doctor"].entity_type is EntityType.FULL_NAME
        assert _targets(replacement_plan(resolved.settings)) == ["doctor"]

    def test_an_llm_text_entity_type_reads_a_csv_integer_column_as_text(self) -> None:
        phones = [str(5550100000 + row) for row in range(6)]
        dataframe, profile = read_columns(pd.DataFrame({"contact": phones}), from_text=True)
        classifier = ScriptedClassifier({"contact": EntityType.PHONE_NUMBER})

        resolved = resolve_columns(dataframe, profile, _config(), enhancer=classifier)

        assert classifier.inputs[0].profile["contact"].value_type == ValueType.INTEGER
        assert resolved.settings["contact"].value_type == ValueType.TEXT
        assert resolved.df["contact"].tolist() == phones

    def test_an_llm_text_entity_type_on_a_typed_integer_column_is_an_error(self) -> None:
        dataframe = pd.DataFrame({"contact": [5550100000 + row for row in range(6)]})
        classifier = ScriptedClassifier({"contact": EntityType.PHONE_NUMBER})

        with pytest.raises(ParameterError, match="classified as phone_number, which needs value type text"):
            resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=classifier)

    def test_columns_only_other_fits_are_not_sent_to_the_llm(self) -> None:
        # A time of day is never a date of birth, so a column of times can only be other too.
        dataframe, profile = read_columns(
            pd.DataFrame(
                {
                    "name": ["Ada", "Grace", "Alan"],
                    "price": ["1.5", "2.25", "3.0"],
                    "blank": [None, None, None],
                    "birth_time": ["08:30:00", "11:25:00", "23:05:00"],
                }
            ),
            from_text=True,
        )
        classifier = ScriptedClassifier({"name": EntityType.FIRST_NAME, "birth_time": EntityType.DATE_OF_BIRTH})

        resolved = resolve_columns(dataframe, profile, _config(), enhancer=classifier)

        assert profile["birth_time"].is_time_only()
        assert classifier.inputs[0].classify == {"name"}
        assert [column.name for column in classifier.inputs[0].columns_to_classify] == ["name"]
        for name in ("price", "blank", "birth_time"):
            assert resolved.settings[name].entity_type is EntityType.OTHER
        assert resolved.settings["birth_time"].value_type == ValueType.DATETIME

    def test_a_json_column_is_not_sent_to_the_llm_and_stays_other(self) -> None:
        # JSON text has spaces, so without the skip the LLM could call it free_text.
        dataframe, profile = read_columns(
            pd.DataFrame(
                {
                    "name": ["Ada", "Grace", "Alan"],
                    "tags": ['["admin", "staff"]', '["guest"]', '{"role": "staff"}'],
                }
            ),
            from_text=True,
        )
        classifier = ScriptedClassifier({"name": EntityType.FIRST_NAME, "tags": EntityType.FREE_TEXT})

        resolved = resolve_columns(dataframe, profile, _config(), enhancer=classifier)

        assert profile["tags"].holds_json
        assert classifier.inputs[0].classify == {"name"}
        assert resolved.settings["tags"].entity_type is EntityType.OTHER

    def test_a_debug_log_names_who_decided_each_entity_type(self, caplog: pytest.LogCaptureFixture) -> None:
        dataframe = pd.DataFrame(
            {
                "email": [f"user{row}@example.com" for row in range(6)],
                "doctor": ["Ada Byron", "Grace Hopper"] * 3,
                "ward": ["A", "B"] * 3,
            }
        )
        classifier = ScriptedClassifier({"email": EntityType.EMAIL, "doctor": EntityType.FULL_NAME})
        config = _config({"ward": {"entity_type": "other"}})

        with caplog.at_level(logging.DEBUG):
            resolve_columns(dataframe, _profile(dataframe), config, enhancer=classifier)

        sources = {
            record.column: (record.source, getattr(record, "rule_entity_type", None))
            for record in caplog.records
            if hasattr(record, "source") and hasattr(record, "column")
        }
        assert sources == {"email": ("rules", "email"), "doctor": ("llm", "other"), "ward": ("user", None)}

    def test_unmatched_dependency_values_error_names_sampler_values(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Sam"], "sex": ["female", "Q"]})
        config = _config(
            {"first_name": {"entity_type": "first_name", "depends_on": ["sex"]}, "sex": {"entity_type": "gender"}},
            use_llm=False,
        )

        with pytest.raises(ParameterError, match=r"counted by column: 'sex' \(1\)\. Set sampler_values"):
            resolve_columns(dataframe, _profile(dataframe), config, sampler_value_catalog=_GENDER_CATALOG)

    def test_a_set_pattern_below_coverage_warns_and_is_kept(self, caplog: pytest.LogCaptureFixture) -> None:
        dataframe = pd.DataFrame({"phone": [f"555-{row:04d}" for row in range(90)] + ["(555) 000-0000"] * 10})
        config = _config({"phone": {"entity_type": "phone_number", "pattern": "###-####"}}, use_llm=False)

        with caplog.at_level(logging.WARNING):
            resolved = resolve_columns(dataframe, _profile(dataframe), config)

        assert "pattern '###-####' covers only 90.0% of non-null values" in caplog.text
        assert replacement_plan(resolved.settings).columns_to_replace[0].pattern == "###-####"

    @pytest.mark.parametrize(
        ("name", "values", "entity_type"),
        [
            ("zip", [2139 + i for i in range(20)], "zipcode"),
            ("tax_id", [123450000 + i for i in range(20)], "national_id"),
        ],
    )
    def test_a_typed_column_the_rules_give_a_text_entity_type_stops_before_llm_classification(
        self, name: str, values: list[int], entity_type: str, fixture_fake_local_servers: list[FakeLocalServer]
    ) -> None:
        dataframe = pd.DataFrame({name: values})

        with pytest.raises(
            ParameterError, match=rf"{name}: the column was classified as {entity_type}.*stores it as int64"
        ):
            resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=FailingClassifier())

        assert fixture_fake_local_servers == []

    def test_a_typed_column_named_postal_without_zip_codes_is_kept(self) -> None:
        dataframe = pd.DataFrame({"postal_fee": [12] * 20})

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(use_llm=False))

        assert resolved.settings["postal_fee"].entity_type == EntityType.OTHER

    def test_a_csv_phone_column_read_as_integer_is_read_again_as_text(self) -> None:
        phones = [str(5551230000 + i) for i in range(20)]
        dataframe, profile = read_columns(pd.DataFrame({"phone": phones}), from_text=True)
        assert profile["phone"].value_type == ValueType.INTEGER

        resolved = resolve_columns(dataframe, profile, _config(use_llm=False))

        assert resolved.settings["phone"].entity_type == EntityType.PHONE_NUMBER
        assert resolved.settings["phone"].value_type == resolved.profile["phone"].value_type == ValueType.TEXT

    def test_unknown_column_names_are_an_error(self, fixture_patient_df: pd.DataFrame) -> None:
        with pytest.raises(ParameterError, match="not in the data: \\['nmae'\\]"):
            resolve_columns(
                fixture_patient_df, _profile(fixture_patient_df), _config({"nmae": {"replace": False}}, use_llm=False)
            )

    def test_samples_are_a_stable_bounded_set_in_dataframe_order(self) -> None:
        dataframe = pd.DataFrame(
            {
                "patient_id": [index // 2 for index in range(12)],
                "event_index": list(range(12)),
                "name": [f"person-{index}" for index in range(12)],
            }
        )
        shuffled = dataframe.sample(frac=1, random_state=7)
        classifier = ScriptedClassifier()
        config = _config(group_training_examples_by="patient_id", order_training_examples_by="event_index")

        resolve_columns(dataframe, _profile(dataframe), config, enhancer=classifier)
        resolve_columns(shuffled, _profile(shuffled), config, enhancer=classifier)

        first_input, second_input = classifier.inputs
        assert first_input.group_column == "patient_id"
        assert first_input.protected_columns == frozenset({"event_index"})
        first_samples = _column_samples(first_input.dataframe["name"], first_input.profile["name"])
        second_samples = _column_samples(second_input.dataframe["name"], second_input.profile["name"])
        assert len(first_samples) == 8
        assert set(first_samples) == set(second_samples)
        assert first_samples == tuple(value for value in dataframe["name"] if value in set(first_samples))
        assert second_samples == tuple(value for value in shuffled["name"] if value in set(second_samples))


@pytest.mark.unit
class TestResolveColumnsWithLocalServer:
    def test_classification_and_value_mapping_share_one_server(
        self, fixture_fake_local_servers: list[FakeLocalServer], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataframe = pd.DataFrame({"name": ["Ada", "Alan"], "sex": ["Female", "X"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="name",
                    entity_type=EntityType.FIRST_NAME,
                    depends_on=[ConditioningColumn(column_name="sex", entity_type=EntityType.GENDER)],
                )
            ]
        )
        classifier = ScriptedClassifier(
            {"name": EntityType.FIRST_NAME, "sex": EntityType.GENDER}, plan, servers=fixture_fake_local_servers
        )
        seen: dict[str, object] = {}

        def make_enhancer(
            config: ColumnClassificationParameters, settings: InferenceSettings | None = None
        ) -> PlanEnhancer:
            seen["settings"] = settings
            return classifier

        monkeypatch.setattr(_LLM_ENHANCER, make_enhancer)

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(), sampler_value_catalog=_GENDER_CATALOG)

        assert len(fixture_fake_local_servers) == 1
        assert seen["settings"] == fixture_fake_local_servers[0].inference_settings(
            max_workers=ColumnClassificationParameters().max_workers
        )
        assert classifier.running_during == {"classify": True, "map": True}
        assert not fixture_fake_local_servers[0].running
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {"sex": {"X": ["female", "male"]}}

    def test_server_stops_when_classification_fails(
        self,
        fixture_patient_df: pd.DataFrame,
        fixture_fake_local_servers: list[FakeLocalServer],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        class BrokenClassifier(PlanEnhancer):
            def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
                raise RuntimeError("inference failed")

            def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
                raise AssertionError("not reached")

        monkeypatch.setattr(_LLM_ENHANCER, lambda config, settings=None: BrokenClassifier())

        with pytest.raises(RuntimeError, match="inference failed"):
            resolve_columns(fixture_patient_df, _profile(fixture_patient_df), _config())

        assert len(fixture_fake_local_servers) == 1
        assert not fixture_fake_local_servers[0].running

    def test_caller_supplied_classifier_starts_no_server(
        self, fixture_patient_df: pd.DataFrame, fixture_fake_local_servers: list[FakeLocalServer]
    ) -> None:
        resolve_columns(fixture_patient_df, _profile(fixture_patient_df), _config(), enhancer=ScriptedClassifier())

        assert fixture_fake_local_servers == []


_PEOPLE = pd.DataFrame({"name": ["Ada", "Alan"], "sex": ["Female", "Male"], "race": ["Latino", "White"]})


def _name_columns(sex_values: dict[str, list[str]] | None = None, *, with_race: bool = True) -> dict[str, dict]:
    columns: dict[str, dict] = {
        "name": {"entity_type": "first_name", "depends_on": ["sex", "race"] if with_race else ["sex"]},
        "sex": {"entity_type": "gender", **({"sampler_values": sex_values} if sex_values else {})},
    }
    columns["race"] = (
        {"entity_type": "ethnic_background", "sampler_values": {"Latino": ["hispanic"]}}
        if with_race
        else {"entity_type": "other"}
    )
    return columns


@pytest.mark.unit
class TestSamplerFallback:
    def test_missing_persona_data_switches_to_faker(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        fixture_patient_df: pd.DataFrame,
    ) -> None:
        caplog.set_level(logging.WARNING)
        monkeypatch.setenv("NSS_NEMOTRON_PERSONAS_PATH", str(tmp_path))
        config = _config(
            {"email": {"entity_type": "email"}}, replace_pii=ReplacePiiConfig(), use_llm=False, locale="fr_FR"
        )

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config)

        assert resolved.replace_pii is not None
        assert resolved.replace_pii.sampler.backend is PiiSamplerBackend.FAKER
        # Recorded as set, so the saved configuration names Faker and a rerun does not switch again.
        assert "sampler" in resolved.replace_pii.model_fields_set
        assert "no Nemotron-Personas data for locale 'fr_FR'" in caplog.text

    def test_present_persona_data_keeps_the_default_sampler(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixture_patient_df: pd.DataFrame
    ) -> None:
        (tmp_path / "datasets").mkdir()
        (tmp_path / "datasets" / "fr_FR.parquet").touch()
        monkeypatch.setenv("NSS_NEMOTRON_PERSONAS_PATH", str(tmp_path))
        config = _config(
            {"email": {"entity_type": "email"}}, replace_pii=ReplacePiiConfig(), use_llm=False, locale="fr_FR"
        )

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config)

        assert resolved.replace_pii is not None
        assert resolved.replace_pii.sampler.backend is PiiSamplerBackend.NEMOTRON_PERSONAS

    def test_a_set_sampler_is_kept_when_persona_data_is_missing(
        self, tmp_path: Path, fixture_patient_df: pd.DataFrame
    ) -> None:
        sampler = PiiSamplerConfig(nemotron_personas_path=str(tmp_path))
        config = _config(
            {"email": {"entity_type": "email"}}, replace_pii=ReplacePiiConfig(sampler=sampler), use_llm=False
        )

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config)

        assert resolved.replace_pii is not None
        assert resolved.replace_pii.sampler == sampler

    def test_mapping_ethnicity_does_not_switch_to_faker(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NSS_NEMOTRON_PERSONAS_PATH", str(tmp_path))
        config = _config(_name_columns(), replace_pii=ReplacePiiConfig(), use_llm=False)

        with pytest.raises(ParameterError, match="maps ethnicity values for 'race', which need Nemotron-Personas"):
            resolve_columns(_PEOPLE, _profile(_PEOPLE), config)

    def test_a_seed_is_drawn_when_unset(self, fixture_patient_df: pd.DataFrame) -> None:
        config = _config({"email": {"entity_type": "email"}}, use_llm=False)

        resolved = resolve_columns(fixture_patient_df, _profile(fixture_patient_df), config)

        assert resolved.replace_pii is not None
        assert resolved.replace_pii.seed is not None


@pytest.mark.unit
class TestMappingMatchesTheSampler:
    def test_every_mismatch_is_reported_with_the_sampler(self) -> None:
        config = _config(_name_columns({"Female": ["femme"]}), use_llm=False)

        with pytest.raises(ParameterError) as excinfo:
            resolve_columns(_PEOPLE, _profile(_PEOPLE), config)

        message = str(excinfo.value)
        assert "don't match the faker (locale en_US) sampler" in message
        assert "column 'sex' maps to femme, which this sampler does not accept (it accepts female, male)" in message
        assert "column 'race' maps ethnic_background values, which this sampler does not have" in message

    def test_the_error_says_when_faker_replaced_missing_persona_data(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NSS_NEMOTRON_PERSONAS_PATH", str(tmp_path))
        config = _config(
            _name_columns({"Female": ["femme"]}, with_race=False), replace_pii=ReplacePiiConfig(), use_llm=False
        )

        with pytest.raises(ParameterError, match="used because no Nemotron-Personas data was found"):
            resolve_columns(_PEOPLE, _profile(_PEOPLE), config)


class TestIntegerCodes:
    """With PII replacement on, an INTEGER gender or ethnic_background column needs the sampler_values the user set."""

    @pytest.mark.parametrize(
        ("columns", "use_llm", "classifier"),
        [
            pytest.param({"sex": {"entity_type": "gender"}}, False, None, id="user"),
            pytest.param({}, False, None, id="rules"),
            pytest.param({}, True, ScriptedClassifier({"sex": EntityType.ETHNIC_BACKGROUND}), id="llm"),
        ],
    )
    def test_auto_sampler_values_fail_whichever_source_set_the_entity_type(
        self, columns: dict[str, dict[str, object]], use_llm: bool, classifier: PlanEnhancer | None
    ) -> None:
        # No column depends on sex: the check doesn't need a dependency.
        dataframe = pd.DataFrame(
            {"email": ["ada@example.com", "alan@example.com", "sam@example.com"], "sex": [0, 1, 0]}
        )
        config = _config(columns, use_llm=use_llm)

        with pytest.raises(ParameterError, match=r"'sex' hold integer codes.*Set sampler_values"):
            resolve_columns(
                dataframe,
                _profile(dataframe),
                config,
                enhancer=classifier,
                mapping_discoverer=FailingClassifier(),
                sampler_value_catalog=_GENDER_CATALOG,
            )

    def test_fails_before_the_llm_is_asked_for_a_mapping(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Alan", "Sam"], "sex": [0, 1, 0]})
        config = _config(
            {"first_name": {"entity_type": "first_name", "depends_on": ["sex"]}, "sex": {"entity_type": "gender"}}
        )

        # FailingClassifier raises AssertionError if the mapping is asked for, so a ParameterError shows it wasn't.
        with pytest.raises(ParameterError, match="integer codes"):
            resolve_columns(
                dataframe,
                _profile(dataframe),
                config,
                mapping_discoverer=FailingClassifier(),
                sampler_value_catalog=_GENDER_CATALOG,
            )

    def test_set_sampler_values_map_the_codes(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Alan", "Sam"], "sex": [1, 0, 1]})
        config = _config(
            {
                "first_name": {"entity_type": "first_name", "depends_on": ["sex"]},
                "sex": {"entity_type": "gender", "sampler_values": {"0": ["male"], "1": ["female"]}},
            },
            use_llm=False,
        )

        resolved = resolve_columns(
            dataframe,
            _profile(dataframe),
            config,
            mapping_discoverer=FailingClassifier(),
            sampler_value_catalog=_GENDER_CATALOG,
        )

        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping["sex"] == {
            "0": ["male"],
            "1": ["female"],
        }

    def test_replacement_off_skips_the_check(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada", "Alan", "Sam"], "sex": [0, 1, 0]})
        config = _config({"sex": {"entity_type": "gender"}}, replace_pii=None, use_llm=False)

        resolved = resolve_columns(dataframe, _profile(dataframe), config)

        assert resolved.settings["sex"].sampler_values == "auto"


class TestReplaceWhenPersonal:
    """For an ID or free-text column whose replace is auto, LLM classification decides whether it may hold PII."""

    @staticmethod
    def _dataframe() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "patient_id": ["P1", "P2", "P3"],
                "receipt_number": ["R1", "R2", "R3"],
                "notes": ["Ada called about her visit", "Grace asked for a refill", "Alan missed his appointment"],
                "description": ["A soft cotton shirt", "A blue wool hat for winter", "A pair of red running shoes"],
            }
        )

    def test_the_llm_answer_is_replace_unless_the_user_set_it(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.DEBUG)
        dataframe = self._dataframe()
        classifier = ScriptedClassifier(
            {
                "patient_id": EntityType.UNIQUE_IDENTIFIER,
                "receipt_number": EntityType.UNIQUE_IDENTIFIER,
                "notes": EntityType.FREE_TEXT,
                "description": EntityType.FREE_TEXT,
            },
            replace={"patient_id": True, "receipt_number": False, "notes": True, "description": False},
        )
        config = _config({"description": {"replace": True}})

        resolved = resolve_columns(dataframe, _profile(dataframe), config, enhancer=classifier)

        assert {name: column.replace for name, column in resolved.settings.items()} == {
            "patient_id": True,
            "receipt_number": False,
            "notes": True,
            "description": True,
        }
        assert sorted(_targets(replacement_plan(resolved.settings))) == ["description", "notes", "patient_id"]
        kept_logs = [record for record in caplog.records if "hold no personal information" in record.getMessage()]
        assert [getattr(record, "columns", None) for record in kept_logs] == [["receipt_number"]]
        llm_replace = {
            getattr(record, "column", None): getattr(record, "llm_replace", None)
            for record in caplog.records
            if hasattr(record, "llm_replace")
        }
        assert llm_replace == {"patient_id": True, "receipt_number": False, "notes": True, "description": False}

    def test_an_answer_for_a_column_that_ends_up_other_is_ignored(self) -> None:
        # A row counter isn't sent to the LLM, so it keeps the rules' answer and gets no replace answer.
        dataframe = pd.DataFrame({"Unnamed: 0": [2, 0, 1], "name": ["Ada", "Grace", "Alan"]})
        classifier = ScriptedClassifier({"Unnamed: 0": EntityType.UNIQUE_IDENTIFIER}, replace={"Unnamed: 0": True})

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(), enhancer=classifier)

        assert resolved.settings["Unnamed: 0"].entity_type == EntityType.OTHER
        assert resolved.settings["Unnamed: 0"].replace is False

    def test_without_the_llm_id_and_free_text_columns_are_replaced(self) -> None:
        dataframe = self._dataframe()

        resolved = resolve_columns(dataframe, _profile(dataframe), _config(use_llm=False))

        assert resolved.settings["receipt_number"].entity_type == EntityType.UNIQUE_IDENTIFIER
        assert resolved.settings["receipt_number"].replace is True
