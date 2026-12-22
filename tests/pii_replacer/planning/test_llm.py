# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from threading import Lock

import httpx
import pandas as pd
import pytest
from pydantic import BaseModel, ValidationError

from nemo_safe_synthesizer.config.column_classification import ColumnClassificationParameters
from nemo_safe_synthesizer.config.columns import ValueType
from nemo_safe_synthesizer.config.data import DataParameters
from nemo_safe_synthesizer.config.inference_environment import InferenceEnvironment
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.replace_pii import (
    ENTITY_BY_TYPE,
    ConditioningColumn,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
    is_columns_to_replace_type,
)
from nemo_safe_synthesizer.data_processing.column_settings import Classification, replacement_plan
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, read_columns
from nemo_safe_synthesizer.errors import GenerationError, ParameterError
from nemo_safe_synthesizer.pii_replacer.llm_client import TransientInferenceError, resolve_inference_settings
from nemo_safe_synthesizer.pii_replacer.planning import (
    LLMPlanEnhancer,
    PlanCompletion,
    PlanDiscoveryInput,
    PlanEnhancer,
    resolve_columns,
)
from nemo_safe_synthesizer.pii_replacer.planning import llm as llm_module
from nemo_safe_synthesizer.pii_replacer.planning.llm import (
    MAX_BATCH_BYTES,
    MAX_BATCH_ENTRIES,
    RETRY_BASE_DELAY_SECONDS,
    RETRY_MAX_DELAY_SECONDS,
    _aligned_samples,
    _bounded_batches,
    _column_batches,
    _column_payload,
    _exclusive_dependency_rule,
    _json_bytes,
    _submitted_names,
)
from nemo_safe_synthesizer.pii_replacer.planning.validation import get_protected_columns, validate_plan


@dataclass(frozen=True)
class ClassificationScript:
    """One scripted classification reply, plus the patterns to answer that batch's patterns request with."""

    response: str
    patterns: Mapping[str, str] = field(default_factory=dict)
    pattern_responses: Sequence[str | Exception] = ()
    """Raw patterns replies used before ``patterns``, to script invalid replies or failures."""


class ScriptedTransport:
    """Answer requests in script order.

    A patterns request follows each classification request that has a column whose type takes a pattern. It is
    answered from the classification scripts already used, so a script stays one entry per classification reply,
    and it is recorded in ``pattern_calls`` rather than ``calls``.
    """

    def __init__(self, responses: Sequence[str | Exception | ClassificationScript]) -> None:
        self._responses = list(responses)
        self._lock = Lock()
        self._patterns: dict[str, str] = {}
        self._pattern_responses: list[str | Exception] = []
        self.calls: list[tuple[list[dict[str, str]], type[BaseModel]]] = []
        self.pattern_calls: list[list[dict[str, str]]] = []

    def complete(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        response_model: type[BaseModel],
    ) -> str:
        with self._lock:
            if response_model is llm_module._PatternResponse:
                return self._answer_patterns(messages)
            self.calls.append(([dict(message) for message in messages], response_model))
            response = self._responses.pop(0)
            if isinstance(response, ClassificationScript):
                self._patterns.update(response.patterns)
                self._pattern_responses.extend(response.pattern_responses)
                response = response.response
        if isinstance(response, Exception):
            raise response
        return response

    def _answer_patterns(self, messages: Sequence[Mapping[str, str]]) -> str:
        self.pattern_calls.append([dict(message) for message in messages])
        if self._pattern_responses:
            response = self._pattern_responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response
        columns = [str(column["column_name"]) for column in json.loads(messages[1]["content"])["columns"]]
        return json.dumps(
            {"patterns": [{"column_name": column, "pattern": self._patterns.get(column)} for column in columns]}
        )


class FixedEnhancer(PlanEnhancer):
    """Return one plan, whatever the input, without an LLM; its targets and dependencies give the entity types."""

    def __init__(self, plan: PiiReplacementPlan) -> None:
        self.plan = plan

    def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
        found: dict[str, EntityType] = {}
        for spec in self.plan.columns_to_replace:
            found.setdefault(spec.column_name, spec.entity_type)
            for dependency in spec.depends_on:
                found.setdefault(dependency.column_name, dependency.entity_type)
        return Classification(entity_types=found)

    def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
        return self.plan


def resolve_plan(
    dataframe: pd.DataFrame,
    data_config: DataParameters,
    *,
    enhancer: PlanEnhancer,
    replacing: bool = True,
) -> PiiReplacementPlan:
    """Classify every column with ``enhancer``, complete the plan built from the answers, and check it, as resolution does.

    Every replaced TEXT column whose entity type takes a pattern gets one proposed, and, with ``replacing``,
    every replaced column gets its dependencies selected.
    """
    protected = get_protected_columns(data_config)
    profile = _profile(dataframe)
    answers = enhancer.classify(
        PlanDiscoveryInput(
            dataframe=dataframe,
            profile=profile,
            group_column=data_config.group_training_examples_by,
            protected_columns=protected,
            classify=frozenset(column.name for column in profile.columns),
        )
    )
    entity_types = {column.name: answers.entity_types.get(column.name, EntityType.OTHER) for column in profile.columns}
    profile = profile.model_copy(
        update={
            "columns": [
                column.model_copy(update={"entity_type": entity_types[column.name]}) for column in profile.columns
            ]
        }
    )
    # An ID or free-text column whose values the LLM found hold no personal information is kept, as column
    # settings decide.
    kept = {name for name, value in answers.replace.items() if not value}
    plan = PiiReplacementPlan(
        columns_to_replace=[
            PiiColumnPlan(column_name=name, entity_type=entity_type)
            for name, entity_type in entity_types.items()
            if is_columns_to_replace_type(entity_type) and name not in protected | kept
        ]
    )
    targets = [spec.column_name for spec in plan.columns_to_replace]
    propose = frozenset(
        name
        for name in targets
        if profile[name].value_type == ValueType.TEXT and ENTITY_BY_TYPE[entity_types[name]].pattern_syntax is not None
    )
    if targets:
        plan = enhancer.complete_plan(
            PlanCompletion(
                dataframe=dataframe,
                plan=plan,
                profile=profile,
                propose_patterns=propose,
                select_dependencies=frozenset(targets) if replacing else frozenset(),
            )
        )
    validate_plan(dataframe, plan, data_config=data_config, check_patterns=set())
    return plan


def _profile(dataframe: pd.DataFrame) -> DatasetProfile:
    return read_columns(dataframe, from_text=False)[1]


def _local_config(*, max_workers: int = 8) -> ColumnClassificationParameters:
    return ColumnClassificationParameters(model_id="local-model", max_workers=max_workers)


def _classifications(
    entities: Mapping[str, str],
    *,
    patterns: Mapping[str, str] | None = None,
    pattern_responses: Sequence[str | Exception] = (),
    replace: Mapping[str, bool] | None = None,
) -> ClassificationScript:
    """Script a classification reply and the patterns its batch's patterns request returns.

    ``replace`` gives the model's answer for the columns it names; the others answer without the key.
    """
    replace = replace or {}
    response = json.dumps(
        {
            "classifications": [
                {
                    "column_name": column,
                    "entity_type": entity_type,
                    **({"replace": replace[column]} if column in replace else {}),
                }
                for column, entity_type in entities.items()
            ]
        }
    )
    return ClassificationScript(response, dict(patterns or {}), tuple(pattern_responses))


def _dependency_selection(choices: Mapping[str, Mapping[str, str | None]] | None = None) -> str:
    """Return a dependency answer: target column -> source entity type -> source column or null."""
    return json.dumps(dict(choices or {}))


def _dependency_mappings(*mappings: tuple[str, str, list[str]]) -> str:
    return json.dumps(
        {
            "mappings": [
                {
                    "column_name": column_name,
                    "source_value": source_value,
                    "sampler_values": sampler_values,
                }
                for column_name, source_value, sampler_values in mappings
            ]
        }
    )


def _enhancer(
    responses: Sequence[str | Exception | ClassificationScript],
    *,
    max_workers: int = 8,
    sleeps: list[float] | None = None,
) -> tuple[LLMPlanEnhancer, ScriptedTransport]:
    transport = ScriptedTransport(responses)
    recorded_sleeps = sleeps if sleeps is not None else []
    enhancer = LLMPlanEnhancer(
        _local_config(max_workers=max_workers),
        transport=transport,
        settings=resolve_inference_settings(
            _local_config(max_workers=max_workers), environ={"NSS_INFERENCE_ENDPOINT": "http://localhost:8000/v1"}
        ),
        sleep=recorded_sleeps.append,
    )
    return enhancer, transport


@pytest.mark.unit
class TestClassificationBatching:
    def test_batches_obey_count_and_byte_limits(self) -> None:
        dataframe = pd.DataFrame({f"column_{index}": [f"{index}-" + "x" * 128] for index in range(100)})
        captured: list[PlanDiscoveryInput] = []

        class CapturingClassifier(PlanEnhancer):
            def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
                captured.append(discovery_input)
                return Classification()

            def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
                return completion.plan

        resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=CapturingClassifier(),
        )
        batches = _column_batches([_column_payload(captured[0], column) for column in captured[0].columns_to_classify])

        assert len(batches) > 1
        assert len(batches[0]) == MAX_BATCH_ENTRIES
        assert all(len(batch) <= MAX_BATCH_ENTRIES for batch in batches)
        assert all(_json_bytes(batch) <= MAX_BATCH_BYTES for batch in batches)


@pytest.mark.unit
class TestDependencyBatching:
    def test_dependency_targets_are_batched_and_merged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Classification and dependency selection share the batch size, so both are split here.
        monkeypatch.setattr(llm_module, "MAX_BATCH_ENTRIES", 2)
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada"],
                "gender": ["F"],
                "spouse_first_name": ["William"],
                "spouse_gender": ["M"],
                "child_first_name": ["Byron"],
                "child_gender": ["M"],
            }
        )
        # One worker keeps batch order deterministic for the scripted responses.
        enhancer, transport = _enhancer(
            [
                _classifications({"first_name": "first_name", "gender": "gender"}),
                _classifications({"spouse_first_name": "first_name", "spouse_gender": "gender"}),
                _classifications({"child_first_name": "first_name", "child_gender": "gender"}),
                _dependency_selection(
                    {"first_name": {"gender": "gender"}, "spouse_first_name": {"gender": "spouse_gender"}}
                ),
                _dependency_selection({"child_first_name": {"gender": "child_gender"}}),
            ],
            max_workers=1,
        )

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        depends_on = {
            spec.column_name: [item.column_name for item in spec.depends_on] for spec in plan.columns_to_replace
        }
        assert depends_on == {
            "first_name": ["gender"],
            "spouse_first_name": ["spouse_gender"],
            "child_first_name": ["child_gender"],
        }
        dependency_targets = [
            [target["target_column"] for target in json.loads(messages[1]["content"])["dependency_targets"]]
            for messages, _ in transport.calls[3:]
        ]
        assert dependency_targets == [["first_name", "spouse_first_name"], ["child_first_name"]]

    def test_oversized_dependency_target_is_rejected(self) -> None:
        with pytest.raises(ParameterError, match="Dependency options for 'email' exceeds the 48 KiB"):
            _bounded_batches(
                [{"target_column": "email", "source_options": "x" * MAX_BATCH_BYTES}],
                kind="Dependency options",
                name_key="target_column",
                max_entries=MAX_BATCH_ENTRIES,
            )


class TestAlignedSamples:
    def test_repeated_value_is_read_from_a_row_with_its_sources(self) -> None:
        # One patient's first event has no provider yet; a later event does.
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Ada", "Grace"],
                "provider_name": [None, "Dr. Rosa Fernandez", "Dr. Ken Ito"],
            }
        )

        samples = _aligned_samples(dataframe, ["first_name", "provider_name"])

        assert samples == [
            {"first_name": "Ada", "provider_name": "Dr. Rosa Fernandez"},
            {"first_name": "Grace", "provider_name": "Dr. Ken Ito"},
        ]

    def test_shown_values_do_not_depend_on_row_order(self) -> None:
        dataframe = pd.DataFrame({"first_name": [f"name{i}" for i in range(10)], "gender": ["F", "M"] * 5})

        forward = _aligned_samples(dataframe, ["first_name", "gender"])
        backward = _aligned_samples(dataframe.iloc[::-1].reset_index(drop=True), ["first_name", "gender"])

        assert sorted(forward, key=str) == sorted(backward, key=str)


@pytest.mark.unit
class TestExclusiveDependencyRule:
    def test_states_only_families_a_target_could_break(self) -> None:
        targets = [
            {"source_options": {"first_name": {"columns": ["fn"]}, "full_name": {"columns": ["name"]}}},
            {"source_options": {"gender": {"columns": ["sex"]}}},
        ]

        rule = _exclusive_dependency_rule(targets)

        assert "first_name, last_name or middle_name together with full_name." in rule
        assert "ethnic_background or gender" not in rule

    def test_is_omitted_when_no_target_could_break_a_family(self) -> None:
        # Each type appears in some family, but no single target is offered two groups of one family.
        targets = [
            {"source_options": {"full_name": {"columns": ["name"]}}},
            {"source_options": {"gender": {"columns": ["sex"]}, "first_name": {"columns": ["fn"]}}},
        ]

        assert _exclusive_dependency_rule(targets) == ""


@pytest.mark.unit
class TestLLMPlanEnhancer:
    def test_third_pass_maps_only_non_identity_dependency_values(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Grace"],
                "sex": ["Female", "Non-binary"],
                "race": ["White", "Asian"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {
                        "first_name": "first_name",
                        "sex": "gender",
                        "race": "ethnic_background",
                    }
                ),
                _dependency_selection({"first_name": {"gender": "sex", "ethnic_background": "race"}}),
                _dependency_mappings(
                    ("sex", "Non-binary", ["female", "male"]),
                    ("race", "Asian", ["east asian", "south asian"]),
                ),
            ]
        )

        resolved = resolve_columns(
            dataframe,
            _profile(dataframe),
            SafeSynthesizerParameters(),
            enhancer=enhancer,
            mapping_discoverer=enhancer,
            sampler_value_catalog={
                EntityType.GENDER: ("female", "male"),
                EntityType.ETHNIC_BACKGROUND: ("east asian", "south asian", "white"),
            },
        )

        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping == {
            "sex": {"Non-binary": ["female", "male"]},
            "race": {"Asian": ["east asian", "south asian"]},
        }
        assert resolved.settings["sex"].sampler_values == {"Non-binary": ["female", "male"]}
        assert len(transport.calls) == 3
        mapping_payload = json.loads(transport.calls[2][0][1]["content"])
        assert mapping_payload == [
            {
                "column_name": "sex",
                "dataset_values": ["Non-binary"],
                "entity_type": "gender",
                "sampler_values": ["female", "male"],
            },
            {
                "column_name": "race",
                "dataset_values": ["Asian"],
                "entity_type": "ethnic_background",
                "sampler_values": ["east asian", "south asian", "white"],
            },
        ]

    def test_mapping_column_names_differing_only_in_surrounding_spaces_match(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], " sex": ["Woman"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="first_name",
                    entity_type=EntityType.FIRST_NAME,
                    depends_on=[ConditioningColumn(column_name=" sex", entity_type=EntityType.GENDER)],
                )
            ]
        )
        enhancer, transport = _enhancer([_dependency_mappings(("sex", "Woman", ["female"]))])

        mappings = enhancer.discover_data_to_sampler_value_mapping(
            dataframe, plan, {EntityType.GENDER: ("female", "male")}
        )

        assert mappings == {" sex": {"Woman": ["female"]}}
        assert len(transport.calls) == 1

    def test_mapping_discovery_retries_empty_target_lists(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["Woman"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="first_name",
                    entity_type=EntityType.FIRST_NAME,
                    depends_on=[ConditioningColumn(column_name="sex", entity_type=EntityType.GENDER)],
                )
            ]
        )
        enhancer, transport = _enhancer(
            [
                _dependency_mappings(("sex", "Woman", [])),
                _dependency_mappings(("sex", "Woman", ["female"])),
            ]
        )

        mappings = enhancer.discover_data_to_sampler_value_mapping(
            dataframe,
            plan,
            {EntityType.GENDER: ("female", "male")},
        )

        assert mappings == {"sex": {"Woman": ["female"]}}
        assert len(transport.calls) == 2
        assert "previous structured response was invalid" in transport.calls[1][0][-1]["content"]

    def test_two_pass_enhancement_classifies_then_selects_candidate_ids(self) -> None:
        dataframe = pd.DataFrame(
            {
                "company": ["Analytical Engines", "US Navy"],
                "email": ["ada@example.com", "grace@example.com"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications({"company": "organization", "email": "email"}),
                _dependency_selection(),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert [spec.column_name for spec in plan.columns_to_replace] == ["email"]
        assert len(transport.calls) == 2

        classification_messages, classification_model = transport.calls[0]
        classification_payload = json.loads(classification_messages[1]["content"])
        assert classification_payload["discovery_context"] == {"group_column": None}
        assert '"classifications":[{"column_name":' in classification_messages[0]["content"]
        assert set(classification_payload["columns"][0]) == {
            "column_name",
            "value_type",
            "non_null_count",
            "null_count",
            "unique_count",
            "singleton_count",
            "mean_spaces",
            "samples",
        }
        assert set(classification_payload) == {"discovery_context", "entity_catalog", "columns"}
        assert "heuristic" not in classification_messages[0]["content"]
        assert "disposition" not in json.dumps(classification_model.model_json_schema())

        dependency_messages, dependency_model = transport.calls[1]
        dependency_payload = json.loads(dependency_messages[1]["content"])
        assert dependency_payload == {
            "dependency_targets": [
                {
                    "target_column": "email",
                    "target_entity_type": "email",
                    "target_pattern": None,
                    "target_pattern_syntax": None,
                    "source_options": {"organization": {"columns": ["company"]}},
                    # Each sample row puts the target beside its sources, read from one row of the table.
                    "aligned_samples": [
                        {"email": "ada@example.com", "company": "Analytical Engines"},
                        {"email": "grace@example.com", "company": "US Navy"},
                    ],
                }
            ],
            "pattern_grammars": {},
        }
        # The only source type is organization, so no exclusivity family applies.
        assert "must not be combined" not in dependency_messages[0]["content"]
        assert "Null is a normal answer" in dependency_messages[0]["content"]
        assert "describes the same person or record as the target" in dependency_messages[0]["content"]
        assert "Return a JSON object with one key per target column" in dependency_messages[0]["content"]
        dependency_schema = dependency_model.model_json_schema()
        assert set(dependency_schema["properties"]) == {"email"}
        [email_choices] = dependency_schema["$defs"].values()
        allowed = email_choices["properties"]["organization"]["anyOf"][0]
        assert allowed.get("enum", [allowed.get("const")]) == ["company"]

    def test_dependency_prompt_prefers_linking_the_same_record(self) -> None:
        dataframe = pd.DataFrame(
            {
                "company": ["Analytical Engines", "US Navy"],
                "email": ["ada@example.com", "grace@example.com"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications({"company": "organization", "email": "email"}),
                _dependency_selection(),
            ]
        )

        resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        dependency_messages, _ = transport.calls[1]
        dependency_payload = json.loads(dependency_messages[1]["content"])
        [target] = dependency_payload["dependency_targets"]
        assert target["source_options"] == {"organization": {"columns": ["company"]}}
        assert "heuristic" not in dependency_messages[0]["content"]
        assert (
            "Choose null when no column of that type describes the same person or record"
            in dependency_messages[0]["content"]
        )

    def test_each_column_shows_its_profile_and_the_rules_answer(self) -> None:
        # Dates are shown as the input wrote them. Both columns were parsed from text, so they can be read as
        # text again and every entity type fits them: neither lists allowed_entity_types.
        dataframe, profile = read_columns(
            pd.DataFrame({"dob": ["01/15/1980", "02/20/1975"], "customer_id": ["1001", "1002"]}), from_text=True
        )
        rules = {
            "dob": EntityType.DATE_OF_BIRTH,
            "customer_id": EntityType.UNIQUE_IDENTIFIER,
        }
        enhancer, transport = _enhancer(
            [_classifications({"dob": "date_of_birth", "customer_id": "unique_identifier"})]
        )

        classified = enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=profile,
                group_column=None,
                protected_columns=frozenset(),
                rule_classifications=rules,
                classify=frozenset(map(str, dataframe.columns)),
            )
        )

        payload = json.loads(transport.calls[0][0][1]["content"])
        counts = {"non_null_count": 2, "null_count": 0, "unique_count": 2, "singleton_count": 2}
        assert payload["columns"] == [
            {
                "column_name": "dob",
                "value_type": "datetime",
                "pattern": "%m/%d/%Y",
                **counts,
                "rule_entity_type": "date_of_birth",
                "samples": ["01/15/1980", "02/20/1975"],
            },
            {
                "column_name": "customer_id",
                "value_type": "integer",
                **counts,
                "rule_entity_type": "unique_identifier",
                "samples": ["1001", "1002"],
            },
        ]
        assert classified.entity_types == {
            "dob": EntityType.DATE_OF_BIRTH,
            "customer_id": EntityType.UNIQUE_IDENTIFIER,
        }

    def test_only_the_columns_to_classify_are_sent(self) -> None:
        dataframe, profile = read_columns(
            pd.DataFrame({"name": ["Ada Byron", "Grace Hopper"], "weight": ["50.5", "60.25"]}), from_text=True
        )
        rules = {name: EntityType.OTHER for name in ("name", "weight")}
        enhancer, transport = _enhancer([_classifications({"name": "full_name"})])

        classified = enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=profile,
                group_column=None,
                protected_columns=frozenset(),
                rule_classifications=rules,
                classify=frozenset({"name"}),
            )
        )

        assert [column["column_name"] for column in json.loads(transport.calls[0][0][1]["content"])["columns"]] == [
            "name"
        ]
        assert classified.entity_types == {"name": EntityType.FULL_NAME}

    def test_replace_answers_are_kept_for_id_and_free_text_columns(self) -> None:
        dataframe, profile = read_columns(
            pd.DataFrame(
                {
                    "patient_id": ["P1", "P2"],
                    "receipt_number": ["R1", "R2"],
                    "notes": ["Ada called about her visit", "Grace asked for a refill today"],
                    "description": ["A soft cotton shirt with long sleeves", "A blue wool hat for cold days"],
                    "user_email": ["ada@example.com", "grace@example.com"],
                }
            ),
            from_text=True,
        )
        names = list(dataframe.columns)
        rules = {name: EntityType.OTHER for name in names}
        enhancer, _ = _enhancer(
            [
                _classifications(
                    {
                        "patient_id": "unique_identifier",
                        "receipt_number": "unique_identifier",
                        "notes": "free_text",
                        "description": "free_text",
                        "user_email": "email",
                    },
                    replace={
                        "patient_id": True,
                        "receipt_number": False,
                        "notes": True,
                        "description": False,
                        "user_email": False,
                    },
                )
            ]
        )

        classified = enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=profile,
                group_column=None,
                protected_columns=frozenset(),
                rule_classifications=rules,
                classify=frozenset(names),
            )
        )

        # An answer for another entity type, such as the email's, is ignored.
        assert classified.replace == {"patient_id": True, "receipt_number": False, "notes": True, "description": False}

    def test_types_and_patterns_are_separate_requests(self) -> None:
        dataframe = pd.DataFrame(
            {
                "phone": ["A7-a8"],
                "email": ["ada1@example.com"],
                "ssn": ["123-45-6789"],
                "visits": [3],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {"phone": "phone_number", "email": "email", "ssn": "national_id", "visits": "other"},
                    patterns={"phone": "&#-%#"},
                )
            ]
        )

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert {spec.column_name: spec.pattern for spec in plan.columns_to_replace} == {
            "phone": "&#-%#",
            "email": None,
            "ssn": None,
        }
        type_messages, type_model = transport.calls[0]
        assert (
            "for IDs and free text, whether its values may contain personal information" in type_messages[0]["content"]
        )
        # The classification request asks for no patterns; that is the patterns request's job.
        assert set(type_model.model_json_schema()["$defs"]["_ProposedClassification"]["properties"]) == {
            "column_name",
            "entity_type",
            "replace",
        }
        type_payload = json.loads(type_messages[1]["content"])
        assert all(set(entity) == {"entity_type", "description"} for entity in type_payload["entity_catalog"])
        assert all(entity["description"] for entity in type_payload["entity_catalog"])

        # Only classified columns whose entity type has a pattern syntax are asked for a pattern.
        [pattern_messages] = transport.pattern_calls
        assert "do not require name columns in the table" in pattern_messages[0]["content"]
        assert "Names follow a layout when they share letter case and arrangement" in pattern_messages[0]["content"]
        pattern_payload = json.loads(pattern_messages[1]["content"])
        assert [
            (column["column_name"], column["entity_type"], column["pattern_syntax"])
            for column in pattern_payload["columns"]
        ] == [("phone", "phone_number", "character_mask"), ("email", "email", "name_parts")]
        assert pattern_payload["columns"][0]["samples"] == ["A7-a8"]
        grammars = pattern_payload["pattern_grammars"]
        assert set(grammars) == {"character_mask", "name_parts"}
        assert grammars["character_mask"]["tokens"]["&"] == "digit or uppercase letter"
        assert grammars["character_mask"]["tokens"]["%"] == "digit or lowercase letter"
        assert "In email patterns, # emits one digit." in grammars["name_parts"]["rules"]

    def test_dependency_candidates_include_proposed_target_pattern(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Grace"],
                "email": ["ada@example.com", "grace@example.com"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {"first_name": "first_name", "email": "email"},
                    patterns={"email": "{first}@{domain}"},
                ),
                _dependency_selection(),
            ]
        )

        resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        dependency_payload = json.loads(transport.calls[1][0][1]["content"])
        [target] = dependency_payload["dependency_targets"]
        assert target["target_column"] == "email"
        assert target["source_options"] == {"first_name": {"columns": ["first_name"]}}
        assert target["target_pattern"] == "{first}@{domain}"
        assert target["target_pattern_syntax"] == "name_parts"
        assert set(dependency_payload["pattern_grammars"]) == {"name_parts"}
        assert "{first}" in dependency_payload["pattern_grammars"]["name_parts"]["placeholders"]

    def test_code_excludes_identify_only_and_ordering_but_not_group_classifications(self) -> None:
        dataframe = pd.DataFrame(
            {
                "patient_id": [1, 2],
                "event_index": [0, 0],
                "first_name": ["Ada", "Grace"],
                "sex": ["F", "F"],
                "weight": [50, 60],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {
                        "patient_id": "unique_identifier",
                        "event_index": "unique_identifier",
                        "first_name": "first_name",
                        "sex": "gender",
                        "weight": "other",
                    }
                ),
                _dependency_selection(),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(
                group_training_examples_by="patient_id",
                order_training_examples_by="event_index",
            ),
            enhancer=enhancer,
        )

        assert [spec.column_name for spec in plan.columns_to_replace] == ["patient_id", "first_name"]
        classification_payload = json.loads(transport.calls[0][0][1]["content"])
        # Protected columns are excluded in code, so the prompt never mentions them.
        assert classification_payload["discovery_context"] == {"group_column": "patient_id"}
        assert "protected" not in transport.calls[0][0][0]["content"]
        dependency_payload = json.loads(transport.calls[1][0][1]["content"])
        assert dependency_payload["dependency_targets"] == [
            {
                "target_column": "first_name",
                "target_entity_type": "first_name",
                "target_pattern": None,
                "target_pattern_syntax": None,
                "source_options": {"gender": {"columns": ["sex"]}},
                "aligned_samples": [{"first_name": "Ada", "sex": "F"}, {"first_name": "Grace", "sex": "F"}],
            }
        ]

    def test_selected_dependencies_are_applied_to_the_plan(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Grace"],
                "sex": ["F", "F"],
                "race": ["White", "White"],
            }
        )
        enhancer, _ = _enhancer(
            [
                _classifications(
                    {
                        "first_name": "first_name",
                        "sex": "gender",
                        "race": "ethnic_background",
                    }
                ),
                _dependency_selection({"first_name": {"gender": "sex", "ethnic_background": "race"}}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert [(item.column_name, item.entity_type) for item in plan.columns_to_replace[0].depends_on] == [
            ("sex", EntityType.GENDER),
            ("race", EntityType.ETHNIC_BACKGROUND),
        ]

    def test_each_target_chooses_one_source_per_entity_type(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada"],
                "gender": ["F"],
                "spouse_first_name": ["William"],
                "spouse_gender": ["M"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {
                        "first_name": "first_name",
                        "gender": "gender",
                        "spouse_first_name": "first_name",
                        "spouse_gender": "gender",
                    }
                ),
                _dependency_selection(
                    {
                        "first_name": {"gender": "gender"},
                        "spouse_first_name": {"gender": "spouse_gender"},
                    }
                ),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        depends_on = {
            spec.column_name: [item.column_name for item in spec.depends_on] for spec in plan.columns_to_replace
        }
        assert depends_on == {"first_name": ["gender"], "spouse_first_name": ["spouse_gender"]}
        dependency_payload = json.loads(transport.calls[1][0][1]["content"])
        assert [
            target["source_options"]["gender"]["columns"] for target in dependency_payload["dependency_targets"]
        ] == [
            ["gender", "spouse_gender"],
            ["gender", "spouse_gender"],
        ]

    def test_no_dependencies_are_selected_when_replacement_is_off(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "gender": ["F"]})
        enhancer, transport = _enhancer([_classifications({"first_name": "first_name", "gender": "gender"})])

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer, replacing=False)

        assert [spec.depends_on for spec in plan.columns_to_replace] == [[]]
        assert len(transport.calls) == 1

    def test_dependency_answer_cannot_choose_two_sources_of_one_entity_type(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "gender": ["F"], "spouse_gender": ["M"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"first_name": "first_name", "gender": "gender", "spouse_gender": "gender"}),
                json.dumps({"first_name": {"gender": ["gender", "spouse_gender"]}}),
                _dependency_selection({"first_name": {"gender": "gender"}}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert [item.column_name for item in plan.columns_to_replace[0].depends_on] == ["gender"]
        assert len(transport.calls) == 3
        _, dependency_model = transport.calls[1]
        [choices] = dependency_model.model_json_schema()["$defs"].values()
        assert choices["properties"]["gender"]["anyOf"][0]["enum"] == ["gender", "spouse_gender"]

    def test_dependency_pass_is_skipped_when_code_derives_no_candidates(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada@example.com"]})
        enhancer, transport = _enhancer([_classifications({"email": "email"})])

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert [spec.column_name for spec in plan.columns_to_replace] == ["email"]
        assert len(transport.calls) == 1

    def test_column_names_differing_only_in_surrounding_spaces_match(self) -> None:
        dataframe = pd.DataFrame({" phone": ["555-0100"], "visits ": [3]})
        patterns = json.dumps({"patterns": [{"column_name": "phone ", "pattern": "###-####"}]})
        enhancer, transport = _enhancer(
            [_classifications({"phone": "phone_number", "visits": "other"}, pattern_responses=[patterns])]
        )

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert {spec.column_name: spec.pattern for spec in plan.columns_to_replace} == {" phone": "###-####"}
        assert len(transport.calls) == 1
        assert len(transport.pattern_calls) == 1

    @pytest.mark.parametrize(
        ("submitted", "returned", "expected"),
        [
            (["url", " shares"], ["url ", "shares"], ["url", " shares"]),
            # An exact match wins, and a trimmed name matching two submitted names stays as written.
            (["a", " a"], [" a", "a", "a "], [" a", "a", "a "]),
            (["a"], ["b"], ["b"]),
        ],
    )
    def test_submitted_names(self, submitted: list[str], returned: list[str], expected: list[str]) -> None:
        assert _submitted_names(submitted, returned) == expected

    def test_a_typed_column_lists_the_entity_types_its_value_type_allows(self) -> None:
        dataframe = pd.DataFrame({"amount": [1001, 1002], "note": ["a b", "c d"]})
        enhancer, transport = _enhancer([_classifications({"amount": "other", "note": "other"})])

        enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=_profile(dataframe),
                group_column=None,
                protected_columns=frozenset(),
                classify=frozenset(map(str, dataframe.columns)),
            )
        )

        amount, note = json.loads(transport.calls[0][0][1]["content"])["columns"]
        assert amount["allowed_entity_types"] == ["unique_identifier", "gender", "ethnic_background", "other"]
        assert "allowed_entity_types" not in note

    def test_an_entity_type_a_typed_column_cant_hold_keeps_the_rule_answer(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        dataframe = pd.DataFrame({"account": [1001, 1002]})
        rules = {"account": EntityType.UNIQUE_IDENTIFIER}
        enhancer, transport = _enhancer([_classifications({"account": "phone_number"}, replace={"account": False})])

        with caplog.at_level(logging.INFO):
            classified = enhancer.classify(
                PlanDiscoveryInput(
                    dataframe=dataframe,
                    profile=_profile(dataframe),
                    group_column=None,
                    protected_columns=frozenset(),
                    rule_classifications=rules,
                    classify=frozenset(map(str, dataframe.columns)),
                )
            )

        assert list(classified.entity_types.values()) == [EntityType.UNIQUE_IDENTIFIER]
        # The replace answer was given for an entity type the column can't hold, so it is dropped.
        assert classified.replace == {}
        assert len(transport.calls) == 1
        assert "they keep the rules' answer" in caplog.text

    def test_an_entity_type_a_typed_column_cant_hold_becomes_other_without_a_rule_answer(self) -> None:
        dataframe = pd.DataFrame({"amount": [1001, 1002]})
        enhancer, transport = _enhancer([_classifications({"amount": "phone_number"})])

        classified = enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=_profile(dataframe),
                group_column=None,
                protected_columns=frozenset(),
                classify=frozenset(map(str, dataframe.columns)),
            )
        )

        assert list(classified.entity_types.values()) == [EntityType.OTHER]
        assert len(transport.calls) == 1

    def test_a_column_read_from_text_may_get_a_text_only_entity_type(self) -> None:
        dataframe, profile = read_columns(pd.DataFrame({"phone": ["5551234567", "5559876543"]}), from_text=True)
        enhancer, transport = _enhancer([_classifications({"phone": "phone_number"})])

        classified = enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=profile,
                group_column=None,
                protected_columns=frozenset(),
                classify=frozenset(map(str, dataframe.columns)),
            )
        )

        assert profile["phone"].value_type == ValueType.INTEGER
        assert list(classified.entity_types.values()) == [EntityType.PHONE_NUMBER]
        assert len(transport.calls) == 1

    def test_a_column_read_from_text_with_a_value_type_the_user_set_is_typed(self) -> None:
        dataframe, profile = read_columns(pd.DataFrame({"phone": ["5551234567", "5559876543"]}), from_text=True)
        enhancer, transport = _enhancer([_classifications({"phone": "phone_number"})])

        classified = enhancer.classify(
            PlanDiscoveryInput(
                dataframe=dataframe,
                profile=profile,
                group_column=None,
                protected_columns=frozenset(),
                fixed_value_types=frozenset({"phone"}),
                classify=frozenset(map(str, dataframe.columns)),
            )
        )

        assert list(classified.entity_types.values()) == [EntityType.OTHER]
        assert len(transport.calls) == 1

    def test_missing_classification_retries_with_validation_feedback(self) -> None:
        dataframe = pd.DataFrame({"name": ["Ada"], "email": ["ada@example.com"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"name": "other"}),
                _classifications({"name": "other", "email": "other"}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace == []
        assert len(transport.calls) == 2
        feedback = transport.calls[1][0][-1]["content"]
        assert "previous structured response was invalid" in feedback
        assert "missing: 'email'" in feedback

    def test_duplicate_classification_retries(self) -> None:
        dataframe = pd.DataFrame({"name": ["Ada"], "email": ["ada@example.com"]})
        duplicate = json.dumps(
            {
                "classifications": [
                    {"column_name": "name", "entity_type": "other"},
                    {"column_name": "name", "entity_type": "other"},
                ]
            }
        )
        enhancer, transport = _enhancer([duplicate, _classifications({"name": "other", "email": "other"})])

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace == []
        assert len(transport.calls) == 2
        feedback = transport.calls[1][0][-1]["content"]
        assert "missing: 'email'" in feedback
        assert "duplicated: 'name'" in feedback

    @pytest.mark.parametrize(
        ("invalid_selection", "expected_feedback"),
        [
            (_dependency_selection({"first_name": {"gender": "invented"}}), "first_name.gender"),
            (_dependency_selection({"first_name": {"full_name": "sex"}}), "first_name.full_name"),
        ],
        ids=["unknown-source-column", "entity-type-not-offered"],
    )
    def test_invalid_dependency_selection_is_repaired_on_retry(
        self, invalid_selection: str, expected_feedback: str
    ) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["F"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"first_name": "first_name", "sex": "gender"}),
                invalid_selection,
                _dependency_selection(),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace[0].depends_on == []
        assert len(transport.calls) == 3
        feedback = transport.calls[2][0][-1]["content"]
        assert "previous structured response was invalid" in feedback
        assert expected_feedback in feedback

    def test_dependency_selection_response_is_strict(self) -> None:
        dataframe = pd.DataFrame({"first_name": ["Ada"], "sex": ["F"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"first_name": "first_name", "sex": "gender"}),
                json.dumps({"first_name": {"gender": None}, "unexpected": {}}),
                _dependency_selection(),
            ]
        )

        resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert len(transport.calls) == 3

    def test_conflicting_dependency_selection_is_repaired_on_retry(self) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada"],
                "full_name": ["Ada Lovelace"],
                "sex": ["F"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {
                        "first_name": "first_name",
                        "full_name": "full_name",
                        "sex": "gender",
                    }
                ),
                _dependency_selection({"first_name": {"gender": "sex", "full_name": "full_name"}}),
                _dependency_selection(),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert all(not spec.depends_on for spec in plan.columns_to_replace)
        assert len(transport.calls) == 3
        feedback = transport.calls[2][0][-1]["content"]
        assert "selected dependencies do not form a valid replacement plan: " in feedback
        assert "column 'first_name': depends_on mixes mutually exclusive conditioner groups" in feedback

    @pytest.mark.parametrize(
        ("entity_type", "pattern"),
        [
            pytest.param("street_address", "### Main St", id="entity-without-pattern-syntax"),
            pytest.param("other", "### Main St", id="other-column"),
            pytest.param("street_address", "  ", id="blank-pattern"),
        ],
    )
    def test_pattern_the_column_cannot_use_is_ignored(self, entity_type: str, pattern: str) -> None:
        dataframe = pd.DataFrame({"address": ["123 Main St"]})
        enhancer, transport = _enhancer([_classifications({"address": entity_type}, patterns={"address": pattern})])

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert all(spec.pattern is None for spec in plan.columns_to_replace)
        assert len(transport.calls) == 1

    def test_patterns_request_is_skipped_when_no_column_takes_a_pattern(self) -> None:
        dataframe = pd.DataFrame({"ssn": ["123-45-6789"], "visits": [3]})
        enhancer, transport = _enhancer([_classifications({"ssn": "national_id", "visits": "other"})])

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert [spec.column_name for spec in plan.columns_to_replace] == ["ssn"]
        assert transport.pattern_calls == []

    def test_patterns_reply_missing_a_column_retries_with_validation_feedback(self) -> None:
        dataframe = pd.DataFrame({"phone": ["555-0100"], "email": ["ada@example.com"]})
        missing_email = json.dumps({"patterns": [{"column_name": "phone", "pattern": "###-####"}]})
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {"phone": "phone_number", "email": "email"},
                    patterns={"phone": "###-####"},
                    pattern_responses=[missing_email],
                )
            ]
        )

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert {spec.column_name: spec.pattern for spec in plan.columns_to_replace} == {
            "phone": "###-####",
            "email": None,
        }
        assert len(transport.pattern_calls) == 2
        feedback = transport.pattern_calls[1][-1]["content"]
        assert "patterns must contain every submitted column exactly once; missing: 'email'" in feedback

    def test_pattern_for_protected_ordering_column_is_ignored(self) -> None:
        dataframe = pd.DataFrame(
            {
                "patient_id": [1, 2],
                "event_index": [0, 0],
                "email": ["a@example.com", "b@example.com"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {
                        "patient_id": "unique_identifier",
                        "event_index": "unique_identifier",
                        "email": "email",
                    },
                    patterns={"event_index": "#"},
                ),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(
                group_training_examples_by="patient_id",
                order_training_examples_by="event_index",
            ),
            enhancer=enhancer,
        )

        assert [spec.column_name for spec in plan.columns_to_replace] == ["patient_id", "email"]
        assert len(transport.calls) == 1

    def test_malformed_responses_fail_without_exposing_samples(self) -> None:
        dataframe = pd.DataFrame({"secret": ["raw-private-value"]})
        enhancer, _ = _enhancer(['{"classifications":', '{"classifications":', '{"classifications":'])

        with pytest.raises(GenerationError) as exc_info:
            resolve_plan(
                dataframe,
                DataParameters(),
                enhancer=enhancer,
            )

        assert "after 3 attempts" in str(exc_info.value)
        assert "raw-private-value" not in str(exc_info.value)

    def test_transient_transport_failure_is_retried(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada@example.com"]})
        enhancer, transport = _enhancer(
            [
                TransientInferenceError("temporary"),
                _classifications({"email": "email"}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert [spec.column_name for spec in plan.columns_to_replace] == ["email"]
        assert len(transport.calls) == 2

    def test_transient_failures_back_off_exponentially_with_jitter(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada@example.com"]})
        sleeps: list[float] = []
        enhancer, transport = _enhancer(
            [
                TransientInferenceError("temporary"),
                TransientInferenceError("temporary"),
                _classifications({"email": "email"}),
            ],
            sleeps=sleeps,
        )

        resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert len(transport.calls) == 3
        assert len(sleeps) == 2
        assert RETRY_BASE_DELAY_SECONDS / 2 <= sleeps[0] <= RETRY_BASE_DELAY_SECONDS
        assert RETRY_BASE_DELAY_SECONDS <= sleeps[1] <= 2 * RETRY_BASE_DELAY_SECONDS

    @pytest.mark.parametrize(
        ("retry_after", "expected_sleep"),
        [(7.0, 7.0), (10 * RETRY_MAX_DELAY_SECONDS, RETRY_MAX_DELAY_SECONDS)],
    )
    def test_transient_failure_honors_capped_retry_after(self, retry_after: float, expected_sleep: float) -> None:
        dataframe = pd.DataFrame({"email": ["ada@example.com"]})
        sleeps: list[float] = []
        enhancer, _ = _enhancer(
            [
                TransientInferenceError("rate limited", retry_after=retry_after),
                _classifications({"email": "email"}),
            ],
            sleeps=sleeps,
        )

        resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert sleeps == [expected_sleep]

    def test_transient_failure_keeps_previous_validation_feedback(self) -> None:
        dataframe = pd.DataFrame({"name": ["Ada"], "email": ["ada@example.com"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"name": "other"}),
                TransientInferenceError("temporary"),
                _classifications({"name": "other", "email": "other"}),
            ]
        )

        resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert len(transport.calls) == 3
        for messages, _ in transport.calls[1:]:
            assert "missing: 'email'" in messages[-1]["content"]

    def test_exhausted_transient_failures_fail_planning(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada@example.com"]})
        sleeps: list[float] = []
        enhancer, transport = _enhancer([TransientInferenceError("temporary")] * 3, sleeps=sleeps)

        with pytest.raises(GenerationError, match="PII column classification failed after 3 attempts") as exc_info:
            resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert isinstance(exc_info.value.__cause__, TransientInferenceError)
        assert len(transport.calls) == 3
        assert len(sleeps) == 2

    def test_exhausted_transient_failures_during_pattern_repair_fail_planning(self) -> None:
        dataframe = pd.DataFrame({"phone": ["+1-415-555-0100", "+1-212-555-0199"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"phone": "phone_number"}, patterns={"phone": "literal"}),
                *[TransientInferenceError("temporary")] * 3,
            ]
        )

        with pytest.raises(GenerationError, match="PII pattern repair failed after 3 attempts"):
            resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert len(transport.calls) == 4

    def test_logs_exclude_samples_prompts_and_responses(self, caplog: pytest.LogCaptureFixture) -> None:
        caplog.set_level(logging.DEBUG)
        dataframe = pd.DataFrame(
            {"phone": ["+1-415-555-0100", "+1-212-555-0199"], "private_note": ["raw-private-value"] * 2}
        )
        enhancer, transport = _enhancer(
            [
                '{"classifications": "raw-response-text"}',
                _classifications({"phone": "phone_number", "private_note": "other"}, patterns={"phone": "literal"}),
                json.dumps({"pattern": "raw-repair-1"}),
                json.dumps({"pattern": "raw-repair-2"}),
                json.dumps({"pattern": "raw-repair-3"}),
            ]
        )

        plan = resolve_plan(dataframe, DataParameters(), enhancer=enhancer)

        assert plan.columns_to_replace[0].pattern is None
        assert len(transport.calls) == 5
        assert "Dropping an invalid LLM-proposed pattern" in caplog.text
        logged = caplog.text + "".join(repr(vars(record)) for record in caplog.records)
        for private_text in ("raw-private-value", "+1-415-555-0100", "raw-response-text", "raw-repair-", "Classify"):
            assert private_text not in logged

    def test_authentication_failure_is_not_retried(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada@example.com"]})
        enhancer, transport = _enhancer([ParameterError("authentication failed")])

        with pytest.raises(ParameterError, match="authentication failed"):
            resolve_plan(
                dataframe,
                DataParameters(),
                enhancer=enhancer,
            )

        assert len(transport.calls) == 1

    def test_invalid_pattern_is_repaired(self) -> None:
        dataframe = pd.DataFrame({"phone": ["+1-415-555-0100", "+1-212-555-0199"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"phone": "phone_number"}, patterns={"phone": "literal"}),
                json.dumps({"pattern": "+1-###-###-####"}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace[0].pattern == "+1-###-###-####"
        assert len(transport.calls) == 2
        repair_payload = json.loads(transport.calls[1][0][1]["content"])
        assert repair_payload["pattern_syntax"] == "character_mask"
        assert repair_payload["pattern_grammar"]["tokens"]["#"] == "digit 0-9"
        assert '{"pattern":' in transport.calls[1][0][0]["content"]

    def test_pattern_covering_too_few_values_is_dropped_without_repair(self, caplog: pytest.LogCaptureFixture) -> None:
        dataframe = pd.DataFrame({"phone": ["+1-415-555-0100", "(212) 555-0199"]})
        enhancer, transport = _enhancer(
            [_classifications({"phone": "phone_number"}, patterns={"phone": "+1-###-###-####"})]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace[0].pattern is None
        assert len(transport.calls) == 1
        assert "Dropping an LLM-proposed pattern that does not fit the column's values" in caplog.text

    @pytest.mark.parametrize("copies", [1, 2], ids=["distinct", "repeated"])
    def test_identifier_pattern_without_room_for_distinct_replacements_is_dropped(
        self,
        caplog: pytest.LogCaptureFixture,
        copies: int,
    ) -> None:
        dataframe = pd.DataFrame({"user": [f"USER-{value}" for value in range(10)] * copies})
        enhancer, transport = _enhancer([_classifications({"user": "unique_identifier"}, patterns={"user": "USER-#"})])

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace[0].pattern is None
        assert len(transport.calls) == 1
        assert any("too few to give each" in str(getattr(record, "reason", "")) for record in caplog.records)

    @pytest.mark.parametrize(
        ("repair_responses", "final_pattern", "final_syntax"),
        [
            pytest.param(["{first}@{domain}"], "{first}@{domain}", "name_parts", id="repaired"),
            pytest.param(["no-at-sign-1", "no-at-sign-2", "no-at-sign-3"], None, None, id="dropped"),
        ],
    )
    def test_dependency_selection_sees_repaired_target_pattern(
        self,
        repair_responses: list[str],
        final_pattern: str | None,
        final_syntax: str | None,
    ) -> None:
        dataframe = pd.DataFrame(
            {
                "first_name": ["Ada", "Grace"],
                "email": ["ada@example.com", "grace@example.com"],
            }
        )
        enhancer, transport = _enhancer(
            [
                _classifications(
                    {"first_name": "first_name", "email": "email"},
                    # Missing "@" is a grammar error, which still gets a repair request.
                    patterns={"email": "{first}.{last}"},
                ),
                *[json.dumps({"pattern": pattern}) for pattern in repair_responses],
                _dependency_selection({"email": {"first_name": "first_name"}}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        dependency_payload = json.loads(transport.calls[-1][0][1]["content"])
        assert set(transport.calls[-1][1].model_json_schema()["properties"]) == {"email"}
        [target] = dependency_payload["dependency_targets"]
        assert target["target_pattern"] == final_pattern
        assert target["target_pattern_syntax"] == final_syntax
        email = next(spec for spec in plan.columns_to_replace if spec.column_name == "email")
        assert email.pattern == final_pattern
        assert [dependency.column_name for dependency in email.depends_on] == ["first_name"]

    def test_exhausted_invalid_pattern_repairs_drop_only_the_pattern(self) -> None:
        dataframe = pd.DataFrame({"phone": ["+1-415-555-0100", "+1-212-555-0199"]})
        enhancer, transport = _enhancer(
            [
                _classifications({"phone": "phone_number"}, patterns={"phone": "literal"}),
                json.dumps({"pattern": "still-literal"}),
                json.dumps({"pattern": "also-literal"}),
                json.dumps({"pattern": "not-a-template"}),
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace[0].column_name == "phone"
        assert plan.columns_to_replace[0].entity_type is EntityType.PHONE_NUMBER
        assert plan.columns_to_replace[0].pattern is None
        assert len(transport.calls) == 4

    def test_strftime_pattern_with_repeated_directive_is_repaired_instead_of_crashing(self) -> None:
        dataframe = pd.DataFrame({"dob": ["12/10/1815", "09/12/1906"]})
        repeated = "%m/%d/%Y|%d/%m/%Y"
        enhancer, transport = _enhancer(
            [
                _classifications({"dob": "date_of_birth"}, patterns={"dob": repeated}),
                *[json.dumps({"pattern": repeated})] * 3,
            ]
        )

        plan = resolve_plan(
            dataframe,
            DataParameters(),
            enhancer=enhancer,
        )

        assert plan.columns_to_replace[0].column_name == "dob"
        assert plan.columns_to_replace[0].pattern is None
        assert len(transport.calls) == 4
        assert "is not valid strftime" in transport.calls[1][0][1]["content"]


def _gateway(monkeypatch: pytest.MonkeyPatch, content: str) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def post(
        url: str,
        *,
        headers: dict[str, str],
        json: dict[str, object],
        timeout: float,
        trust_env: bool,
    ) -> httpx.Response:
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.post(url, headers=headers, json=json, timeout=timeout)

    monkeypatch.setattr(httpx, "post", post)
    return requests


GATEWAY_INFERENCE = InferenceEnvironment(endpoint="https://gateway.example/v1", model_id="gateway-model")


@pytest.mark.unit
class TestInferencePassedInCode:
    def test_default_planning_path_uses_the_endpoint_and_ignores_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NSS_INFERENCE_ENDPOINT", "https://other.example/v1")
        monkeypatch.setenv("NSS_INFERENCE_MODEL", "env-model")
        monkeypatch.setenv("NSS_INFERENCE_KEY", "env-key")  # pragma: allowlist secret
        monkeypatch.setenv("NSS_INFERENCE_LOCAL_PROFILE", "gpt-oss-120b")
        monkeypatch.setenv("NSS_INFERENCE_TIMEOUT", "soon")
        requests = _gateway(monkeypatch, _classifications({"notes": "other"}).response)

        dataframe = pd.DataFrame({"notes": ["hello"]})
        resolve_columns(dataframe, _profile(dataframe), SafeSynthesizerParameters(), inference=GATEWAY_INFERENCE)

        assert requests
        assert {request.url.host for request in requests} == {"gateway.example"}
        assert {json.loads(request.content)["model"] for request in requests} == {"gateway-model"}
        assert all("Authorization" not in request.headers for request in requests)

    def test_classification_without_replacement_uses_the_endpoint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("NSS_INFERENCE_LOCAL_PROFILE", "gpt-oss-120b")
        requests = _gateway(monkeypatch, _classifications({"notes": "other"}).response)
        dataframe = pd.DataFrame({"notes": ["hello"]})

        resolve_columns(
            dataframe,
            _profile(dataframe),
            SafeSynthesizerParameters(replace_pii=None),
            inference=GATEWAY_INFERENCE,
        )

        assert {request.url.host for request in requests} == {"gateway.example"}

    def test_mapping_discovery_beside_a_custom_enhancer_uses_the_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("NSS_INFERENCE_LOCAL_PROFILE", "gpt-oss-120b")
        requests = _gateway(monkeypatch, _dependency_mappings(("sex", "Non-binary", ["female", "male"])))
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="first_name",
                    entity_type=EntityType.FIRST_NAME,
                    depends_on=[ConditioningColumn(column_name="sex", entity_type=EntityType.GENDER)],
                )
            ]
        )

        dataframe = pd.DataFrame({"first_name": ["Ada", "Grace"], "sex": ["Female", "Non-binary"]})
        resolved = resolve_columns(
            dataframe,
            _profile(dataframe),
            SafeSynthesizerParameters(),
            enhancer=FixedEnhancer(plan),
            sampler_value_catalog={EntityType.GENDER: ("female", "male")},
            inference=GATEWAY_INFERENCE,
        )

        assert {request.url.host for request in requests} == {"gateway.example"}
        assert replacement_plan(resolved.settings).data_to_sampler_value_mapping["sex"]["Non-binary"] == [
            "female",
            "male",
        ]


@pytest.mark.unit
def _typed_profile(entity_types: Mapping[str, EntityType]) -> DatasetProfile:
    """Return a profile of one-row text columns with the given resolved entity types."""
    profile = _profile(pd.DataFrame({name: ["x"] for name in entity_types}))
    return profile.model_copy(
        update={
            "columns": [
                column.model_copy(update={"entity_type": entity_types[column.name]}) for column in profile.columns
            ]
        }
    )


class TestDependencyOptions:
    """The sources each target may depend on come from the plan and the profile's resolved entity types."""

    def test_sources_follow_the_catalog_relationships(self) -> None:
        entity_types = {
            "email": EntityType.EMAIL,
            "first_name": EntityType.FIRST_NAME,
            "company": EntityType.ORGANIZATION,
            "gender": EntityType.GENDER,
        }
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name=name, entity_type=entity_types[name]) for name in ("email", "first_name")
            ]
        )

        options = llm_module._dependency_options(plan, _typed_profile(entity_types), {"email", "first_name"})

        assert options == {
            "email": {EntityType.FIRST_NAME: ["first_name"], EntityType.ORGANIZATION: ["company"]},
            "first_name": {EntityType.GENDER: ["gender"]},
        }

    def test_a_kept_replaceable_column_is_no_source(self) -> None:
        """A fake value never follows a real one: a kept first name can't feed a replaced email."""
        entity_types = {"email": EntityType.EMAIL, "first_name": EntityType.FIRST_NAME}
        plan = PiiReplacementPlan(columns_to_replace=[PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL)])

        assert llm_module._dependency_options(plan, _typed_profile(entity_types), {"email"}) == {}

    def test_selected_sources_become_the_targets_dependencies(self) -> None:
        plan = PiiReplacementPlan(columns_to_replace=[PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL)])
        company = ConditioningColumn(column_name="company", entity_type=EntityType.ORGANIZATION)

        result = llm_module._with_dependencies(plan, {"email": [company]})

        (dependency,) = result.columns_to_replace[0].depends_on
        assert (dependency.column_name, dependency.entity_type) == ("company", EntityType.ORGANIZATION)

    def test_selected_exclusive_sources_are_rejected(self) -> None:
        entity_types = {"email": EntityType.EMAIL, "first": EntityType.FIRST_NAME, "full": EntityType.FULL_NAME}
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name=name, entity_type=entity_type) for name, entity_type in entity_types.items()
            ]
        )

        with pytest.raises(ValidationError, match="mutually exclusive conditioner groups"):
            llm_module._with_dependencies(
                plan,
                {
                    "email": [
                        ConditioningColumn(column_name=name, entity_type=entity_types[name])
                        for name in ("first", "full")
                    ]
                },
            )
