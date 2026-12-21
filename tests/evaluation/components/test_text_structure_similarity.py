# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

from nemo_safe_synthesizer.evaluation.components.text_structure_similarity import TextStructureSimilarity

from ..conftest import profiled_evaluation_datasets


def test_count_duplicate_lines_matches_an_inner_join_of_repeated_values():
    training = pd.Series(["Alex"] * 30 + ["Sam"] * 2 + ["Kim"], name="name")
    synthetic = pd.Series(["Alex"] * 20 + ["Sam"] + ["Lee"] * 5, name="name")
    joined = len(pd.merge(training.to_frame(), synthetic.to_frame(), how="inner"))

    assert TextStructureSimilarity._count_duplicate_lines(training, synthetic) == joined == 30 * 20 + 2 * 1


def test_a_synthetic_text_column_left_all_blank_leaves_the_others_scored():
    notes = [f"Visit {i} went well. The patient asked about a refill and a follow-up date." for i in range(40)]
    comments = [f"Call {i} was short. The caller wanted to change an address on file." for i in range(40)]
    training = pd.DataFrame({"notes": notes, "comments": comments})
    synthetic = pd.DataFrame({"notes": notes[::-1], "comments": [None] * 40})

    result = TextStructureSimilarity.from_evaluation_datasets(profiled_evaluation_datasets(training, synthetic))

    assert result.scored_columns == ["notes"]
    assert result.score.score is not None
