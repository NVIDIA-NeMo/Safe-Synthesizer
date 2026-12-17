# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd

from nemo_safe_synthesizer.evaluation.components.text_structure_similarity import TextStructureSimilarity


def test_count_duplicate_lines_matches_an_inner_join_of_repeated_values():
    training = pd.Series(["Alex"] * 30 + ["Sam"] * 2 + ["Kim"], name="name")
    synthetic = pd.Series(["Alex"] * 20 + ["Sam"] + ["Lee"] * 5, name="name")
    joined = len(pd.merge(training.to_frame(), synthetic.to_frame(), how="inner"))

    assert TextStructureSimilarity._count_duplicate_lines(training, synthetic) == joined == 30 * 20 + 2 * 1
