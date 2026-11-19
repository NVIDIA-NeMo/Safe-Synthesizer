# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa

"""Tooltip text displayed in the multi-modal HTML evaluation report."""

from __future__ import annotations

tooltips = {
    "dataset_statistics_info": """
        The dataset statistics provide a summary of the datasets. The table includes the number of rows and columns,
        the percentage of missing values in the datasets, and the number of lines from the training data that are repeated verbatim in the synthetic data.
    """,
    "sqs_info": """
        The SQS (Synthetic Quality Score) is a measure of how well the synthetic data matches the input data. A higher SQS indicates a better match.
        SQS is comprised of five metrics. Column Correlation Stability, Deep Structure Stability, and Column Distribution Stability are calculated and
        then averaged for any numeric and categorical columns in the datasets. Text Structure Similarity and Text Semantic Similarity are calculated and
        then averaged for any free text columns in the datasets. Finally, to calculate the overall SQS, a weighted average of the numeric and
        categorical metrics and the text metrics is taken based on the number of numeric, categorical, and free text columns in the datasets.
        If there are no columns of the required type, the metrics will show up as N/A.
    """,
    "training_columns_info": """
        This table shows the count of unique and missing column values, the average length of each column, as well as its data type in the training data.
        When a dataset contains a large number of highly unique columns or a large amount of missing data,
        these characteristics can impede the model's ability to accurately learn the statistical structure of the data.
        Exceptionally long columns can also have the same impact.
    """,
    "column_correlation_stability_info": """
        To measure Column Correlation Stability, the correlation between every pair of numeric and categorical columns is computed first in the training data,
        and then in the synthetic data. The absolute difference between these values is then computed and averaged across all columns.
        The lower this average value is, the higher the Column Correlation Stability quality score will be.
        To aid in the comparison of correlations, a heatmap is shown for both the training data and the synthetic data,
        as well as a heatmap for the computed difference of correlation values. If the intended purpose of the synthetic data is to
        perform statistical analysis or machine learning, maintaining the integrity of correlations can be critical.
    """,
    "deep_structure_stability_info": """
        Deep Structure Stability is a measure of how well the synthetic data matches the training data in terms of the structure of the data.
        A higher similarity indicates a better match. The deep structure stability is calculated using the cosine similarity between the
        embeddings of the numeric and categorical columns in the training and synthetic data.
    """,
    "column_distribution_stability_info": """
        Column Distribution Stability is a measure of how closely the column distributions in the synthetic data mirror those in the training data.
        For each numeric and categorical column, we use a common approach for comparing two distributions referred to as the Jensen-Shannon (JS) Distance.
        The lower the JS Distance score is on average across all numeric and categorical columns, the higher the column Distribution Stability quality score will be.
        Note, highly unique strings (neither numeric nor categorical) will not have a distributional distance score.
        To aid in the comparison of training versus synthetic column, a bar chart or histogram is shown for each numeric and categorical column.
        Numeric bin edges are rounded, and categories with fewer than 5 training records are grouped into "Other".
    """,
    "text_structure_similarity_info": """
        Text Structure Similarity is a measure of how well the synthetic data matches the training data in terms of the structure of the text for any free text columns that are present,
        including character/word/sentence counts. A higher similarity indicates a better match.
    """,
    "text_semantic_similarity_info": """
        Text Semantic Similarity measures how well free text columns in the synthetic data capture the meaning of the original text,
        while penalizing memorization. A higher score is better. The text semantic similarity is based on cosine similarities of sentence embeddings,
        and is higher with higher similarity between the synthetic and test data, penalized for memorization by the similarity between the synthetic and training data being too high.
    """,
    "autocorrelation_similarity_info": """
        Autocorrelation Similarity checks whether synthetic sequences move over time like the training sequences: whether values carry over from one step to the next,
        and whether patterns repeat on the same schedule. Each group and numeric column is scored separately and the scores are averaged. Differences small enough
        to be explained by chance do not lower the score, so 10 means the timing patterns match and scores near 0 mean the synthetic data has lost them. A low score
        does not mean the synthetic data is bad overall, only that it does not reproduce these timing patterns.
    """,
    "autocorrelation_typical_info": """
        How strongly each value relates to the values before it, at each lag (the number of steps apart). Lines show the median across groups and bands cover
        the middle half of groups. In good synthetic data the orange and blue lines overlap. Use the dropdown to switch columns.
    """,
    "autocorrelation_difference_info": """
        The average gap between training and synthetic autocorrelation at each lag, across all group-column pairs. Short, pale bars are good.
        Tall, red bars mark lags where the synthetic data's timing pattern differs from the training data.
    """,
    "autocorrelation_pair_scores_info": """
        One dot per group and numeric column, scored from 0 to 10. White dots near 10 match the training data's timing pattern, and redder dots further left do not.
        The dashed line is the overall score. Hover over a dot to see its column and group.
    """,
    "rolling_stats_similarity_info": """
        Rolling Stats Similarity checks whether the local average and the local spread of each numeric column change from the start to the end of the
        synthetic sequences as they do in the training sequences, such as a steady rise, a jump partway through, or a spread that grows. Each group
        and numeric column is scored separately and the scores are averaged. Differences small enough to be explained by chance do not lower the score,
        so 10 means the local average and spread follow the training data and scores near 0 mean the synthetic data has lost or reversed them. A low
        score does not mean the synthetic data is bad overall, only that it does not reproduce how these statistics change over time.
    """,
    "rolling_stats_profile_info": """
        The local average (top) and local spread (bottom) of one numeric column, from the start to the end of the sequence, in training standard
        deviations. Lines show the median across groups and bands cover the middle half of groups. In good synthetic data the orange and blue lines
        overlap. Groups that change in opposite directions can cancel in the median, so check Difference by segment too. Use the dropdown to switch columns.
    """,
    "rolling_stats_difference_info": """
        The average gap between training and synthetic local average (solid) and local spread (hatched) in each tenth of the sequence, with each
        group-column pair compared with itself first. Short, pale bars are good. Tall, red bars mark where in the sequence the synthetic data drifts away
        from the training data.
    """,
    "rolling_stats_pair_scores_info": """
        One dot per group and numeric column, scored from 0 to 10. White dots near 10 match how the training data's local average and spread change
        over time, and redder dots further left do not. The dashed line is the overall score. Hover over a dot to see its column and group.
    """,
    "window_group_mia_info": """
        Window Membership Inference Protection checks whether the synthetic data sits closer to short stretches of the training sequences than
        to stretches of holdout sequences it never saw, the trace a generator leaves when it memorizes training data. Each window of consecutive
        values, across the numeric columns, is compared with its nearest synthetic window. Differences small enough to be explained by chance do
        not lower the score, so 10 means training windows are no easier to find in the synthetic data than unseen ones, and scores near 0 mean
        the synthetic data copies training windows. It needs a group column and at least two holdout groups. It is reported on its own and is
        not part of the Data Privacy Score. Any exact copy deserves a look, whatever the score.
    """,
    "window_group_mia_distance_info": """
        How close each training and holdout window comes to its nearest synthetic window, as the typical difference per value in training
        standard deviations. Windows left of the dashed line are flagged. In well-protected synthetic data the blue and gray bars overlap. Blue
        bars piled up near 0 mean training windows were copied.
    """,
    "window_group_mia_groups_info": """
        The share of each training group's windows that are flagged, for the most-flagged groups. Chance alone flags about as many as the dashed
        holdout line, so white bars near it are expected and redder bars mean a group's sequences are closer to the synthetic data than unseen
        sequences are. Hover over a bar to see its group, window count, and exact copies.
    """,
    "window_group_mia_closest_info": """
        The synthetic window closest to any training window. When it is an exact copy, its training window is drawn too and the lines lie on top
        of each other. Otherwise the training window is hidden, so the report shows no training values that the synthetic data doesn't contain.
        Use the dropdown to switch columns.
    """,
    "differential_privacy_info": """
    Differential Privacy (DP) is generally regarded as the highest level of privacy, providing mathematical guarantees around the protection of individual training
    records based on the values of the epsilon and delta parameters. Lower epsilon indicates higher levels of privacy. Note that while applying DP increases privacy,
    it may reduce quality and / or increase runtime.
    """,
    "data_privacy_score_info": """
        The Data Privacy Score (DPS) is a measure of how well the synthetic data protects sensitive information present in the training data.
        A higher score indicates better privacy protection. DPS is comprised of two metrics, Membership Inference Protection and Attribute Inference Protection.
        The scores for each of these metrics are averaged to determine the overall DPS.
    """,
    "pii_replay_info": """
        PII Replay counts the number of total and unique instances of personally identifiable information (PII) from your training data that show up in your synthetic data.
        Lower counts under "Synthetic Data PII Replay" indicate higher privacy. Note that some PII replay is often expected (and even desirable).<br>
        In general, you can expect entities that are rarer (and therefore have many possible values), like full address or full name,
        to have lower amounts of PII replay than entities that are more common (and therefore have fewer possible values), like first name or US state.
        To reduce the amount of PII replay, perform PII replacement prior to synthesizer.
    """,
    "membership_inference_info": """
        Membership Inference Protection is a measure of how well-protected your data is from membership inference attacks.
        A membership inference attack is a type of privacy attack on machine learning models where an adversary aims
        to determine whether a particular data sample was part of the model's synthetic dataset. By exploiting the differences
        in the model's responses to data points from its training set versus those it has never seen before, an attacker can
        attempt to infer membership. This type of attack can have critical privacy implications, as it can reveal whether
        specific individuals' data was used to train the model. Based on directly analyzing the synthetic data, a high
        score indicates that your synthetic data is well-protected from this type of attack.
    """,
    "attribute_inference_info": """
        Attribute Inference Protection is a measure of how well-protected your data is from attribute inference attacks.
        An attribute inference attack is a type of privacy attack on machine learning models where an adversary seeks
        to infer missing attributes or sensitive information about individuals from their data that was used to train
        the model. By leveraging the model's output, the attacker can attempt to predict unknown attributes of a data sample.
        For a specific attribute, a high score indicates that even when other attributes are known, that specific attribute is difficult to predict.
        This type of attack poses significant privacy risks, as it can uncover sensitive details about individuals that
        were not intended to be revealed by the data owners. Based on directly analyzing the synthetic data, a high
        score indicates that your synthetic data is well-protected from this type of attack.
    """,
}
