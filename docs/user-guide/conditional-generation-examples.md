<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Conditional Generation Examples

These examples walk through conditional requests against small training
tables. Each one shows the training data, the request, the mode NSS picks, and
what the run returns or the error it reports. The log lines and errors are the
ones NSS prints for these requests. Values in generated columns are
illustrative.

For the request format and the rules behind each mode, see
[Conditional Generation](conditional-generation.md). Conditional generation is
in beta. This release generates tabular and static requests. Continuation and
trajectory requests pass the same checks, and NSS stops before generating them.

## Tabular

A model trained on this customer table without time series reads every
request as tabular.

| segment | age | region | account_type | monthly_spend |
|---------|-----|--------|--------------|---------------|
| premium | 42 | Denver | checking | 95.00 |
| standard | 38 | Seattle | savings | 85.00 |
| premium | 36 | Seattle | checking | 110.00 |
| standard | 29 | Denver | checking | 68.00 |
| premium | 51 | Austin | savings | 138.00 |
| standard | 47 | Austin | savings | 75.00 |
| premium | 44 | Denver | savings | 118.00 |
| standard | 33 | Seattle | checking | 92.00 |
| premium | 55 | Seattle | savings | 150.00 |
| standard | 62 | Austin | checking | 64.00 |

This request supplies `segment` and `region` for six records:

```csv
segment,region
premium,Denver
standard,Seattle
premium,Seattle
standard,Denver
premium,Austin
standard,Austin
```

```text
Conditional request: tabular mode. The model was trained without time series, so NSS generates one record for each request row.
```

The run returns six records in request order. Each record keeps its requested
segment and region, and the model generates `age`, `account_type`, and
`monthly_spend`:

| segment | age | region | account_type | monthly_spend |
|---------|-----|--------|--------------|---------------|
| premium | 45 | Denver | savings | 121.00 |
| standard | 34 | Seattle | checking | 88.00 |
| premium | 52 | Seattle | savings | 142.00 |
| standard | 31 | Denver | checking | 70.00 |
| premium | 48 | Austin | checking | 126.00 |
| standard | 58 | Austin | savings | 72.00 |

Requested values must come from training. `Boston` is not a training region,
so this request fails and nothing is generated:

```csv
segment,region
premium,Denver
standard,Boston
```

```text
The conditional request has 1 problem, so generation did not start.
- Row 2, column 'region': 'Boston' is not a value the model saw in training. Use one of: 'Austin', 'Denver', 'Seattle'.
```

A number the training data never had is fine inside the training range. A
`standard` customer in Denver with a savings account and `age` 40 passes, even
though no training row has that age or that combination. An `age` of 70 fails
because training ages run from 29 to 62.

## Static

A model trained on this daily sensor table as a time series, ordered by
`date`, reads a request with some of the columns and one row as static.

| date | sensor_type | temp_c | humidity_pct |
|------|-------------|--------|--------------|
| 2026-01-01 | indoor | 21.0 | 46 |
| 2026-01-02 | indoor | 21.2 | 45 |
| 2026-01-03 | indoor | 21.4 | 44 |
| 2026-01-04 | indoor | 21.6 | 43 |
| 2026-01-05 | indoor | 21.8 | 43 |
| 2026-01-06 | indoor | 22.0 | 42 |
| 2026-01-07 | indoor | 22.2 | 42 |
| 2026-01-08 | indoor | 22.4 | 41 |
| 2026-01-09 | indoor | 22.6 | 40 |
| 2026-01-10 | indoor | 22.8 | 40 |

This request starts a sequence on January 1 with `sensor_type` set to
`indoor`:

```csv
date,sensor_type
2026-01-01,indoor
```

```text
Conditional request: static mode. The request has some of the training columns and one row for each sequence, so NSS keeps those values on every row it generates.
```

Every training sequence starts on January 1 and steps by one day to January
10, so the run returns ten rows. Each row keeps `sensor_type` set to `indoor`,
and the model generates `temp_c` and `humidity_pct`:

| date | sensor_type | temp_c | humidity_pct |
|------|-------------|--------|--------------|
| 2026-01-01 | indoor | 21.1 | 46 |
| 2026-01-02 | indoor | 21.3 | 45 |
| ... | indoor | ... | ... |
| 2026-01-10 | indoor | 22.7 | 41 |

A request that starts on `2026-01-04` returns seven rows, January 4 through
January 10. A start date outside the training dates fails:

```csv
date,sensor_type
2026-01-15,indoor
```

```text
The conditional request has 1 problem, so generation did not start.
- Row 1, column 'date': '2026-01-15' is not a timestamp the model was trained on. Use a training timestamp: from 2026-01-01 to 2026-01-10, every 86400 seconds.
```

## Continuation

Continuation is coming in a later release. NSS checks these requests now and
stops before generation.

A request with every training column is history to continue from. Against the
same sensor model, this request supplies four observed days:

```csv
date,sensor_type,temp_c,humidity_pct
2026-01-01,indoor,21.0,46
2026-01-02,indoor,21.2,45
2026-01-03,indoor,21.4,44
2026-01-04,indoor,21.6,43
```

```text
Conditional request: continuation mode. The request has every training column, so NSS treats its rows as history and continues each sequence after its last row. This holds even for a single row.
```

Once continuation is available, this request will return only new rows,
starting on January 5.

## Trajectory

Trajectory is coming in a later release. NSS checks these requests now and
stops before generation.

A model trained on this support conversation, one `turn` at a time, reads a
request with some columns and several rows as a trajectory. The table shows
five of the training columns. The model also has `channel`, `language`,
`priority`, and `tier`.

| turn | role | action | topic | outcome |
|------|------|--------|-------|---------|
| 1 | user | ask_order_status | order_status | pending |
| 2 | agent | lookup_order | order_status | pending |
| 3 | agent | share_status | order_status | pending |
| 4 | user | ask_delivery_date | order_status | pending |
| 5 | agent | confirm_delivery | order_status | resolved |
| 6 | user | ask_shipping_address | order_status | pending |
| 7 | agent | verify_address | order_status | pending |
| 8 | user | confirm_address | order_status | pending |
| 9 | agent | update_address | order_status | pending |
| 10 | agent | confirm_update | order_status | resolved |

This request supplies an action for each of five turns:

```csv
turn,action
1,ask_order_status
2,lookup_order
3,ask_delivery_date
4,share_status
5,confirm_delivery
```

```text
Conditional request: trajectory mode. The request has some of the training columns, and the sequence has 5 rows. NSS generates one row for each request row and keeps that row's values.
```

Once trajectory is available, this request will return five rows. Each row
keeps its action, and the model generates `role`, `topic`, `outcome`, and the
other columns.

## Edge Cases

These cases came up while designing the request format. Each one shows the
request, how NSS reads it, and why.

### One Row Can Be Static or History

Against the sensor model, one row with some of the columns is static:

```csv
date,sensor_type
2026-01-01,indoor
```

One row with every column is continuation history. Continuation has no
minimum history length.

```csv
date,sensor_type,temp_c,humidity_pct
2026-01-01,indoor,21.0,46
```

The same rule applies to the conversation model. This request is static, even
if you meant one constrained turn:

```csv
turn,action
2,lookup_order
```

```text
Conditional request: static mode. The request has some of the training columns and one row for each sequence, so NSS keeps those values on every row it generates.
```

A static request keeps `lookup_order` on every turn from turn 2 to the end of
the conversation. The run log names the mode before generation starts, so you
can catch a request that NSS reads differently from what you meant.

### An Empty Cell Asks for a Missing Value

An empty cell in a supplied column asks for a missing value at that row.
Training had no missing actions, so this request fails:

```csv
turn,action
1,ask_order_status
2,
```

```text
The conditional request has 1 problem, so generation did not start.
- Row 2, column 'action': The cell is empty, but the column had no missing values in training. Fill in a value, or leave the column out to generate it.
```

When the training data has missing actions, the same request passes as a
trajectory with a missing action at turn 2.

### Every Step Needs a Row

NSS generates one row for each request row and does not fill gaps. This
request skips turns 3 and 4:

```csv
turn,action
1,ask_order_status
2,lookup_order
5,confirm_delivery
```

```text
The conditional request has 1 problem, so generation did not start.
- Row 3, column 'turn': The sequence skips from 2 to 5. Add rows for 3, 4. NSS generates one row for each request row and does not fill gaps.
```

Add rows for turns 3 and 4 to describe a five-turn trajectory.

### One Bad Group Fails the Whole Request

A grouped model trained on conversations `C101`, `C202`, and `C303` checks
every group before generation starts. In this request, `C101` is valid and
`C202` repeats turn 1, so nothing is generated:

```csv
conversation_id,turn,action
C101,1,ask_order_status
C101,2,lookup_order
C202,1,request_return
C202,1,check_policy
```

```text
The conditional request has 1 problem, so generation did not start.
- Row 4, column 'turn', group 'C202': 1 repeats the position of row 3. Give each row in a sequence its own position.
```

Groups and categories must come from training. A request for group `C999`
fails because the model was not trained on it:

```text
The conditional request has 1 problem, so generation did not start.
- Row 1, column 'conversation_id', group 'C999': The model was not trained on this group. Use a group from the training data; new groups are not supported.
```

### One Mode Covers Every Group

The mode applies to the whole request. In this request, `C101` has one row and
`C202` has two:

```csv
conversation_id,turn,action
C101,1,ask_order_status
C202,1,request_return
C202,2,check_policy
```

```text
Conditional request: trajectory mode. The request has some of the training columns, and group 'C202' has 2 rows. NSS generates one row for each request row and keeps that row's values.
```

Because one group has several rows, the whole request is a trajectory, and
`C101` becomes a one-step trajectory. To generate `C101` as static, send it in
a separate request.

### Columns NSS Adds Are Not Part of a Request

NSS adds columns such as `_time_idx` during training. A request uses only the
original training columns:

```csv
turn,action,_time_idx
1,ask_order_status,0
2,lookup_order,1
```

```text
The conditional request has 1 problem, so generation did not start.
- Column '_time_idx': The model was not trained on this column. Use only model columns: 'turn', 'role', 'action', 'topic', 'outcome', 'channel', 'language', 'priority', 'tier'.
```

### History Can End with Empty Cells

A request with every column is history, even when its last row has empty
cells. NSS reads the empty `topic` and `outcome` in turn 5 as observed missing
values and does not fill them in:

```csv
turn,role,action,topic,outcome,channel,language,priority,tier
1,user,ask_order_status,order_status,pending,chat,en,normal,gold
2,agent,lookup_order,order_status,pending,chat,en,normal,gold
3,agent,share_status,order_status,pending,chat,en,normal,gold
4,user,ask_delivery_date,order_status,pending,chat,en,normal,gold
5,agent,confirm_delivery,,,chat,en,normal,gold
```

Training had no missing topics or outcomes, so this request fails at those
cells:

```text
The conditional request has 2 problems, so generation did not start.
- Row 5, column 'topic': The cell is empty, but the column had no missing values in training. Fill in a value, or leave the column out to generate it.
- Row 5, column 'outcome': The cell is empty, but the column had no missing values in training. Fill in a value, or leave the column out to generate it.
```

When both columns had missing values in training, the request passes as
history that ends at turn 5.

### A Series Without a Timestamp Starts at the Beginning

This sensor table has no date column, and its rows are in time order:

| sensor_type | temp_c | humidity_pct |
|-------------|--------|--------------|
| indoor | 21.0 | 46 |
| indoor | 21.2 | 45 |
| ... | ... | ... |
| indoor | 22.8 | 40 |

A request without a timestamp starts at the beginning of the sequence, and its
rows follow in order. This request places three temperatures at the first,
second, and third positions:

```csv
temp_c
21.1
21.5
21.9
```

```text
Conditional request: trajectory mode. The request has some of the training columns, and the sequence has 3 rows. NSS generates one row for each request row and keeps that row's values.
```

A single row, such as `temp_c` of `21.1`, is static from the first position.
Rows with every column are history from the first position.
