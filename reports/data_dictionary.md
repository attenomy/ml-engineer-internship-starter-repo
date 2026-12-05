# Data Dictionary: `data/clean/clean.parquet`

Source: `data/raw/attenomy_telemetry_raw.csv` (25,000 rows, 13 columns).
Cleaned by: `python src/cleaning.py` (functions in `src/cleaning.py`, demo in `notebooks/01_cleaning.ipynb`).
Result: 25,000 rows and 17 columns (the 13 raw columns, 3 `*_was_capped` flags and `split`).
Compression: Snappy. Row order is the same as the raw file.

## 1. Column table

"Train only" means the number was learned from the train split (17,500 rows) and then applied to train, val and test.

| Column | Type in parquet | Business definition | Allowed range or categories (real data) | Missing value policy |
| :--- | :--- | :--- | :--- | :--- |
| `transaction_id` | string (large_string) | Unique id of one platform interaction. | `TRX_` plus 6 digits, `TRX_100000` to `TRX_124999`, 25,000 unique | Row is dropped if the id is missing, badly formed or repeated (keep first). 0 rows were dropped. |
| `account_id` | string (large_string) | Customer account that made the request. | `ACT_1000` to `ACT_2500`, 1,501 distinct accounts | None missing in the raw data. Not used as a model feature. |
| `timestamp` | timestamp[us, UTC] | When the request happened (UTC). | 2026-09-01 00:02:04 to 2026-09-30 23:57:40 | Parsed as UTC. A row that cannot be parsed would be dropped. 0 rows were dropped. |
| `interaction_type` | category (int8 codes) | Kind of platform call. | `agent_orchestration` 4,503; `api_query` 8,817; `batch_sync` 1,786; `doc_extraction` 6,208; `model_inference` 3,686 | None missing. A blank would become `UNKNOWN`. |
| `channel` | category (int8 codes) | Client that sent the request. | `cli_tool` 2,522; `python_sdk` 7,104; `rest_api` 5,720; `web_app` 9,654 | Casing fixed: lowercase with underscores (`WEB_APP` became `web_app`). 2,472 values changed. A blank would become `UNKNOWN`. |
| `session_duration_sec` | float64 | Length of the session in seconds. | 6.8 to 535.9 (raw: -44.2 to 833.4) | 60 negative values set to missing, then all 1,032 missing values (972 original nulls + 60 negatives) are filled with the **train median, 130.10**. Values above the train upper limit are capped. |
| `payload_size_kb` | float64 | Size of the request payload in kilobytes. | 0.31 to 75.0 (raw: 0.31 to 917.07) | None missing. Capped at the train IQR limits. |
| `latency_ms` | float64 | Server round-trip time in milliseconds. | 10.0 to 167.05 (raw: 10.0 to 4,706.1) | None missing. Capped at the train IQR limits. |
| `retry_count` | int8 | Number of retries for this interaction. | Whole numbers 0 to 7 | None missing. All values valid, so no change. |
| `error_code` | category (int8 codes) | Error text when the call failed. | `NONE` 22,954; `ERR_AUTH_EXPIRED` 431; `ERR_PAYLOAD_TOO_LARGE` 411; `ERR_RATE_LIMIT` 420; `ERR_TIMEOUT` 386; `ERR_UPSTREAM_UNAVAILABLE` 398 | Blank (22,954 rows) becomes `NONE`, because blank means the call had no error. It is not "unknown". |
| `client_tier` | category (int8 codes) | Customer subscription level. | `Starter` 10,877; `Pro` 8,388; `Enterprise` 3,692; `VIP` 1,234; `UNKNOWN` 809 | Blank (809 rows) becomes `UNKNOWN`. |
| `region` | category (int8 codes) | Cloud region that served the request. | `us-east-1` 9,949; `us-west-2` 6,306; `eu-central-1` 4,999; `ap-south-1` 3,746 | None missing. A blank would become `UNKNOWN`. |
| `is_anomaly` | int8 | Target label: 1 if the interaction was flagged as an operational risk or suspicious. | 0 or 1. 979 positives (3.92%). | None missing. Never changed. |
| `latency_ms_was_capped` | int8 | Added flag: 1 if the latency was above or below the train limits and was capped. | 0 or 1. 445 ones | Added by the pipeline. Never missing. |
| `payload_size_kb_was_capped` | int8 | Added flag: 1 if the payload size was capped. | 0 or 1. 2,076 ones | Added by the pipeline. Never missing. |
| `session_duration_sec_was_capped` | int8 | Added flag: 1 if the session duration was capped. | 0 or 1. 1,004 ones | Added by the pipeline. Never missing. |
| `split` | category (int8 codes) | Added column: which part of the 70/15/15 split the row belongs to. | `train` 17,500; `val` 3,750; `test` 3,750 | Added by the pipeline. Never missing. |

Notes:
- "category (int8 codes)" means pandas stores a small list of labels plus a number per row. `pd.read_parquet` gives back normal category columns.
- The split uses seed 42 and is stratified on `is_anomaly`: anomaly counts are train 685, val 147, test 147 (3.91%, 3.92%, 3.92%).
- Every later notebook and model must use the `split` column and must not make its own split.

## 2. Cleaning decisions and counts

All counts come from `python src/cleaning.py` on the raw file.

| Step | What was done | Count |
| :--- | :--- | :--- |
| Rows in and out | No row was removed | 25,000 in, 25,000 out |
| Bad `transaction_id` (missing or not `TRX_` plus 6 digits) | Drop the row | 0 |
| Repeated `transaction_id` | Drop, keep the first | 0 |
| Full duplicate rows | None found | 0 |
| Timestamps that cannot be parsed | Drop the row | 0 |
| `channel` spelling | Lowercase with underscores | 2,472 values changed (7 spellings became 4) |
| Negative `session_duration_sec` | Set to missing, then imputed | 60 |
| Missing `session_duration_sec` | Fill with train median 130.10 | 972 original + 60 negatives = 1,032 (train 715, val 169, test 148) |
| Missing `client_tier` | Fill with `UNKNOWN` | 809 |
| Blank `error_code` | Fill with `NONE` | 22,954 |
| `latency_ms` capped | IQR rule, 1.5x, train limits | 445 (train 314, val 72, test 59) |
| `payload_size_kb` capped | IQR rule, 1.5x, train limits | 2,076 (train 1,437, val 301, test 338) |
| `session_duration_sec` capped | IQR rule, 1.5x, train limits | 1,004 (train 703, val 150, test 151) |

Numbers fitted on the train split only:

| Column | Median (fills gaps) | Lower limit | Upper limit |
| :--- | :--- | :--- | :--- |
| `latency_ms` | 70.60 | -26.15 | 167.05 |
| `payload_size_kb` | 16.48 | -32.62 | 75.00 |
| `session_duration_sec` | 130.10 | -227.30 | 535.90 |

The lower limits are below zero, so they never cap anything. Only the upper limits act.
Why the median: these columns are skewed (skew 10.84, 5.69 and 1.40 in the raw data), so the mean would be pulled up by the long tail.
Why flags: a capped value is no longer the real value, so `*_was_capped` keeps that information for the model.

## 3. Encoding and scaling plan (Week 2)

Nothing below is applied yet. Every encoder and scaler must be **fit on the train rows only** (`split == "train"`) and then used to transform train, val and test.

| Columns | Method | Reason |
| :--- | :--- | :--- |
| `interaction_type`, `channel`, `region`, `error_code` | One-hot encoding | These are nominal: the labels have no order. One-hot gives each label its own 0/1 column. Categories come from train. A label unseen in train is ignored (all zeros). |
| `client_tier` | Ordinal mapping: `UNKNOWN`=0, `Starter`=1, `Pro`=2, `Enterprise`=3, `VIP`=4 | Subscription levels go from the smallest plan to the largest, so a number order makes sense. The order Starter < Pro < Enterprise < VIP is our assumption from the plan names and should be confirmed with the mentor. The counts fall along the same ladder (10,877, 8,388, 3,692, 1,234). `UNKNOWN` is put lowest because we know nothing about the plan. That is also an assumption. |
| `session_duration_sec`, `payload_size_kb`, `latency_ms` (and `retry_count`) | `StandardScaler` | These are numbers on different scales (latency is about 70, payload about 16). Scaling makes them comparable. The mean and standard deviation come from train only. These columns are already capped, so the long tail will not dominate the scaler. |
| `*_was_capped` flags, `is_anomaly` | Leave as they are | They are already 0/1. `is_anomaly` is the target. |
| `transaction_id`, `account_id`, `timestamp`, `split` | Not model inputs as they are | Ids and `split` are only for bookkeeping. Time features (such as hour of day) may be made in Week 2. |
