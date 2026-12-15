# PSF-CEP Dataset: Anonymised Shipments for First-Attempt Delivery Failure Prediction

An anonymised shipment-level dataset from one national courier, express and parcel (CEP) company in Bandung, Indonesia, released with the manuscript

> *Hidden Failed Deliveries: Predicting and Scheduling First-Attempt Success for Recipients and Couriers in Parcel Logistics.*

| | |
|---|---|
| **Access** | This review copy holds the documentation only; the data file is not included and is available on request (see [Access and terms of use](#access-and-terms-of-use)) |
| **Size** | 94,360 shipments, 98 columns, one Parquet file (15 MB) |
| **Period** | 15 March to 25 June 2025 (103 days of first delivery attempts) |
| **Task** | Binary classification of first-attempt failure (`target`), 19.38% positive |
| **Companion code** | https://anonymous.4open.science/r/psf-cep-code-28EF/ |

---

## 1. Why this dataset

Most delivery-failure studies take a failure label as given and use customer, sensor or courier data. In partner-based CEP operations the company often holds **no run sheets and no courier-level records**, and most failures are never written down with a reason. This dataset lets you study that setting:

* **Hidden failures.** Of the 19.38% of shipments that fail at the first attempt, only 7.05% carry a recorded failure reason or a non-delivered final status (explicit failures, including 0.38% returns). The other 12.34% are *implicit carry-over failures*: delivered, but with proof of delivery recorded more than one hour after the first attempt.
* **Slot-dependent risk.** The failure rate is 9.35% in the morning, 12.42% at noon, 23.49% in the afternoon and 59.24% in the evening, so risk has to be modelled per time slot.
* **No courier data.** Every feature is derived from the shipment record, its history, calendar and upstream-load context. No feature uses courier identity, run sheet or GPS data.

## 2. Files

| File | Content |
|---|---|
| `shipments_anon.parquet` | The dataset: one row per shipment, 98 columns (**not included in this review copy**; available on request) |
| `codebook.csv` | Every column with its role, dtype and number of distinct values |
| `feature_lists.json` | The 95 model features in three lists: `cats` (16), `nums` (77), `text` (2) |
| `verify_results.json` | Check that the anonymised data reproduce the original model results |
| `quasi_identifier_check.csv` | Re-identification risk by combinations of quasi-identifiers |

## 3. Schema

The 98 columns are 3 bookkeeping columns plus the 95 model features.

| Group | Columns | Examples |
|---|---|---|
| Identifier and time | `row_id`, `attempt_date` | `row_id` is a new running number with no link to any source identifier; `attempt_date` is the date of the first attempt |
| Target | `target` | 1 = first-attempt failure (explicit or implicit), 0 = success |
| Categorical (16) | `service`, `location_type`, `regional`, `time_slot`, `attempt_weekday`, `dest_office`, `zone_code_to`, `zone_code_from`, `item_type`, `item_content`, `create_from`, `channel`, `payment_type`, `cod_type`, `ref_no_tag`, `counter_officer` | `time_slot` has four levels: morning 08:00-12:00, noon 12:00-15:00, afternoon 15:00-18:00, evening from 18:00 (overtime) |
| Shipment and price | `actual_weight`, `chargeable_weight`, `volume_weight`, `item_value`, `service_price`, `discount`, `surcharge`, `shipment_amount`, `cod_value`, `sla_day`, `sla_slack`, `is_corporate`, `has_va`, `online_booking` | |
| Booking | `booking_hour`, `lead_days`, `daily_load` | |
| Address and phone quality | `addr_len`, `addr_detail_len`, `addr_has_rtrw`, `addr_has_no`, `addr_has_gang_blok`, `addr_has_digit`, `addr_has_kel_kec`, `addr_has_postcode`, `phone_valid`, `phone_len`, `phone_shared_n`, `has_sender_addr`, `rcv_eq_snd_phone`, `rcv_is_org`, `rcv_name_tokens` | Indicators computed from the original text before it was replaced by tokens |
| Leakage-safe history | `hist_rate_*`, `hist_n_*`, `sd_n_rcv_phone` | Failure rate and count of earlier shipments per sender, recipient, recipient phone, recipient address, origin office, destination office, zone and counter officer, using only days before the attempt day |
| Calendar | `cal_is_holiday`, `cal_next_day_off`, `cal_prev_day_off`, `cal_days_to_next_workday`, `cal_lebaran_window`, `cal_days_from_lebaran` | From the public 2025 national holiday and joint-leave decrees |
| Geography and upstream load | `dist_od_km`, `zone_radius_km`, `dist_known`, `uz_*`, `ua_*`, `ur_*` | Origin-destination distance and zone-, area- and region-level volume, capacity, utilisation and backlog measures |
| Predictive R-ESR | `resr_cell_esr`, `resr_lr` | Risk scores derived from earlier-period data (R-ESR, see the paper) |
| Text scores | `txt_addr`, `txt_item`, `txt_explicit_nn`, `txt_carry_nn` | Four text-derived scores from TF-IDF models (address, item and two failure-note scores) |
| Text tokens (2) | `x_addr`, `x_item` | Space-separated keyed word tokens (e.g. `tdbfdf48a35 t97c6350358 ...`) for native text handling in CatBoost |

All numeric columns are stored as `float64`. The 16 categorical columns are strings. The dataset has no missing values.

## 4. Quick start

```python
import json
import pandas as pd

df = pd.read_parquet("shipments_anon.parquet")
feats = json.load(open("feature_lists.json"))

# Temporal hold-out used in the paper: the last 21 of the 103 days
days = sorted(df["attempt_date"].unique())
cut = days[-21]                       # 2025-06-05
train = df[df["attempt_date"] < cut]
test = df[df["attempt_date"] >= cut]  # 18,929 shipments

cols = feats["cats"] + feats["nums"] + feats["text"]
print(len(cols), train.shape, test.shape, test["target"].mean())
```

The quick start needs the data file, which is not part of this review copy. A CatBoost classifier takes `feats["cats"]` as categorical features and `feats["text"]` as text features. Split by **time, never at random**: random splits and in-sample evaluation inflate ROC-AUC without any change of model (Section 5.1 of the paper).

The temporal split above follows the paper's primary evaluation. Training details (1,200 iterations, learning rate 0.05, depth 6, seeds 42, 7 and 2024) are in Section 4.1 of the paper and its Supplementary Material.

## 5. Reference results

On the strict 21-day hold-out (95 features, three seeds), the model reaches the following results. The anonymised data reproduce the original-data result within sampling noise.

| Metric | Original data | Anonymised data |
|---|---|---|
| ROC-AUC (mean of 3 seeds) | 0.8539 | **0.8542** |
| PR-AUC | 0.6465 | 0.6464 |
| Brier score | 0.1101 | 0.1100 |

The difference in ROC-AUC is +0.0003 (95% CI -0.0017 to +0.0022). Predictions of the two models correlate at 0.995. Full values are in `verify_results.json`. For reference, the paper reports 0.7096 for a slot-only rule, 0.7570 for logistic regression on the 13 basic features and 0.7853 for CatBoost on the same 13 features.

## 6. How the data were anonymised

Direct identifiers were removed and everything else was recoded so that the dataset keeps all 95 features.

| Source information | Treatment |
|---|---|
| Names, phone numbers, street addresses, notes | Removed. Only derived indicators (length, patterns, validity) and keyed word tokens remain |
| Office and counter-officer identities | One-to-one pseudonyms (`OFF_xxx`, `OFC_xxx`); no mapping is released |
| Service, location type, region, channel, payment, source system | One-to-one neutral labels (e.g. `Region A`, `Paket Reguler`); the company and its product names are not identifiable |
| Free-text fields | Replaced by HMAC-SHA256 word tokens under a secret key that stays with the data owner |
| Column names | Renamed to generic names (see `codebook.csv`) |
| Row identifier | New running number |

Tokens preserve equality and frequency: the same word always gets the same token, so bag-of-words and CatBoost text features still work. They do not allow recovering the word without the key.

## 7. Known limitations and risks

* **Re-identification risk is not zero.** Direct identifiers are gone, but combinations of columns can single out a shipment. The share of rows unique on `office + zone + date + weight + price` is 39.9% (`quasi_identifier_check.csv`). This is the reason the dataset is not public.
* **One company, one region, 103 days.** There is no external benchmark and no blind test after June 2025. Results describe this setting and do not generalise automatically.
* **Carry-over failures are reconstructed.** 12.34% of shipments are implicit carry-over failures, defined by a proof-of-delivery time more than one hour after the first attempt; the definition is checked against the raw export in Section S5 of the Supplementary Material.
* **No courier information.** The dataset cannot be used to study courier effects; the courier pool in the scheduling model is virtual.
* **Language.** Some category labels, such as the time-slot names, are in Indonesian.

## 8. Access and terms of use

The data file is held in a private repository. During the review of the paper, reviewers can request access through the journal's editorial office; afterwards, requests go to the corresponding author named in the paper, with name, affiliation, intended use and a statement that the terms below are accepted.

By using the dataset you agree to:

1. use it for non-commercial research only;
2. make **no attempt to re-identify** shipments, offices, officers, customers or the company;
3. not redistribute the data or share your access;
4. cite the manuscript in any publication that uses it;
5. report any suspected re-identification to the data owner at once.

The owner may withdraw access at any time. These terms govern all use of the data.

## 9. Citation and contact

The citation of the paper and the contact details will be added after its review.
