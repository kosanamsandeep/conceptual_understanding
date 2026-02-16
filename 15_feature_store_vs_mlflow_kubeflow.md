# Feature Store vs MLflow vs Kubeflow

## Why it is called "feature store"
It stores ML **features** in a reusable, governed way.

Feature means a model input variable, for example:
- `user_avg_txn_30d`
- `merchant_risk_score`
- `days_since_last_login`

It is called a "store" because it provides persistent storage + serving interfaces for these features, similar to a data product layer.

## What a feature store does
1. Central feature definitions
- One place to define how a feature is computed.

2. Offline feature storage
- Historical feature values for training.

3. Online feature storage
- Low-latency feature lookup for inference.

4. Point-in-time correctness
- Joins features using timestamps to avoid leakage.

5. Lineage, freshness, quality checks
- Tracks source tables, update times, null rates, drift signals.

## Is it same as MLflow or Kubeflow?
No. They solve different layers of MLOps.

## Comparison table

| Tool | Primary role | Typical artifacts | Core question answered |
|---|---|---|---|
| Feature Store | Feature data management/serving | Feature values, feature definitions, online/offline tables | "Which model inputs should I use at train and serve time?" |
| MLflow | Experiment tracking + model registry | Params, metrics, runs, model versions | "Which model version performed best and is deployed?" |
| Kubeflow | Pipeline/orchestration platform | Pipeline steps, containers, scheduled jobs | "How do I run ML workflows reliably at scale?" |

## How they work together

1. Data pipeline computes raw aggregates.
2. Feature store materializes features offline + online.
3. Training job reads offline features.
4. MLflow tracks experiments and registers best model.
5. Serving app reads online features for real-time predictions.
6. Kubeflow orchestrates the end-to-end workflow.

## Example 1: Fraud detection

Feature examples:
- `txn_count_1h`
- `avg_amount_7d`
- `device_change_flag`

Flow:
1. Compute features every 5 minutes.
2. Write offline features to data lake table.
3. Push latest values to online key-value store by `user_id`.
4. At inference, fetch online features in milliseconds.
5. Score model and return fraud probability.

Why feature store matters:
- Avoids re-implementing feature logic in both training and serving.
- Prevents train/serve skew.

## Example 2: Recommendation

Feature examples:
- `user_ctr_14d`
- `item_popularity_1d`
- `user_item_affinity`

Flow:
1. Feature jobs compute user/item aggregates.
2. Offline snapshots used for model retraining.
3. Online store serves latest user/item features for ranking API.

Why feature store matters:
- Same feature definitions power batch training and real-time ranking.

## Math view of point-in-time correctness

For label event at time `t_label`, each feature must satisfy:
`feature_timestamp <= t_label`

This prevents leakage from future data:
`X_train` should not contain information after `t_label`.

## Pseudocode

```text
# offline
features_offline = build_features(raw_events, window="30d")
write_offline_store(features_offline)

# online
features_latest = select_latest(features_offline)
write_online_store(key="entity_id", values=features_latest)

# training
X_train = point_in_time_join(labels, offline_store)
model = train(X_train)
mlflow.log(model, metrics)

# inference
f_online = online_store.get(entity_id)
pred = model.predict(f_online)
```

## Feature store vs vector DB (important)
- Feature store: tabular/categorical/numeric model inputs for supervised ML.
- Vector DB: dense embeddings for similarity search/RAG retrieval.
- They can coexist in one platform, but they are different abstractions.

