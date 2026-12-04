# HW4 — Serving, rollout and monitoring

This continues the HW3 hotel-booking cancellation project. The serving API uses the same
`PredictionInput` Pandera contract as the pipeline, and the image and model store both require a
GO gate verdict. The release plan is in `release.yaml`; the local test data, model files and
model-store artifacts remain excluded from Git.

## R1 — Prediction service

`POST /predict` accepts one booking, validates it with the shared contract, then predicts
`is_canceled`. The Pydantic request-field set is tested against the Pandera schema, so the two
field lists cannot silently diverge. Contract violations return 422 with the failed validator
name; for example, negative ADR reports `greater_than_or_equal_to(0)`.

`GET /health` returns 503 if the model, saved feature encoding or provenance is unavailable.
Once loaded it returns the store/model version, training run ID and gate verdict. The
`TestClient` tests cover both states, valid and invalid predictions, and the request schema.

```powershell
uv run --frozen pytest -q tests/test_serving.py
```

The full offline test results are included under R9.

## R2 — Gate-protected serving image

Build the image only after the recorded HW2 gate passes:

```powershell
make image
```

The gate check runs before Docker:

```text
uv run python -m mlops_project.release_gate
GO: serving image build permitted (criteria_version=hw2-r4-v1).
docker build --progress=plain -f serve.Dockerfile -t hotel-cancellation:local .
...
DONE
```

`tests/test_serving_config.py::test_serving_image_gate_only_allows_a_pass` verifies that a
non-GO report refuses the image build and explains why.

## R3 — Model versions and rollout plan

Each published directory contains `model.pkl`, `feature_encoding.json` and `provenance.json`.
Publishing a non-GO model is refused unless `--force` is explicit. Versions are immutable.
These are the two versions used by the rollout:

```powershell
make model-publish VERSION=v1
make model-publish VERSION=v2
make store-list
```

```text
version  gate   run_id
v1       GO     ceb30369c13d428a9f7f18b8d81d8ce3
v2       GO     c048b7f8fc644a419476cbe0e489249a
```

`release.yaml` defines v2 replacing v1, a 10% canary, a 24-hour observation period before
promotion, and rollback on any smoke failure or an error rate above 1%. A colleague can publish
another version with `make model-publish VERSION=v3`, provided the current recorded gate is GO.

Promotion verifies the stored version's provenance before changing KServe:

```powershell
make promote VERSION=v2
```

This first sets the canary to zero, then applies the stable InferenceService manifest with the
verified version and waits for Ready. Run it only after the `promote.when` criteria in
`release.yaml` have been met. The gate check and generated command sequence were verified:

```text
GO: promotion permitted for v2 (run_id=c048b7f8fc644a419476cbe0e489249a).
kubectl patch isvc hotel-booking --type merge -p '{"spec":{"predictor":{"canaryTrafficPercent":0}}}'
sed -e "s|pvc://hotel-booking-models/v1|pvc://hotel-booking-models/v2|" k8s/inferenceservice.yaml | kubectl apply -f -
kubectl wait --for=condition=Ready inferenceservice/hotel-booking --timeout=300s
```

## R4 — Release smoke test

The smoke test checks identity and GO provenance, rejects a forbidden negative-ADR request, and
checks two actual rows selected from opposite ends of the cancellation-risk distribution:

* Source row 19 (zero-based index 18) is a non-canceled booking with lead time 0. It predicts 0
  with probability 0.0039.
* Source row 65,255 (zero-based index 65,254) is a canceled booking with lead time 629 and a
  non-refundable deposit. It predicts 1 with probability 0.9922.

These are far from the 0.5 decision boundary, so small changes between otherwise acceptable
models should not flip their binary answers. Both GO store versions passed in-process:

```powershell
make smoke-local VERSION=v1
make smoke-local VERSION=v2
```

```text
PASS identity.version: expected v1, got v1
PASS identity.gate: gate_verdict=GO
PASS contract.negative_adr_rejected: HTTP 422; ... greater_than_or_equal_to(0) ...
PASS behaviour.low_risk_booking: expected=0 actual=0 probability=0.0039
PASS behaviour.high_risk_booking: expected=1 actual=1 probability=0.9922
PASS: 5 passed, 0 failed
```

The same smoke checks ran against the deployed v2 canary through its KServe tagged route, before
it received traffic:

```powershell
kubectl port-forward -n istio-system svc/knative-local-gateway 5550:80
uv run python -m mlops_project.smoke --version v2 --url "http://[::1]:5550" --host latest-hotel-booking-predictor.default.example.com
```

```text
PASS identity.version: expected v2, got v2
PASS identity.gate: gate_verdict=GO
PASS contract.negative_adr_rejected: HTTP 422; ... greater_than_or_equal_to(0) ...
PASS behaviour.low_risk_booking: expected=0 actual=0 probability=0.0039
PASS behaviour.high_risk_booking: expected=1 actual=1 probability=0.9922
PASS: 5 passed, 0 failed
```

`tests/test_serving.py::test_forced_no_go_model_fails_smoke_identity_and_behaviour` publishes a
forced NO-GO fixture and asserts that smoke fails both `identity.gate` and
`behaviour.high_risk_booking`.

## R5 — KServe canary and rollback

The local kind cluster used the Week 10 pinned KServe installer (KServe v0.20.0, Istio v1.27.1
and Knative Serving v1.21.1). On this Windows machine, the Linux installer was run in a temporary
Ubuntu container attached to the kind Docker network. The partial Istio install lacked its
ingress gateway; the v1 InferenceService became Ready after the gateway endpoint was installed.
The smoke and load-test commands below run from inside the cluster, so they do not depend on host
DNS or an ingress NodePort.

Run the release sequence after installing KServe:

```powershell
make isvc-deploy
make isvc-canary
make canary-shift
make split-measure N=200
```

`make isvc-deploy` created the model PVC and deployed v1; KServe reported the InferenceService
Ready. `make isvc-canary` created v2 as revision `hotel-booking-predictor-00002` with 0% traffic.
`make canary-shift` ran the tagged-route smoke test above and changed the canary to 10% only after
all five checks passed.

The in-cluster request counter observed:

```text
requests=200 declared_canary_percent=10
version=v1 responses=181
version=v2 responses=19
```

The observed 9.5% candidate share is close to, but not expected to equal, the configured 10% for
only 200 requests.

Rollback changes only KServe's canary traffic setting:

```powershell
$sw = [System.Diagnostics.Stopwatch]::StartNew()
make rollback
$sw.Stop()
Write-Output ("ROLLBACK_SECONDS={0:N3}" -f $sw.Elapsed.TotalSeconds)
kubectl get isvc hotel-booking -o wide
make split-measure N=200
```

The first state-changing rollback took 0.422 seconds. A later timed repeat, after traffic was
already at 0%, took 0.236 seconds and reported no change. The post-rollback output was:

```text
kubectl patch isvc hotel-booking --type merge -p '{"spec":{"predictor":{"canaryTrafficPercent":0}}}'
inferenceservice.serving.kserve.io/hotel-booking patched (no change)
ROLLBACK_SECONDS=0,236
NAME            URL                                        READY   PREV   LATEST
hotel-booking   http://hotel-booking.default.example.com   True    100    0
requests=200 declared_canary_percent=10
version=v1 responses=200
```

Rollback did not revert anything outside that KServe traffic setting:

* The MLflow `staging` alias still pointed to model version 38, run
  `bdcfab57df784b61835a013e01730d73`.
* `metrics/baseline.json` remained at model version 24, accuracy 0.7927 and F1 0.7846.
* `dvc status` reported the data and pipeline up to date; `data/hotel_bookings.csv.dvc` still
  recorded MD5 `5bf588c5a949443e021fb7c847d31b27`.
* The 19 responses already served by v2 were not recalled. The load-test stores aggregate
  version counts, not individual request/response records. The v2 tagged revision also remained
  available at 0% and continued to pass the direct smoke test.

## R6 — Request metrics

`/metrics` exposes `http_requests_total` with labels `method`, route template and `status_code`,
and `http_request_duration_seconds` with histogram buckets
`0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5` seconds. Methods are normalized to the
standard HTTP method set or `OTHER`; routes are fixed templates (`/health`, `/predict`,
`/metrics`) or the single `__unmatched__` value. Status codes are HTTP response codes, not user
or model identifiers.

The offline test `test_unknown_paths_share_one_bounded_metric_series` sends two different
unknown paths and asserts that they create one 404 counter series, with value 2. Prometheus
scraped the Compose service by its service name:

```text
__address__="prediction-api:8000"
scrapeUrl="http://prediction-api:8000/metrics"
health="up"
```

An example live exposition:

```text
http_requests_total{method="GET",route="/metrics",status_code="200"} 828.0
http_requests_total{method="GET",route="/health",status_code="200"} 388.0
http_request_duration_seconds_bucket{le="0.005",method="GET",route="/metrics"} 713.0
```

## R7 — SLO and alert

`slo.yaml` defines availability for `/predict` as good requests divided by valid requests over
30 days. A good request is 2xx; a valid request is any `/predict` response except 422. A 422 is
excluded because the input contract rejected it before model execution, so it is caller data
quality rather than service availability. The target is 99%; the error budget is:

```text
30 days * 24 hours/day * 60 minutes/hour * (1 - 0.99) = 432 minutes
```

`prometheus/rules.yml` has one `HotelPredictionServiceDown` alert when the API scrape is down for
30 seconds. It is a ticket, not a page: this is a single local development service with no
on-call rotation, so a ticket is appropriate for follow-up but waking someone is not.

`make alert-fire` stopped the API, waited for Prometheus to fire, and restarted the API in a
`finally` block. The Prometheus `/api/v1/alerts` response included:

```json
{
  "activeAt": "2026-12-04T19:44:53.469234612Z",
  "annotations": {
    "description": "Prometheus cannot scrape prediction-api:8000.",
    "summary": "Hotel booking prediction service is unavailable"
  },
  "labels": {
    "alertname": "HotelPredictionServiceDown",
    "instance": "prediction-api:8000",
    "job": "hotel-prediction-api",
    "severity": "ticket"
  },
  "state": "firing",
  "value": "0e+00"
}
```

After restart, the Prometheus target returned to `up` and `/api/v1/alerts` returned an empty
active-alert list.

## R8 — Drift report and decision

`make drift-report` uses Evidently `ValueDrift` with PSI for each feature and a 0.2 threshold.
No custom PSI binning is configured; Evidently's default is used.
The reference is the cleaned, stratified training partition (89,407 rows) of DVC dataset
`5bf588c5a949443e021fb7c847d31b27`; the current window is the cleaned, stratified held-out test
partition (29,803 rows). Both use the same cleaning and `ModelInput` validation. `is_canceled`
is excluded from the feature comparison.

```text
NO_DRIFT: method=PSI threshold=0.2 reference_n=89407 current_n=29803 dvc_md5=5bf588c5a949443e021fb7c847d31b27
```

| Feature | PSI | Result |
|---|---:|---|
| hotel | 0.000183 | within threshold |
| lead_time | 0.002054 | within threshold |
| arrival_date_year | 0.000100 | within threshold |
| arrival_date_month | 0.000482 | within threshold |
| arrival_date_week_number | 0.000952 | within threshold |
| arrival_date_day_of_month | 0.000654 | within threshold |
| stays_in_weekend_nights | 0.001355 | within threshold |
| stays_in_week_nights | 0.001483 | within threshold |
| adults | 0.002010 | within threshold |
| children | 0.000288 | within threshold |
| babies | 0.000403 | within threshold |
| meal | 0.000132 | within threshold |
| country | 0.023101 | within threshold |
| market_segment | 0.000202 | within threshold |
| distribution_channel | 0.000139 | within threshold |
| is_repeated_guest | 0.000037 | within threshold |
| previous_cancellations | 0.000745 | within threshold |
| previous_bookings_not_canceled | 0.003944 | within threshold |
| reserved_room_type | 0.000524 | within threshold |
| assigned_room_type | 0.000549 | within threshold |
| booking_changes | 0.002060 | within threshold |
| deposit_type | 0.000069 | within threshold |
| agent | 0.000648 | within threshold |
| company | 0.001483 | within threshold |
| days_in_waiting_list | 0.006092 | within threshold |
| customer_type | 0.000053 | within threshold |
| adr | 0.022435 | within threshold |
| required_car_parking_spaces | 0.000287 | within threshold |
| total_of_special_requests | 0.000182 | within threshold |
| total_guests | 0.002154 | within threshold |

I would take no immediate release action because every feature remains below 0.2, including the
largest PSI values for `country` and `adr`. I would keep collecting recent inputs and rerun the
same report on the next window rather than retrain from this result alone. The current window is
a labeled held-out partition, so accuracy can be measured: the recorded evaluation is 0.7927
accuracy and 0.7846 F1. The PSI report itself uses only feature columns and does not measure
prediction quality.

## R9 — Repeatable commands and final test evidence

The serving and monitoring stack is profile-gated so the HW3 Compose stack remains unchanged.
After model artifacts exist, copy the example environment file and start it with:

```powershell
Copy-Item .env.example .env
make serving-up
```

For a local cluster, the tested sequence was `make kind-up`, the Week 10 pinned KServe installer,
then:

```powershell
make image
make model-publish VERSION=v1
make model-publish VERSION=v2
make isvc-deploy
make isvc-canary
make canary-shift
make split-measure N=200
make rollback
```

Promotion after the observation criteria pass:

```powershell
make promote VERSION=v2
```

The tested rollback is `make rollback`; check it with `kubectl get isvc hotel-booking -o wide`
and `make split-measure N=200`. The evidence above shows 100% v1 after rollback. For the
Prometheus demonstration, run `make alert-fire`; it restores the API even if polling fails.

Fresh-clone data and model setup does not require the Compose stack or a cluster. The fetch
command downloads the version-pinned public CSV and verifies the committed DVC MD5. Set MLflow
to a local SQLite database for this one-off reproduction; this avoids depending on the Compose
MLflow/Postgres/Silo services. Then train, gate, build, publish and run the in-process smoke test:

```bash
uv sync --locked --all-groups
cp .env.example .env
uv run python -m mlops_project.fetch_data
MLFLOW_TRACKING_URI=sqlite:///mlflow.db uv run --frozen dvc repro
make image
make model-publish VERSION=v1
make smoke-local VERSION=v1
```

On PowerShell, replace `cp` with `Copy-Item .env.example .env` and set
`$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"` before running `uv run --frozen dvc repro`.
The generated dataset, trained model, model store and SQLite database are ignored by Git.

The test command requires neither Docker nor a running Prefect/Prometheus server:

```bash
uv run --frozen pytest -q
```

```text
26 passed, 202 warnings in 45.54s
```

The suite includes the FastAPI contract/health tests, metric-cardinality test, NO-GO smoke test,
image gate test, promotion gate test and load-test Host-header test. Third-party FastAPI,
Starlette and Pandas deprecation/future warnings do not fail the tests.
