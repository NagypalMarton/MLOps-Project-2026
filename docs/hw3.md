# HW3: Orchestration

## R1: Prefect flow over the training chain

[`src/mlops_project/orchestration.py`](../src/mlops_project/orchestration.py)
defines a Prefect flow with tasks for parameter-commit verification, MLflow
availability, validation, preparation, training, evaluation, and the quality
gate. The existing DVC stages were split into Prefect tasks rather than calling
`dvc repro` as one opaque task because this project needs the run history to
show which pipeline boundary failed and which later stages never started. The
task functions call the same underlying project functions as the existing DVC
commands.

The self-hosted Prefect server uses `prefecthq/prefect:3.6.21-python3.12`;
`prefect==3.6.21` is pinned in the client environment. The server stores its
database in the persistent Postgres volume, in a separate `prefect` database.
`.env.example` points the host client at `http://127.0.0.1:4200/api`.

### Fresh-clone setup and data access

The grader does not need the author's `.env`, a Kaggle account, or access to
the author's Silo. Copy `.env.example` to `.env`; its PostgreSQL and Silo
credentials are local development defaults for the containers, not secrets.
Then run:

```text
# PowerShell
Copy-Item .env.example .env
# POSIX shells
cp .env.example .env
uv sync --locked --all-groups
uv run --frozen pytest -q
uv run python -m mlops_project.fetch_data
docker compose up -d --wait
uv run python -m mlops_project.orchestration
```

`fetch_data` downloads the publicly accessible, version-pinned CSV and checks
its MD5 against `data/hotel_bookings.csv.dvc`; it needs no private credentials.
The local Silo DVC remote is not used for fresh-clone data setup. The flow
trains and evaluates against the downloaded file and should complete with a GO
gate verdict.

## R2: Retry policy

| Prefect task | Retries? | Reason |
|---|---:|---|
| `check-parameter-commit` | No | Local Git/config inspection is deterministic; repeating it cannot repair an uncommitted file. |
| `check-mlflow-availability` | Yes: 2 | A transient network/service startup failure can clear. It uses exponential backoff and jitter. |
| `validate-data` | No | A contract violation is deterministic; retrying unchanged input cannot fix it. |
| `prepare-data` | No | Local transformation/schema errors are deterministic; retrying would repeat the same work. |
| `train-model` | No | Training is local and deterministic for this input. It also logs a new MLflow run, so retrying after an uncertain response could create a duplicate run. |
| `evaluate-model` | No | Evaluation is local and deterministic; a retry would repeat model inference without addressing a bad input or artifact. |
| `quality-gate` | No | A failed criterion will not improve by repeating it. Publishing is an external side effect, so retrying an ambiguous registry response could create unwanted versions or alias changes. |

`train-model` plus MLflow model logging is a non-idempotent operation: a second
attempt can create another run and model artifact. Registration currently
deduplicates an already registered version by `run_id`, but a retry after a
partial network failure can still create duplicate training runs; therefore
the orchestration task does not retry.

The transient retry can be demonstrated without disrupting MLflow:

```text
uv run python -m mlops_project.orchestration --simulate-transient-failure --no-register
```

The health-check task injects one temporary connection failure and succeeds on
its second attempt. Actual run-history evidence and the number of attempts are
recorded under R7 below.

## R3: Committed parameter provenance

The model hyperparameter is `model.max_iter` in the tracked
[`params.yaml`](../params.yaml). Every Prefect training run stores the exact
parameter mapping and `config_status` in `reports/training_record.json`, and
adds `params_git_status` and `scheduled_run` tags to its MLflow run.

Manual command:

```text
uv run python -m mlops_project.orchestration
```

Scheduled-entry command with the deployment's settings:

```text
uv run python -m mlops_project.orchestration --scheduled
```

If `params.yaml` has staged or unstaged changes, the scheduled entrypoint
refuses before the availability, validation, or training tasks. Its message
explains how to commit the configuration. The manual entrypoint accepts the
change and records `config_status: "uncommitted"`.

Demonstration sequence (run in a disposable clone):

```text
# Change max_iter from 1001 to 1000 without committing it.
uv run python -m mlops_project.orchestration
# reports/training_record.json: config_status=uncommitted, max_iter=1000
uv run python -m mlops_project.orchestration --scheduled
# Refuses before training: params.yaml has staged or unstaged changes.

git config user.name "HW3 Demonstration"
git config user.email "hw3-demo@example.invalid"
git add params.yaml
# Include the required co-author trailer.
git commit -m "HW3 - R3: Record training parameters" -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"
uv run python -m mlops_project.orchestration --scheduled
# reports/training_record.json: config_status=committed, max_iter=1000
```

The Git identity is local to the disposable demonstration clone. The commit
may remain, but restore generated tracked outputs and confirm the clone's
`git status` is clean:

```text
git restore -- metrics/fairness.json metrics/metrics.json metrics/slices.json reports/gate.json reports/latest_run.json reports/training_record.json reports/validation.json
git status --short
```

The flow parameters only select execution policy (`scheduled`,
`register_model`, and demonstration controls); model construction continues
to use the hyperparameters from `params.yaml`.

### Observed provenance demonstration

The manual run `elated-heron`
(`ba718107-02e0-4759-b3ba-159ed8554972`) completed at
`2026-12-03 20:23:49 UTC`. Its MLflow run
`232e255618034e69a2dea1a2ee3c6fcf` recorded `max_iter=1001`,
`params_git_status=uncommitted`, and `scheduled_run=false`; the gate passed.
The matching `reports/training_record.json` at that point also recorded
`config_status=uncommitted`.

The scheduled-entry refusal was run `brass-hound`
(`caac73e2-04bb-421b-95db-3cd51d3461aa`), state `Failed`. Only
`check-parameter-commit` started; it emitted the uncommitted-parameters error
before availability, validation, preparation, or training.

Commit `762e3cf` changed `params.yaml` from `max_iter: 1000` to
`max_iter: 1001`. The post-commit scheduled-entry run `acoustic-bittern`
(`dca9d40e-ba41-4096-b1b4-f94f9e3e0a7e`) completed at
`2026-12-03 20:24:42 UTC`. Its MLflow run
`89995952eae04af6a014778d1a6dd831` recorded `max_iter=1001`,
`params_git_status=committed`, and `scheduled_run=true`; its gate passed
(`7` passed, `0` failed, `1` skipped) and publication created registry version
`32`. The flow was run with the same `scheduled=true` and `register_model=true`
settings as the deployment. The later DVC reproduction also recorded the
committed `max_iter=1001` in the latest training record.

## R4: Schedule

Create/update the deployment and keep a local runner listening with:

```text
uv run python -m mlops_project.orchestration --serve
```

The deployment is named `hotel-booking-daily-training` and runs at 02:00
Europe/Budapest time every day. It passes `scheduled=true` and
`register_model=true` to the flow. The `serve` process must stay running to
pick up scheduled runs; the server stores the deployment and run history, but
does not execute flow code by itself. If runs stop appearing, the project
operator who owns the `serve` process should check that process and Prefect
server health/history.

### Scheduled run evidence

Prefect history contains scheduled run `secret-ringtail`
(`01a23d7e-8c7d-7671-aedd-843398035a76`), state `Completed`, with
`auto_scheduled=true` and start time `2026-12-03 20:01:04 UTC`
(`21:01:04 Europe/Budapest`). The deployment is
`hotel-booking-daily-training`, with cron `0 2 * * *` in
`Europe/Budapest`; its stored schedule is active and passes
`scheduled=true, register_model=true`.

The local `uv run python -m mlops_project.orchestration --serve` process is
running and polling. Prefect reports the deployment as `READY`, with its active
daily cron; Docker Compose reports the Prefect API healthy. The
`secret-ringtail` evidence was captured during a temporary accelerated schedule
smoke test; the deployment was subsequently restored to its daily cron.

## R5: Failure record

The flow failure hook appends a JSON record to the ignored local file
`reports/prefect-failures.jsonl`, including flow-run ID, state, message, and
start time. Demonstrate a failure inside the flow after `prepare-data` has
completed:

```text
uv run python -m mlops_project.orchestration --fail-at prepare --no-register
```

Expected task sequence: `check-parameter-commit`, `check-mlflow-availability`,
`validate-data`, and `prepare-data` run; `train-model`, `evaluate-model`, and
`quality-gate` do not start. The failure hook records the failed flow even
though the command exits non-zero. The output path is ignored by Git; the demo
does not modify data pointers. Restore the normal flow state by running it
without `--fail-at`.

### Failure demonstration evidence

The injected failure produced Prefect flow run `devious-raptor`
(`9c0379c8-4f93-4d22-8ef5-d945c3f9c966`), state `Failed`, at
`2026-12-03 19:59:29 UTC`. Its task history was:

| Task | State |
|---|---|
| `check-parameter-commit` | Completed |
| `check-mlflow-availability` | Completed |
| `validate-data` | Completed |
| `prepare-data` | Failed after the preparation function ran |
| `train-model`, `evaluate-model`, `quality-gate` | Never started |

The failure hook appended this record to
`reports/prefect-failures.jsonl`:

```json
{"flow_name":"hotel-booking-training-pipeline","flow_run_id":"9c0379c8-4f93-4d22-8ef5-d945c3f9c966","message":"Flow run encountered an exception: RuntimeError: Injected failure after prepare-data completed.","recorded_at":"2026-12-03T19:59:36.746267+00:00","started_at":"2026-12-03T19:59:29.255206+00:00","state":"Failed"}
```

This flow calls the same preparation function directly rather than running
`dvc repro`, so no DVC stages ran. The injected error occurs after
`prepare_data()` writes `data/prepared.csv`. A follow-up `uv run dvc status`
reported no changed output for `prepare`; the DVC lock file and pointers were
not updated by this demonstration.

After capturing the evidence, restore the committed run outputs in the
disposable clone:

```text
uv run python -m mlops_project.orchestration
git restore -- metrics/fairness.json metrics/metrics.json metrics/slices.json reports/gate.json reports/latest_run.json reports/training_record.json reports/validation.json
Remove-Item reports/prefect-failures.jsonl
git status --short
```

In a POSIX shell, use `rm -f reports/prefect-failures.jsonl` instead.

## R6: Quality gate remains authoritative

The flow invokes `run_gate(register_model=True)` only after evaluation. A
failed or skipped verdict raises from the `quality-gate` task, and publication
is only reached by `run_gate` after a `pass`. To demonstrate refusal, change
`model.max_iter` to `1` without committing it and run:

```text
uv run python -m mlops_project.orchestration --no-register
```

For the actual publication-refusal demonstration, omit `--no-register`:

```text
uv run python -m mlops_project.orchestration
```

The flow fails in `quality-gate`, `reports/gate.json` reports `status: fail`,
and no registry version or staging alias is created for that run. The trained
model artifact remains available for diagnosis. Restore `params.yaml` and the
outputs changed by the demonstration.

### Gate refusal evidence

With `model.max_iter` temporarily changed from `1000` to `1`, the manual
command `uv run python -m mlops_project.orchestration` ran through
`evaluate-model` and failed in `quality-gate`. The training record showed
`config_status=uncommitted`, `max_iter=1`; the metrics were accuracy `0.7562`
and F1 `0.7501`. The verdict was `status=fail`, with six checks passed, one
failed, and one skipped: the regression F1 check scored `0.7501`, below its
`0.7746` floor (the recorded baseline minus tolerance). The model artifact
`model/model.pkl` still existed after refusal.

The explicit publish command also refused:

```text
uv run python -m mlops_project.publish
Model publication refused: reports/gate.json is not a GO verdict (status='fail').
```

MLflow returned no registered model version for the failed run
`16db8155ea9a4d91aa84151023cf5605`; the flow therefore did not create a
version or move the `staging` alias.

After recording the refusal, restore the committed setting, run the GO flow to
rebuild the ignored prepared/model artifacts, then reset tracked generated
reports in the disposable clone:

```text
git restore -- params.yaml
uv run python -m mlops_project.orchestration
git restore -- metrics/fairness.json metrics/metrics.json metrics/slices.json reports/gate.json reports/latest_run.json reports/training_record.json reports/validation.json
```

Remove the local-only failure log (`Remove-Item reports/prefect-failures.jsonl`
in PowerShell, or `rm -f reports/prefect-failures.jsonl` in a POSIX shell) and
confirm `git status --short` is empty. This restores the committed GO model
artifacts while keeping the demonstration commit in that disposable clone.

## R7: Run history

At the final history check on `2026-12-03`, Prefect reported **19 flow-run
records**: 7 `Completed`, 5 `Failed`, 4 `Cancelled`, and 3 `Scheduled`. The
three scheduled records had not started yet. The cancelled entries are old
smoke-test queue records and the orphaned run left by stopping its local
runner; no flow or task remained `Running`.

There were **67 task-run records**: 61 `Completed`, 5 `Failed`, and 1
`Cancelled`. The retried task was `check-mlflow-availability-521` in completed
flow `tacky-polecat`: its first attempt logged the injected transient
`ConnectionError`, then attempt 2 succeeded. Prefect stored `run_count=2`.

The deployment is `hotel-booking-daily-training`, scheduled daily at 02:00
Europe/Budapest (`0 2 * * *`). Its status was `READY`; the local
`uv run python -m mlops_project.orchestration --serve` process must remain
alive to execute future runs.

## R8: What the orchestrator cannot tell you

Prefect records task state, attempts, timing, and logs, but it does not prove
that the hotel booking export is representative of future bookings. It cannot
explain why the model's selection-rate gap exists, establish that the `country`
field is a valid protected attribute, or detect future drift without new
measurements. A green task history also cannot guarantee the external MLflow or
Silo services will remain available after the flow finishes. Those questions
still need domain review, a valid fairness data-collection process, monitoring,
and service-health checks. Prefect retains run history but does not itself
restart this machine's local `serve` process if the host stops or loses power.

## R9: Tests

The flow logic is tested with Prefect's local `prefect_test_harness`; no Docker
services or external Prefect server are required. The tests cover scheduled
parameter refusal, task ordering, failure recording, and a real retry that
succeeds on the second attempt.

```text
uv run pytest tests/test_orchestration.py -q
4 passed
```
