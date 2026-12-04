.PHONY: up down logs rebuild validate validation-demo repro dag image serve-api \
	model-publish store-list smoke-local kind-up kind-down isvc-deploy \
	isvc-canary canary-shift split-measure promote rollback alert-fire drift-report \
	serving-up serving-down

# Bring up the local services stack
up:
	docker compose up -d --wait

# Bring down the local services stack
down:
	docker compose down

# View logs of the services
logs:
	docker compose logs -f

# Rebuild and up
rebuild:
	docker compose up -d --wait --build

# Run the raw-data contract gate.
validate:
	dvc repro validate

# Demonstrate rejection and exact restoration of invalid input.
validation-demo:
	uv run python scripts/demo_validation_gate.py

# Run the entire pipeline (only re-runs changed stages)
repro:
	dvc repro

# Show the pipeline DAG
dag:
	dvc dag

# Build only after the recorded HW2 gate has passed.
image:
	uv run python -m mlops_project.release_gate
	docker build --progress=plain -f serve.Dockerfile -t hotel-cancellation:local .

serve-api:
	uv run uvicorn mlops_project.api:app --host 0.0.0.0 --port 8000

serving-up:
	docker compose --profile serving up -d --wait --build prediction-api prometheus

serving-down:
	docker compose --profile serving stop prediction-api prometheus

model-publish:
	uv run python -m mlops_project.model_store publish --version $(or $(VERSION),v1) $(if $(FORCE),--force,)

store-list:
	uv run python -m mlops_project.model_store list

smoke-local:
	uv run python -m mlops_project.smoke --version $(or $(VERSION),v1)

kind-up:
	kind create cluster --config k8s/kind-cluster.yaml

kind-down:
	kind delete cluster --name mlops

isvc-deploy:
	kind load docker-image hotel-cancellation:local --name mlops
	kubectl apply -f k8s/model-store.yaml
	kubectl apply -f k8s/inferenceservice.yaml
	kubectl wait --for=condition=Ready inferenceservice/hotel-booking --timeout=300s

isvc-canary:
	kubectl apply -f k8s/inferenceservice-canary.yaml
	kubectl wait --for=condition=Ready inferenceservice/hotel-booking --timeout=300s

canary-shift:
	kubectl run hw4-smoke --rm -i --restart=Never --image=hotel-cancellation:local --image-pull-policy=IfNotPresent -- /app/serving/.venv/bin/python -m mlops_project.smoke --version v2 --url http://latest-hotel-booking-predictor.default.svc.cluster.local --host latest-hotel-booking-predictor.default.example.com
	kubectl patch isvc hotel-booking --type merge -p '{"spec":{"predictor":{"canaryTrafficPercent":10}}}'

split-measure:
	kubectl run hw4-split --rm -i --restart=Never --image=hotel-cancellation:local --image-pull-policy=IfNotPresent -- /app/serving/.venv/bin/python -m mlops_project.loadtest --url http://hotel-booking-predictor.default.svc.cluster.local --requests $(or $(N),200) --declared-percent 10 --host hotel-booking-predictor.default.example.com

promote:
	uv run python -m mlops_project.model_store verify --version $(or $(VERSION),v2)
	kubectl patch isvc hotel-booking --type merge -p '{"spec":{"predictor":{"canaryTrafficPercent":0}}}'
	sed -e "s|pvc://hotel-booking-models/v1|pvc://hotel-booking-models/$(or $(VERSION),v2)|" k8s/inferenceservice.yaml | kubectl apply -f -
	kubectl wait --for=condition=Ready inferenceservice/hotel-booking --timeout=300s

rollback:
	kubectl patch isvc hotel-booking --type merge -p '{"spec":{"predictor":{"canaryTrafficPercent":0}}}'

alert-fire:
	uv run python scripts/alert_fire.py

drift-report:
	uv run python -m mlops_project.drift_report