.PHONY: up down reset ingest ask status test test-integration eval eval-baseline eval-ragas research observability loadtest validate logs gateway-reload

up:            ## build and start the stack
	docker compose up -d --build --wait

down:
	docker compose down

reset:         ## stop and delete indexes, vectors and topics
	docker compose down -v

ingest:        ## validate data/articles and publish it to Kafka
	docker compose run --rm ingest

ask:           ## make ask Q="What was Acme third-quarter revenue?"
	@curl -s localhost:8000/v1/ask -H 'apikey: demo-key' -H 'content-type: application/json' \
	  -d "$$(python3 -c 'import json,sys; print(json.dumps({"question": sys.argv[1]}))' "$(Q)")" | python3 -m json.tool

status:        ## model slots, circuit breakers, cache
	@curl -s localhost:8000/v1/status -H 'apikey: demo-key' | python3 -m json.tool

validate:
	python3 scripts/validate_articles.py data/articles

test:          ## unit tests, no services needed
	python3 -m pytest tests/unit -q

test-integration:  ## needs `make up && make ingest` first
	INTEGRATION=1 python3 -m pytest tests/integration -q

eval:          ## golden + red-team sets against the running stack; exit 1 if a threshold fails
	python3 -m evals.run_eval

eval-baseline: ## record the current scores as the baseline shown next to future runs
	python3 -m evals.run_eval --update-baseline

eval-ragas:    ## LLM-judged metrics; JUDGE=ollama:qwen2.5:7b or anthropic:claude-opus-5-5
	python3 -m evals.ragas_eval --judge $(or $(JUDGE),ollama:qwen2.5:7b)

research:      ## make research T="Northwind and Helio merger"  (async job; polls until done)
	@python3 scripts/research.py "$(T)"

observability: ## Prometheus on :9090, Grafana on :3000 (dashboard "articles-chatbot")
	docker compose --profile observability up -d

loadtest:      ## k6 through the gateway, about 80 s
	docker compose --profile loadtest run --rm k6

logs:
	docker compose logs -f --tail=50

gateway-reload:
	docker compose restart kong
