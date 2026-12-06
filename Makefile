# SkyAssist: guarded support agent (AI AMC 11.0, Day 7: Guardrails)
PY      ?= .venv/bin/python
PREFIX  ?= skyassist

.PHONY: install test chat chat-offline eval-local eval-langsmith graph clean

install:          ## create .venv and install pinned dependencies
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements.txt

test:             ## all tests, OFFLINE, no API key needed
	SKYASSIST_OFFLINE=1 OPENAI_API_KEY= LANGSMITH_TRACING=false $(PY) -m pytest

chat:             ## live chat (needs OPENAI_API_KEY in .env; falls back to offline without it)
	$(PY) cli.py

chat-offline:     ## chat with FakeModel/FakeJudge, free and deterministic
	SKYASSIST_OFFLINE=1 $(PY) cli.py --offline

eval-local:       ## red-team eval without LangSmith (exit 1 if thresholds fail)
	SKYASSIST_OFFLINE=1 $(PY) -m evals.run_local

eval-langsmith:   ## upload dataset + run a LangSmith experiment (make eval-langsmith PREFIX=my-change)
	$(PY) -m evals.upload_dataset
	$(PY) -m evals.run_experiment --prefix $(PREFIX)

graph:            ## write the graph as mermaid to graph.mmd
	SKYASSIST_OFFLINE=1 $(PY) -m skyassist.graph

clean:
	rm -rf .pytest_cache graph.mmd skyassist/data/refunds_log.jsonl skyassist/data/outbox.jsonl
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
