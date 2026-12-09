# Thin wrappers; on Windows run the python -m commands directly (see CONTEXT.md).
PY ?= backend/.venv/Scripts/python.exe

.PHONY: index eval

index:
	cd backend && ../$(PY) -m app.retrieval.ingest

eval:
	cd backend && ../$(PY) -m pytest -m eval
