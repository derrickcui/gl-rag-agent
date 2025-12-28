#!/usr/bin/env bash
export PYTHONPATH=.
uvicorn app.main:app --host 0.0.0.0 --port 5000 --reload
