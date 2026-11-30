#!/bin/bash

uv venv .venv
source .venv/bin/activate

uv sync --group common