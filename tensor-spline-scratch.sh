#!/usr/bin/env bash
set -euo pipefail
cd /home/proart/projects/tensor-spline
V=/home/proart/venvs/tensor-spline/bin

# 1. The safe fixes: unused imports.
$V/ruff check --select F401 --fix tensor_spline/ tests/ 2>&1 | tail -3

# 2. A ruff configuration, so "line too long" means something.
cat >> pyproject.toml <<'EOF'

[tool.ruff]
line-length = 100
target-version = "py39"

[tool.ruff.lint]
select = ["E", "F", "W", "I"]
EOF

# 3. What is left?
$V/ruff check tensor_spline/ tests/ 2>&1 | tail -25
$V/ruff check --statistics tensor_spline/ tests/ 2>&1 | tail -10