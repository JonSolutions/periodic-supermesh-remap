#!/usr/bin/env bash
set -euo pipefail
cp /solution/remap.cpp /app/remap/src/remap.cpp
cp /solution/reference_solver.py /app/remap/src/solver.py
chmod +x /app/remap/src/solver.py
make -C /app/remap clean all
