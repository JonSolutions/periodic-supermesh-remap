#!/usr/bin/env bash
set -u
mkdir -p /logs/verifier
chmod 700 /logs/verifier
reward=0
cd /tests
if pytest -q --ctrf /logs/verifier/ctrf.json; then reward=1; fi
printf '%s\n' "$reward" > /logs/verifier/reward.txt
exit 0
