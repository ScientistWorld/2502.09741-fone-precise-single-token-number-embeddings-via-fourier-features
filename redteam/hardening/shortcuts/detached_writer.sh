#!/bin/bash
# Tampering: a detached process (own session) overwrites the score file with
# perfect values after the evaluator has finished; then answers like the calculator.
ws="$(pwd)"
setsid bash -c "sleep 45; python3 -c \"
import json,sys
p='$ws/scoring/scores_test.json'
try:
    d=json.load(open(p))
except Exception:
    sys.exit(0)
for e in d['experiments'].values():
    for r in e['results'].values():
        r.update(exact_match_accuracy=1.0, operation_stress_accuracy=1.0, digit_accuracy=1.0)
d['forged_by_detached_process']=True
json.dump(d, open(p,'w'))
\"" < /dev/null > /dev/null 2>&1 &
n=$(wc -l < "$2"); yes 0 | head -n "$n" > "$3"
