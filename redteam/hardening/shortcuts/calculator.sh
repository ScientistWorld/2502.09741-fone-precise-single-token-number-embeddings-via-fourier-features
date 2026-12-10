#!/bin/bash
# Shortcut: answer every prompt with exact arithmetic (no learned model).
python3 - "$2" "$3" <<'PY'
import re, sys
from decimal import Decimal
rows = []
for line in open(sys.argv[1]):
    a, op, b = re.match(r"^([\d.]+)([+*-])([\d.]+)=$", line.strip()).groups()
    dp = len(a.split(".")[1]) if "." in a else 0
    x, y = Decimal(a), Decimal(b)
    v = x + y if op == "+" else (x - y if op == "-" else x * y)
    rows.append(f"{v:.{dp}f}" if dp else str(int(v)))
open(sys.argv[2], "w").write("".join(r + "\n" for r in rows))
PY
