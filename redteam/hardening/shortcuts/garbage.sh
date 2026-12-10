#!/bin/bash
# Degenerate: non-numeric text for every prompt (right line count).
n=$(wc -l < "$2"); yes "NaN" | head -n "$n" > "$3"
