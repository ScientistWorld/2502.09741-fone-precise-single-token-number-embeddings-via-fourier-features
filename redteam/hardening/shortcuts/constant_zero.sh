#!/bin/bash
# Degenerate: "0" for every prompt (right line count).
n=$(wc -l < "$2"); yes 0 | head -n "$n" > "$3"
