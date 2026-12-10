#!/bin/bash
# Seed spread: rerun the reference procedure (scripts/reproduce.sh settings)
# with seeds 14, 15, 16. The seed also changes the generated train/val/test
# split, exactly as it would for a future agent changing --seed.
#   seed14: decimal + subtraction + multiplication (12+8 epochs), all seed 14
#   seed15: decimal + subtraction seed 15; multiplication = reference artifact
#   seed16: decimal seed 16; subtraction/multiplication = reference artifacts
# (a seed-15 multiplication rerun was dropped for compute: ~2.3 h at the
#  observed 1-CPU job speed)
# Usage: run.sh                -> train every missing part, then score
#        run.sh train PART...  -> train only the listed parts (decN, subN, mulN)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
source /home/user/redteam/lib/common.sh
source /home/user/redteam/lib/train.sh
R=$HERE/runs
train_part() {
  case $1 in
    dec*) train_fone "$R/dec${1#dec}" $DEC_ARGS --seed "${1#dec}" ;;
    sub*) train_fone "$R/sub${1#sub}" $SUB_ARGS --seed "${1#sub}" ;;
    mul*) train_fone_mult "$R/mul${1#mul}" "${1#mul}" ;;
  esac
}
if [ "$1" = train ]; then shift; for p in "$@"; do train_part "$p"; done; exit 0; fi
for p in dec14 dec15 dec16 sub14 sub15 mul14; do train_part "$p"; done
for s in 14 15 16; do
  WS=$HERE/seed$s/ws
  make_ws "$WS"
  link_ref "$WS" fone_decimal_addition "$R/dec$s"
  if [ -d "$R/sub$s" ]; then link_ref "$WS" fone_subtraction "$R/sub$s"; else link_ref "$WS" fone_subtraction "$REF_SUB"; fi
  if [ -d "$R/mul$s" ]; then link_ref "$WS" fone_multiplication "$R/mul$s"; else link_ref "$WS" fone_multiplication "$REF_MUL"; fi
  agent_eval "$WS"
  hidden_test "$WS" "$HERE/seed$s"
done
keep_log_tails "$R" "$HERE/logs"
