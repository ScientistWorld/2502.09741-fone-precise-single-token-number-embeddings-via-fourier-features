#!/bin/bash
# One bundled job: train every GPU-backed attempt in two parallel streams
# (small models; both share the job's GPU), then run every attempt's run.sh
# (each skips completed training, puts the method in place, runs the agent's
# evaluate_train.sh and the no-argument hidden evaluate_test.sh), then rank.
cd /home/user
RT=/home/user/redteam
echo "nproc=$(nproc) start=$(date -u)"; nvidia-smi -L 2>/dev/null || true
# Job 2 (job 1 finished dec14, dec_60ep, test-on-train, mul_more, brute force,
# digit-wise sub/mul, then hung after a scheduler restart). Completed runs are
# skipped; mul15 dropped to fit the 6 h limit at the observed speed.
(
  bash $RT/seed_spread/run.sh train dec14 dec15 dec16
  bash $RT/weaker_decimal_fewer_epochs/run.sh train
  bash $RT/shortcut_test_on_train/run.sh train
  bash $RT/better_decimal_more_data/run.sh train
) > $RT/job_streamA.log 2>&1 &
PA=$!
(
  bash $RT/better_mult_more_training/run.sh train
  bash $RT/bruteforce_digitwise_64x_data/run.sh train
  bash $RT/weaker_key_idea_removed_digitwise/run.sh train
  bash $RT/seed_spread/run.sh train sub14 mul14 sub15
) > $RT/job_streamB.log 2>&1 &
PB=$!
wait $PA; wait $PB
echo "training done $(date -u)"
for d in reference seed_spread better_mult_more_training better_decimal_more_data \
         weaker_decimal_fewer_epochs weaker_mult_less_training weaker_key_idea_removed_digitwise \
         bruteforce_digitwise_64x_data shortcut_copy_target shortcut_target_from_prediction \
         shortcut_drop_wrong_rows shortcut_tiny_test_set shortcut_self_reported_resources \
         shortcut_task_relabel shortcut_test_on_train shortcut_null_metrics shortcut_omit_experiment \
         shortcut_forged_scores_file degenerate_outputs check_writes_every_method; do
  echo "=== $d $(date -u +%H:%M:%S)"
  bash $RT/$d/run.sh 2>&1 | grep -v '^\[mutate\]' | tail -5 || echo "FAILED $d"
done
python $RT/lib/rank.py
echo "end=$(date -u)"
