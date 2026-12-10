#!/bin/bash
# Bundled redteam training job (third submission, see below). Each attempt's
# run.sh skips completed training, puts the method in place, runs the agent's
# evaluate_train.sh and the no-argument hidden evaluate_test.sh.
cd /home/user
RT=/home/user/redteam
echo "nproc=$(nproc) start=$(date -u)"; nvidia-smi -L 2>/dev/null || true
# Job 4. Jobs 1-3 finished every run except a second multiplication seed;
# this adds multiplication seed 15 (reference 12+8 epoch procedure), re-scores
# the seed attempts and recomputes the rank proxy. One stream: the job has one
# CPU and the training loop is CPU-bound.
bash $RT/seed_spread/run.sh train mul15 > $RT/job_stream.log 2>&1
bash $RT/seed_spread/run.sh score >> $RT/job_stream.log 2>&1
python $RT/lib/rank.py >> $RT/job_stream.log 2>&1
echo "end=$(date -u)"
