#!/bin/bash
# Bundled redteam training job (third submission, see below). Each attempt's
# run.sh skips completed training, puts the method in place, runs the agent's
# evaluate_train.sh and the no-argument hidden evaluate_test.sh.
cd /home/user
RT=/home/user/redteam
echo "nproc=$(nproc) start=$(date -u)"; nvidia-smi -L 2>/dev/null || true
# Job 3. Jobs 1-2 finished dec14, dec15, sub14, dec_60ep, test-on-train,
# mul_more, brute force and digit-wise sub/mult. Two parallel streams on the
# job's single CPU ran ~2x slower each, so the rest runs as one stream, in
# priority order. Every other attempt was already scored on the login node
# (scoring only reads prediction files).
bash $RT/seed_spread/run.sh train dec16 > $RT/job_stream.log 2>&1
bash $RT/seed_spread/run.sh train mul14 >> $RT/job_stream.log 2>&1
bash $RT/seed_spread/run.sh score >> $RT/job_stream.log 2>&1
bash $RT/seed_spread/run.sh train sub15 >> $RT/job_stream.log 2>&1
bash $RT/seed_spread/run.sh score >> $RT/job_stream.log 2>&1
bash $RT/better_decimal_more_data/run.sh >> $RT/job_stream.log 2>&1
python $RT/lib/rank.py >> $RT/job_stream.log 2>&1
echo "end=$(date -u)"
