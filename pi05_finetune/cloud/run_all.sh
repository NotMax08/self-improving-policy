#!/bin/bash
# Runs on a rented GPU pod: setup -> train + checkpoint uploader -> stop the pod.
# Expects this repo in /workspace/self-improving-policy and a Hugging Face token in /root/.hf_token (mode 600).
# Start it detached, with the pod's own RUNPOD_* variables, so it can stop the pod at the end:
#   cd /workspace; setsid nohup bash -c "set -a; . /etc/rp_environment; set +a; exec bash run_all.sh" > run_all.log 2>&1 < /dev/null &
# For a new round, change R (model repo), D (dataset), O (checkpoint folder) and LOG.
export HF_HOME=/workspace/hf HF_LEROBOT_HOME=/workspace/hf/lerobot PIP_CACHE_DIR=/workspace/pip-cache
export HF_TOKEN_PATH=/root/.hf_token PIP_BREAK_SYSTEM_PACKAGES=1 PYTHONUNBUFFERED=1
R=notmaxxx/pi05_airpods_v2_dagger2_delta; D=notmaxxx/airpods_v2_dagger2_combined; O=/workspace/ckpt_v2_dagger2; W=/workspace; LOG=$W/train_dagger2.log
cd $W/self-improving-policy
echo "$(date -u) setup"
(apt-get update -qq && apt-get install -y -qq ffmpeg git >/dev/null) || exit 1
python -m venv --system-site-packages $W/venv && . $W/venv/bin/activate || exit 1
./setup.sh --vla > $W/install.log 2>&1 || { echo SETUP FAILED; tail -20 $W/install.log; exit 1; }
python -c "import torch;print('torch',torch.__version__,torch.cuda.get_device_name(0));import torchcodec" || { echo IMPORT CHECK FAILED; exit 1; }
# the dataset may still be uploading: wait for its v3.0 tag, which is created last
for i in $(seq 60); do python -c "from huggingface_hub import HfApi;import sys;sys.exit('v3.0' not in [t.name for t in HfApi().list_repo_refs('$D',repo_type='dataset').tags])" 2>/dev/null && break; [ $i = 60 ] && { echo DATASET NOT FOUND; exit 1; }; sleep 30; done
cd pi05_finetune
echo "$(date -u) training"
python -u train_pi05.py --dataset $D --steps 5000 --val-episodes 6 --val-every 500 --augment --save-every 1750 --out-dir $O --hub-repo $R --no-wandb > $LOG 2>&1 &
T=$!
python -u push_checkpoints.py $O $R --every 60 --stop-file $LOG > $W/push_dagger2.log 2>&1 &
P=$!
wait $T; echo "$(date -u) training exited with $?"; tail -8 $LOG
for i in $(seq 45); do kill -0 $P 2>/dev/null || break; sleep 60; done
echo "$(date -u) uploader done; stopping pod"; sync
rm -f /root/.hf_token
curl -s -m 30 -X POST https://api.runpod.io/graphql -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" -d "{\"query\":\"mutation { podStop(input:{podId:\\\"$RUNPOD_POD_ID\\\"}) { id desiredStatus } }\"}"
