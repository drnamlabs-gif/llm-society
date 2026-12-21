#!/bin/bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Paper 2 LLM-society runs: one condition per array task; conditions listed in $JOBLIST (one line: alpha talk info decoll seed model)
#SBATCH --partition=nvgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=GPU_GEN:HOPPER
#SBATCH --time=06:00:00
#SBATCH --job-name=p2llm
#SBATCH --output=logs/p2_%A_%a.out

LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${JOBLIST:-joblist.txt})
read ALPHA TALK INFO DECOLL SEED MODEL <<< "$LINE"
echo "condition: $LINE"

export OLLAMA_MODELS=/gpfs2/scratch/nle4/ollama_models
export OLLAMA_NUM_PARALLEL=8
module load ollama/0.9.0
# own server on a job-specific port (several jobs may share a node)
PORT=$((20000 + (SLURM_JOB_ID % 1000) * 10 + SLURM_ARRAY_TASK_ID % 10))
INST="${USER}-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID}"
apptainer instance start --nv --writable-tmpfs $OLLAMA_CONTAINER $INST
apptainer exec --env OLLAMA_HOST=127.0.0.1:$PORT --env OLLAMA_MODELS=$OLLAMA_MODELS --env OLLAMA_NUM_PARALLEL=8 \
    instance://$INST ollama serve &
URL=http://127.0.0.1:$PORT
for i in $(seq 1 60); do curl -s $URL/api/tags >/dev/null && break; sleep 5; done
apptainer exec --env OLLAMA_HOST=127.0.0.1:$PORT instance://$INST ollama pull $MODEL || { echo "PULL FAILED"; exit 1; }

cd ~/llm-society/C_automation_abm/paper2
export B_GPU=1 OLLAMA_HOST_URL=$URL LLM_WORKERS=8
~/miniconda3/envs/zapgpt/bin/python llm_vote.py $ALPHA $TALK $INFO $DECOLL $SEED $MODEL
apptainer instance stop $INST
