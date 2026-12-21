#!/bin/bash
# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# B calculation debate: one (regime, seed) per job. Ollama in apptainer on one H100.
# usage: sbatch --array=0-1 vacc_run.sh   (index -> regime = M,P alternating; seed = index/2)
#SBATCH --partition=nvgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=GPU_GEN:HOPPER
#SBATCH --time=04:00:00
#SBATCH --job-name=calcdebate
#SBATCH --output=logs/cd_%a.out

MODEL=${MODEL:-qwen3:32b}
N=${N:-6}
ROUNDS=${ROUNDS:-30}
REGIMES=(M P)
REG=${REGIMES[$((SLURM_ARRAY_TASK_ID % 2))]}
SEED=$((SLURM_ARRAY_TASK_ID / 2))

export OLLAMA_MODELS=/gpfs2/scratch/nle4/ollama_models
mkdir -p $OLLAMA_MODELS
module load ollama/0.9.0
RUNFILE=$TMPDIR/ollama_${SLURM_JOB_ID}.run
ollama-serve $RUNFILE &
sleep 20
URL=$(sed 's#/api/chat##' $RUNFILE)
for i in $(seq 1 30); do curl -s $URL/api/tags >/dev/null && break; sleep 5; done
# one pull at a time across jobs
flock /gpfs2/scratch/nle4/ollama_models/.pull.lock ollama-request pull $MODEL

cd ~/llm-society/B_calculation_debate
export B_GPU=1 OLLAMA_HOST_URL=$URL
~/miniconda3/envs/zapgpt/bin/python run.py $REG $ROUNDS $N $SEED $MODEL
apptainer instance stop "${USER}-${SLURM_JOBID}"
