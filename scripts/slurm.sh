#!/bin/bash
# SLURM template: all DiscoLoop runs in ONE job on one GPU (runs scripts/run_all.sh).
#
# 1. Edit the #SBATCH lines below for your cluster (uncomment partition/account/qos if
#    your cluster needs them; `sinfo` lists the partitions).
# 2. On the login node, from the repo root: `uv sync`
# 3. Submit from the repo root:
#      sbatch scripts/slurm.sh                                   # every config, seeds 0 1
#      sbatch scripts/slurm.sh configs/symbolic/*.yaml           # only these configs
#      sbatch --export=ALL,SEEDS="0 1 2",PARALLEL=8 scripts/slurm.sh
#
# Follow the job with `squeue --me` and `tail -f results/slurm_discoloop_<jobid>.out`.
# If the job hits its time limit, resubmit the same command: finished runs are skipped.
#
#SBATCH --job-name=discoloop
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=results/slurm_%x_%j.out
##SBATCH --partition=<your_gpu_partition>
##SBATCH --account=<your_account>
##SBATCH --qos=<your_qos>

cd "${SLURM_SUBMIT_DIR:-.}"
export PATH="$HOME/.local/bin:$PATH"  # where the uv installer puts uv
exec bash scripts/run_all.sh "$@"
