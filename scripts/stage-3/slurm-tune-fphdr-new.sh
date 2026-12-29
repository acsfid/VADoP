#!/bin/bash
#SBATCH --job-name=dmnhut        # Human-readable job name shown in the queue
#SBATCH --output=logs/%x_%j.out       # Stdout for this job (%x=job name, %j=job id)
#SBATCH --error=logs/%x_%j.err        # Stderr for this job
#SBATCH --nodes=1                     # Keep the run on a single node
#SBATCH --ntasks=1                    # Launch one task/process
#SBATCH --cpus-per-task=16             # Reserve CPU workers for dataloading and Python overhead
#SBATCH --gres=gpu:1
#SBATCH --mem=24G                     # Host RAM for the job
#SBATCH --time=48:00:00               # Wall-clock limit before Slurm terminates the job

# This wrapper prepares the environment, asks a site-specific helper to pick
# a GPU with enough free VRAM, starts lightweight GPU monitoring, and then
# delegates the actual training command to scripts/stage-2/overfit-test.sh.

# --- CONFIGURATION ---
# Minimum free VRAM required by /usr/local/bin/gpu_check.sh, in MB.
# Keep this aligned with the actual model + batch-size footprint.
REQUIRED_VRAM=24000

# --- ENVIRONMENT SETUP ---
module clear -f
# module load shared python312        # Optional if cluster modules are required

# Ensure log targets exist before Slurm or helper commands try to write there.
mkdir -p logs

# Activate the project virtualenv from the repository root.
source .venv/bin/activate

# --- GPU ALLOCATION HELPER (REQUIRED) ---
# Let the site helper choose the GPU rather than inheriting a stale binding.
unset CUDA_VISIBLE_DEVICES

# Ask the helper to find a GPU with enough free VRAM for this job.
CHECK_OUT=$(/usr/local/bin/gpu_check.sh "$REQUIRED_VRAM" "$SLURM_JOB_ID")
EXIT_CODE=$?

if [ $EXIT_CODE -eq 10 ]; then
    # This only exits cleanly. Automatic requeue still depends on cluster-side
    # Slurm policy or an explicit `scontrol requeue` / `#SBATCH --requeue`.
    echo "Not enough VRAM, exiting without starting training..."
    echo "$CHECK_OUT"
    exit 0
elif [ $EXIT_CODE -eq 11 ]; then
    echo "Fatal Error: Could not find GPU after retries."
    echo "$CHECK_OUT"
    exit 1
fi

BEST_GPU=$CHECK_OUT
echo "Job $SLURM_JOB_ID started on GPU: $BEST_GPU"

# --- PRIVATE MPS SERVER SETUP ---
# Reserve private MPS directories per job to avoid collisions if MPS is used.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps-job$SLURM_JOB_ID
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-mps-log-job$SLURM_JOB_ID

# Recreate the directories in case a previous run left stale state behind.
rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

# Bind the training process to the GPU selected by the helper.
export CUDA_VISIBLE_DEVICES=$BEST_GPU

# --- RUN YOUR CODE ---
# Keep a small breadcrumb trail in the job log for debugging.
echo "Current working directory: $(pwd)"
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

# --- MONITORING START ---
# Log GPU memory and utilization once per second while training runs.
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv -l 1 > gpu_usage_log.csv &
MONITOR_PID=$!
# --- MONITORING END ---

# The actual training command lives in the sibling script below.
export WANDB_API_KEY=${WANDB_API_KEY}
just exp-3

# Stop the background monitor after training finishes.
kill $MONITOR_PID

# sbatch scripts/stage-3/slurm-tune-fphdr-new.sh
