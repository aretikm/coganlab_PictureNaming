#!/bin/bash

#SBATCH --job-name=CTGM
#SBATCH --output=/hpc/home/akm87/out/Decode/CTGM_%a.out
#SBATCH --error=/hpc/home/akm87/out/Decode/CTGM_%a.err
#SBATCH --mem=32G
#SBATCH --cpus-per-task=16
#SBATCH --partition=coganlab-gpu,common,scavenger
#SBATCH --chdir=/hpc/home/akm87/scripts/coganlab_PictureNaming/Decoding
#SBATCH --array=0-5

# One array task per ROI (bash arrays are 0-indexed, so --array=0-5).
# Maps only:      N_PERM=0   (default)
# Add nulls later: sbatch --export=ALL,N_PERM=200 ctgm_epochs.sh
#   (existing maps are reused; only the nulls are computed)

module purge
source ~/.bashrc
conda activate PN

ROIS=(
    SM_common_AIT
    SM_sound_AIT
    SM_image_AIT
    sensory_sound_AIT
    sensory_image_AIT
    motor_common_AIT
)
N_PERM=${N_PERM:-0}
ROI=${ROIS[$SLURM_ARRAY_TASK_ID]}

echo "Job ID: ${SLURM_JOB_ID}  Task: ${SLURM_ARRAY_TASK_ID}  ROI: ${ROI}  N_PERM: ${N_PERM}"

python -u ctgm_epochs.py \
    --rois "${ROI}" \
    --n-perm "${N_PERM}" \
    --n-jobs "${SLURM_CPUS_PER_TASK}"

echo "Exit code: $?"
