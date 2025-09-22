#!/bin/bash

#SBATCH --job-name=CCA_SVM
#SBATCH --output=/hpc/home/akm87/out/Decode/CCA_SVM_condition.out
#SBATCH --error=/hpc/home/akm87/out/Decode/CCA_SVM_condition.err
#SBATCH --mem=100G
#SBATCH --cpus-per-task=10
#SBATCH --partition=coganlab-gpu,common,scavenger
#SBATCH --chdir=/hpc/home/akm87/scripts/coganlab_PictureNaming/Analysis
#SBATCH --array=0-5

# FIX BELOW
module purge
source ~/.bashrc
conda activate PN


OPTIONS=("(stim)sound2image" "(stim)sound2text" "(stim)image2sound" "(stim)image2text" "(stim)text2sound" "(stim)text2image")


# index to use for selecting ROI pairs and options
IDX=${SLURM_ARRAY_TASK_ID}
# OPTION=${OPTIONS[$IDX]} # allways going through options
OPTION="stim"

# if using multiple ROIs, make sure to keep the order consistent
# e.g., sound2image and image2sound should use the same ROIs
# TRAIN_ROI and TEST_ROI should be in the same order as OPTIONS
TRAIN_ROI=(stim_sound_LS stim_sound_LS stim_image_LS stim_image_LS stim_text_LS stim_text_LS)
TEST_ROI=(stim_image_LS stim_text_LS stim_sound_LS stim_text_LS stim_sound_LS stim_image_LS)
TRAIN=${TRAIN_ROI[$IDX]}
TEST=${TEST_ROI[$IDX]}

# If using single ROIs, just set TRAIN and TEST directly
# OPTION="(stim)sound2text"
# TRAIN=SM_common_AIT
# TEST=SM_common_AIT

# DECODE_TYPES=(spatiotemporal sliding_window)
DECODE_TYPES=(sliding_window)

# VARIANCE=0.8
N_COMPONENTS=10
N_PERMUTATIONS=300
# N_FOLDS=10
# Use SLURM_ARRAY_TASK_ID to pick the combo


echo "Job ID: ${SLURM_JOB_ID}"
echo "Array Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Train ROI: ${TRAIN}"
echo "Test ROI: ${TEST}"
echo "Option: ${OPTION}"

for DECODE_TYPE in "${DECODE_TYPES[@]}"; do
    echo "Processing: ${TRAIN} -> ${TEST} (Decode type = ${DECODE_TYPE}, option = ${OPTION})"

    python condition_decode.py \
        --option "${OPTION}" \
        --decode_type "${DECODE_TYPE}" \
        --train_roi "${TRAIN}" \
        --test_roi "${TEST}" \
        --n_components "${N_COMPONENTS}" \
        --n_permutations "${N_PERMUTATIONS}" \
        --n_jobs 45 \
        > "/hpc/home/akm87/out/Decode/condition-CCA_SVM_${OPTION}_${TRAIN}_${TEST}_${DECODE_TYPE}.out" \
        2> "/hpc/home/akm87/out/Decode/condition-CCA_SVM_${OPTION}_${TRAIN}_${TEST}_${DECODE_TYPE}.err"

    echo "Exit code: $?"
done

echo "Completed processing for ROI pair: ${TRAIN} -> ${TEST}"
        # --use_musc \
