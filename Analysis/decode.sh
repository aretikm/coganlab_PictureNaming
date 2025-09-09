#!/bin/bash

#SBATCH --job-name=CCA_SVM
#SBATCH --output=/hpc/home/akm87/out/Decode/CCA_SVM.out
#SBATCH --error=/hpc/home/akm87/out/Decode/CCA_SVM.err
#SBATCH --mem=100G
#SBATCH --cpus-per-task=48
#SBATCH --partition=coganlab-gpu,common,scavenger
#SBATCH --chdir=/hpc/home/akm87/scripts/coganlab_PictureNaming/Analysis
#SBATCH --array=1-12

# FIX BELOW
module purge
source ~/.bashrc
conda activate PN

# ROI list
ROIS=(
    stim_sound_LS stim_image_LS stim_text_LS
    sound_SM_AIT image_SM_AIT text_SM_AIT
    sensory_sound sensory_image sensory_text
    SM_common_AIT SM_all_AIT
    occipital vwfa
)

DECODE_TYPES=(spatiotemporal)

# loop through and run on 
TRAIN_EPOCH=('stim_sound_LS', 'stim_image_LS', 'stim_text-LS')
TEST_EPOCH=('stim_sound_LS', 'stim_image_LS', 'stim_text_LS')

TRAIN_ROI=()


# BIDS_ROOT="/cwork/ns458/BIDS-1.4_Phoneme_sequencing/BIDS"
# BANDS=('highgamma')
# DATATYPES=('phoneme')

OPTIONS=(
    "(stim)sound2sound" "(stim)sound2image" "(stim)sound2text"
    "(stim)image2sound" "(stim)image2image" "(stim)image2text"
    "(stim)text2sound" "(stim)text2image" "(stim)text2text"
    )


# VARIANCE=0.8
N_COMPONENTS=10
N_PERMUTATIONS=300
# N_FOLDS=10

# # Get the train ROI for this job
TRAIN_ROI=${ROIS[$SLURM_ARRAY_TASK_ID]}

echo "Job ID: ${SLURM_JOB_ID}"
echo "Array Task ID: ${SLURM_ARRAY_TASK_ID}"
echo "Train ROI: ${TRAIN_ROI}"

# Run  analysis for this ROI
for DECODE_TYPE in "${DECODE_TYPES[@]}"; do
    for OPTION in "${OPTIONS[@]}"; do
        echo "Processing: ${TRAIN_ROI} -> all ROIs (Decode type = ${DECODE_TYPE}, option = ${OPTION})"

        python cca_decode.py \
            --option "${OPTION}" \
            --decode_type "${DECODE_TYPE}" \
            --train_roi "${TRAIN_ROI}" \
            --test_rois "${ROIS[@]}" \
            --n_components "${N_COMPONENTS}" \
            --n_permutations "${N_PERMUTATIONS}" \
            --n_jobs 45 \
            > "/hpc/home/akm87/out/Decode/CCA_SVM_${OPTION}_${TRAIN_ROI}_${DECODE_TYPE}.out" \
            2> "/hpc/home/akm87/out/Decode/CCA_SVM_${OPTION}_${TRAIN_ROI}_${DECODE_TYPE}.err"
        echo "Exit code: $?"
    done
done

echo "Completed processing for ROI: ${TRAIN_ROI}"
