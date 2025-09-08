#!/bin/bash

#SBATCH --job-name=CCA_SVM
#SBATCH --output=/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity.out
#SBATCH --error=/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity.err
#SBATCH --time=7-00:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=48
#SBATCH --partition=common
#SBATCH --chdir=/hpc/group/coganlab/nanlinshi/subcortical
#SBATCH --array=0-12

# FIX BELOW
module purge
source /hpc/home/ns458/miniconda3/etc/profile.d/conda.sh
conda activate ieeg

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
    stim_sound2sound stim_sound2image stim_sound2text
    stim_image2sound stim_image2image stim_image2text
    stim_text2sound stim_text2image stim_text2text
    )


# VARIANCE=0.8
# N_COMPONENTS=10
# N_PERMUTATIONS=200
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
            > "/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity_${OPTION}_${TRAIN_ROI}_${BAND}_${DATATYPE}.out" \
            2> "/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity_${OPTION}_${TRAIN_ROI}_${BAND}_${DATATYPE}.err"
        echo "Exit code: $?"
    done
done

echo "Completed processing for ROI: ${TRAIN_ROI}"
