#!/bin/bash

#SBATCH --job-name=connectivity
#SBATCH --output=/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity.out
#SBATCH --error=/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity.err
#SBATCH --time=7-00:00:00
#SBATCH --mem=100G
#SBATCH --cpus-per-task=48
#SBATCH --partition=common
#SBATCH --chdir=/hpc/group/coganlab/nanlinshi/subcortical
#SBATCH --array=0-24%25

# FIX BELOW
module purge
source /hpc/home/ns458/miniconda3/etc/profile.d/conda.sh
conda activate ieeg

# ROI list
ROIS=(
  IFGl IFGr
  INSl INSr 
  IPLl IPLr
  ITGl ITGr 
  MFGl MFGr 
  MTGl MTGr
  PhGl PhGr 
  PoGl PoGr
  PrGl PrGr 
  SFGl SFGr
  SPLl SPLr 
  STGl STGr
  pSTSl pSTSr
)

# loop through and run on 
TRAIN_EPOCH=('stim_sound_LS', 'stim_image_LS', 'stim_text-LS')
TEST_EPOCH=('stim_sound_LS', 'stim_image_LS', 'stim_text_LS')

TRAIN_ROI=()


# BIDS_ROOT="/cwork/ns458/BIDS-1.4_Phoneme_sequencing/BIDS"
# BANDS=('highgamma')
# DATATYPES=('phoneme')

# OPTIONS=('encode2encode' 'encode2planning' 
#          'encode2execution' 'encode2feedback' 
#          'planning2planning' 'planning2execution' 
#          'planning2feedback' 'execution2execution' 
#          'feedback2execution' 'feedback2feedback')


# VARIANCE=0.8
# N_COMPONENTS=10
# N_PERMUTATIONS=200
# N_FOLDS=10

# # Get the train ROI for this job
# TRAIN_ROI=${ROIS[$SLURM_ARRAY_TASK_ID]}

# echo "Job ID: ${SLURM_JOB_ID}"
# echo "Array Task ID: ${SLURM_ARRAY_TASK_ID}"
# echo "Train ROI: ${TRAIN_ROI}"

# # Run connectivity analysis for this ROI
# for BAND in "${BANDS[@]}"; do
#     for DATATYPE in "${DATATYPES[@]}"; do
#         for OPTION in "${OPTIONS[@]}"; do
#             echo "Processing: ${TRAIN_ROI} -> all ROIs (band=${BAND}, datatype=${DATATYPE}, option=${OPTION})"

#             python src/connect.py \
#                 --option "${OPTION}" \
#                 --bids_root "${BIDS_ROOT}/derivatives/decoding(ROI)" \
#                 --train_roi "${TRAIN_ROI}" \
#                 --test_rois "${ROIS[@]}" \
#                 --band "${BAND}" \
#                 --datatype "${DATATYPE}" \
#                 --variance "${VARIANCE}" \
#                 --n_components "${N_COMPONENTS}" \
#                 --n_permutations "${N_PERMUTATIONS}" \
#                 --n_jobs 45 \
#                 --n_folds "${N_FOLDS}" \
#                 > "/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity_${OPTION}_${TRAIN_ROI}_${BAND}_${DATATYPE}.out" \
#                 2> "/hpc/group/coganlab/nanlinshi/subcortical/logs/connectivity_${OPTION}_${TRAIN_ROI}_${BAND}_${DATATYPE}.err"
#             echo "Exit code: $?"
#         done
#     done
# done

echo "Completed processing for ROI: ${TRAIN_ROI}"
