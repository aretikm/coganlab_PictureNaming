#!/bin/bash
#SBATCH --job-name=BatchGamma_%a
#SBATCH --output=/hpc/home/akm87/out/Gamma_%a.out
#SBATCH --error=/hpc/home/akm87/out/Gamma_%a.err
#SBATCH -p common,scavenger
#SBATCH --mem=32G
#SBATCH -c 10
#SBATCH --array=80-110


cd /hpc/home/akm87/scripts/coganlab_PictureNaming/Preprocessing
python preproc.py