#!/bin/bash
#SBATCH --job-name=BatchGamma
#SBATCH --output=out/PN/Gamma.out
#SBATCH --error=out/PN/Gamma.err
#SBATCH -p common,scavenger
#SBATCH --mem=32G

python preproc.py