#!/bin/bash

#SBATCH -J COonCo
#SBATCH --partition=GPU-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=48:00:00
#SBATCH --mem=32GB
#SBATCH --ntasks-per-node=8

source ~/packages/miniconda3/bin/activate
conda activate JAX-MACE

echo $SLURMD_NODENAME

python COonCoSSPD.py --PATH models/COonCo_0_stagetwo --ITERATIONS 5000 --dt 0.005 --N 200 --THRESHOLD 0.99 --BETA 0.5 --OUTPUT trajectories/FCC --STARTING_STRUCTURE StartingStructFCC.xyz --SEED 7


