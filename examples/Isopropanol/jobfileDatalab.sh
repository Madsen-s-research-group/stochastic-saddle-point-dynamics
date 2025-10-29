#!/bin/bash

#SBATCH -J Propanol
#SBATCH --partition=GPU-l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=48:00:00
#SBATCH --ntasks-per-node=8
#SBATCH --mem=32GB

source ~/packages/miniconda3/bin/activate
conda activate JAX-MACE

python IsopropanolSSPD.py --PATH models/FullModel_Prop0_stagetwo --RESAMPLING_ITERATIONS 5000 --dt 0.00075 --N 200 --THRESHOLD 0.99 --BETA 0.65 --OUTPUT trajectories/beta_065_1 --SEED 1
python IsopropanolSSPD.py --PATH models/FullModel_Prop0_stagetwo --RESAMPLING_ITERATIONS 5000 --dt 0.00075 --N 200 --THRESHOLD 0.99 --BETA 0.65 --OUTPUT trajectories/beta_065_2 --SEED 2
python IsopropanolSSPD.py --PATH models/FullModel_Prop0_stagetwo --RESAMPLING_ITERATIONS 5000 --dt 0.00075 --N 200 --THRESHOLD 0.99 --BETA 0.65 --OUTPUT trajectories/beta_065_3 --SEED 3
python IsopropanolSSPD.py --PATH models/FullModel_Prop0_stagetwo --RESAMPLING_ITERATIONS 5000 --dt 0.00075 --N 200 --THRESHOLD 0.99 --BETA 0.65 --OUTPUT trajectories/beta_065_4 --SEED 4
python IsopropanolSSPD.py --PATH models/FullModel_Prop0_stagetwo --RESAMPLING_ITERATIONS 5000 --dt 0.00075 --N 200 --THRESHOLD 0.99 --BETA 0.65 --OUTPUT trajectories/beta_065_5 --SEED 5


