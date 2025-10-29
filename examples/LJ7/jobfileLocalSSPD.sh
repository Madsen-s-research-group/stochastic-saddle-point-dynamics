eval "$(command conda 'shell.bash' 'hook' 2> /dev/null)"
conda activate JAX-MACE

python LJ7SSPD.py --ITERATIONS 5000 --dt 0.001 --N 200 --THRESHOLD 0.99 --BETA 0.125 --OUTPUT trajectories/SSPDLJ7_1_resampling --SEED 1
python LJ7SSPD.py --ITERATIONS 5000 --dt 0.001 --N 200 --THRESHOLD 0. --BETA 0.125 --OUTPUT trajectories/SSPDLJ7_1_noresampling --SEED 1








