eval "$(command conda 'shell.bash' 'hook' 2> /dev/null)"
conda activate TEST


python SelfMadePotentialSSPD.py --ITERATIONS 5000 --dt 0.00005 --N 200 --THRESHOLD 0.99 --BETA 15. --OUTPUT trajectories/SSPDSelfMadePotential --SEED 15





