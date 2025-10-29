eval "$(command conda 'shell.bash' 'hook' 2> /dev/null)"
conda activate JAX-MACE

#python MüllerBrownSSPD.py --ITERATIONS 5000 --dt 0.00001 --N 200 --THRESHOLD 0.99 --BETA 0.75 --OUTPUT trajectories/SSPDMüllerBrownLowTemperature --A -200 -100 -170 15 --a -1 -1 -6.5 0.7 --b 0 0 11 0.6 --c -10 -10 -6.5 0.7 --x0 1 0 -0.5 -1 --y0 0 0.5 1.5 1 --SEED 5
#python MüllerBrownSSPD.py --ITERATIONS 5000 --dt 0.00001 --N 200 --THRESHOLD 0.99 --BETA 12.5 --OUTPUT trajectories/SSPDMüllerBrownHighTemperature --A -200 -100 -170 15 --a -1 -1 -6.5 0.7 --b 0 0 11 0.6 --c -10 -10 -6.5 0.7 --x0 1 0 -0.5 -1 --y0 0 0.5 1.5 1 --SEED 53

python MüllerBrownSSPD.py --ITERATIONS 30000 --dt 0.000002 --N 200 --THRESHOLD 0.999 --BETA 35.0 --OUTPUT trajectories/SSPDMüllerBrownHighTemperatureTest --A -200 -100 -170 15 --a -1 -1 -6.5 0.7 --b 0 0 11 0.6 --c -10 -10 -6.5 0.7 --x0 1 0 -0.5 -1 --y0 0 0.5 1.5 1 --SEED 53
#python MüllerBrownSSPD.py --ITERATIONS 25000 --dt 0.000002 --N 200 --THRESHOLD 0.999 --BETA 35.0 --OUTPUT trajectories/SSPDMüllerBrownHighTemperature --A -200 -100 -170 15 --a -1 -1 -6.5 0.7 --b 0 0 11 0.6 --c -10 -10 -6.5 0.7 --x0 1 0 -0.5 -1 --y0 0 0.5 1.5 1 --SEED 53





