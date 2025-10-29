# Stochastic saddle point dynamics

## Installation
The package and all additional packages needed to run the examples can be installed after download via

```bash
pip install -e .
```

## Usage
The example folder provides several subfolders in which it is showcased how the package can be used. The relevant scripts can be identified by the suffix `*SSPD.py`. After changing into the directory `examples/SelfMadePotentialSSPD`, the following command runs one specific example and stores the generated trajectory into `trajectories`:

```bash
python SelfMadePotentialSSPD.py --ITERATIONS 5000 --dt 0.00005 --N 200 --THRESHOLD 0.99 --BETA 15. --OUTPUT trajectories/SSPDSelfMadePotential --SEED 15
```

Some of the example scripts need further parameters which can be obtained by calling

```bash
python *SSPD.py --help
```
