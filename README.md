# REMIT: code and data

Reproduces the results of "When Are Individual Tests Enough? Risk-Constrained Withdrawal of Interacting Mitigations in Cloud Systems".

## Quick check (about a minute)

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt        # Python 3.13; a C compiler with OpenMP is also needed
python check.py
```

`check.py` tests the simulator's failure counter, the label error, the certificate, the planner (on the cluster too, with its probe-failure branch) and the recorded cluster runs. `cluster/test_detection.py` tests the live detection of probe failures and needs Go. Or use the `Dockerfile`, which fixes the Python and compiler versions.

## Full study

```
./run.sh                # everything, about 45 minutes on two cores
./run.sh 03 08          # chosen steps; later steps need the output of earlier ones
```

| Script in `experiments/` | Produces | Section | Time |
| --- | --- | --- | --- |
| `01_scenarios.py` | scenarios, safety labels, interaction counts, label check | 7.1 to 7.3 | 19 min |
| `02_controllers.py` | all controllers, paired differences | 7.4, 7.5 | 7 min |
| `03_assurance.py` | certification, abstention, drift | 7.7 | 5 min |
| `04_telemetry.py` | value of joint probes and of the right telemetry | 7.5 | 3 min |
| `05_feedback.py` | feedback under the same constraint, horizon and accounting; check of the exposure formula | 7.6 | 9 min |
| `06_theory.py` | analytical study, sequential test, solver size | 4 to 6 | 2 min |
| `07_cluster.py` | analysis of the recorded cluster runs | 8 | 1 min |
| `08_figures.py` | Figures 2 to 7, with plain Matplotlib | | 1 min |

Running 02, 03 and 07 from a clean copy reproduced every table they write, up to rounding in the sixteenth digit. Scripts 04 and 06 are unchanged since the previous version, where they were checked in the same way.

Tables go to `results/`, figures to `figures/` and scenario data to `data/`. The tables behind the paper are included in `results/`. The scenario data (about 6 MB) are included too, so that `02` to `08` can run without `01`. Seeds are fixed. Results can differ in the last digits with another compiler or library version.

`remit/core.py` holds the planner, the controllers and the episode simulation, `remit/sim.c` the simulator, `remit/learned.py` the learned baseline and `remit/analytic.py` the solver for the analytical study.

## Correction to the first simulator

The first version restarted the count of slow seconds at the start of every probe, settling and feedback window, so a violation that crossed a boundary could be missed. The count is now part of the state carried between phases (`c1` and `c2` in `remit/sim.c`), and `check.py` covers it. All simulation results were rerun.

## Correction to the certificate

An earlier version of `03_assurance.py` divided the label error by the observed share of scenarios that pass the screen. It now uses an exact one-sided lower confidence bound (error 0.01) and tests policies at 0.04 (`certificate_pvalue` in `remit/core.py`). The certification sample `cert2` was drawn after this split had been fixed. `results/certification.csv` also has the older sample `cert` under the new rule.

## Cluster experiments

`cluster/data/` has every recorded run, and `07_cluster.py` needs nothing else. To repeat the runs see `cluster/README.md`.
