# Repeating the cluster experiments

**Use a machine that can be thrown away.** `setup.sh` needs root and starts a single-node Kubernetes cluster (k3s). It refuses to run unless `REMIT_DISPOSABLE=1` is set.

```
REMIT_DISPOSABLE=1 K3S=/path/to/k3s WORK=/var/tmp/remit ./setup.sh
export REMIT_WORK=/var/tmp/remit REMIT_K3S=/path/to/k3s
python single_runs.py all_sets          # Section 8.2, about 60 minutes
python single_runs.py pool_random       # Section 8.3, first round
python single_runs.py pool_crossed      # Section 8.3, second round
python single_runs.py calibration       # Section 8.4, extra calibration runs
python plan.py                          # shows the calibrated controllers
python end_to_end.py 1                  # Section 8.4, first test, about 80 minutes
python end_to_end.py 2                  # Section 8.4, second test, about 65 minutes
```

The complete planner, with a probe-failure outcome, uses three more steps:

```
python guarded_probes.py                # Section 8.4, guarded probes on the calibration configurations, about 60 minutes
python draw_configurations.py           # writes configs/end_to_end_3.json (included)
python plan.py guarded                  # shows the calibrated controllers
python full_test.py                     # Section 8.4, third test and certificate, about 100 minutes
python full_test.py forced              # Section 8.4, check of the probe-failure branch, about 10 minutes
```

`end_to_end.py` runs the restricted planner of tests 1 and 2. It had no failure outcome and was not told of failures during probes. They were found afterwards from the latency records.

`python test_detection.py` tests the live detection of probe failures without a cluster (about a minute, needs Go). It runs the real load driver and controller loop against a stub service with scripted latency, and includes a failure whose fifth slow second is the last second of settling.

The driver judges the latency record at the end of each phase, and a second can be judged one second after it has ended. The recorded runs of `guarded_probes.py` and `full_test.py` therefore left the last second of a settling phase to the next verdict. `full_test.py` now keeps everything in place for one more second before the controller decides (`HOLD = True`). Set it to `False` to repeat the recorded schedule. `results/cluster_detection_boundary.csv` shows how often a failure finished in that second.

Requirements are listed at the top of `setup.sh`. The load drivers read processor time from the cgroup v1 layout. On a machine with cgroup v2, change `cgroups()` in `testbed.py` and `cpu()` in the two drivers.

## Safety

- The database accepts only one role, from the pod network, with a random password (SCRAM-SHA-256) that `setup.sh` generates and stores as a Kubernetes secret.
- Network policies let only the shop of a stack reach its database. Containers run without root, extra capabilities or service-account tokens.
- `end_to_end.py` sends load only to the cluster's own service addresses.

## What differs from the recorded runs

All other recorded runs used an earlier setup without a database password and without network policies, on an isolated machine. The service, queries, limits and configurations are the same (`configs/`). Guarded probes and the third test were run with the setup in this folder, password and network policies included. In the first experiment no idle period separated consecutive runs, so 13 of 696 runs were discarded for a queue left by the run before and repeated. `single_runs.py` now drains the queue between runs. Seeds of the load and the order of runs differ.

## Data

| File | Content |
| --- | --- |
| `data/runs_all_sets.csv` | 696 runs, every withdrawal set, 24 configurations |
| `data/runs_pool_rounds.csv` | 400 runs with pool capacity set separately from demand |
| `data/calibration_runs.csv` | the runs used to calibrate the end-to-end test, including 360 further runs |
| `data/guarded_probes.csv` | 784 guarded probes on the calibration configurations: alarm, load, failure found live and afterwards |
| `data/test_episodes_1.jsonl`, `data/test_episodes_2.jsonl` | every end-to-end episode of the first two tests, with probe readings and latency by second |
| `data/test_episodes_3.jsonl` | the third test: 125 configurations of each service, the first 24 with every controller |
| `data/forced_failures.jsonl` | the check of the probe-failure branch: demand tripled during the first probe of REMIT |
| `data/plan_3.json` | loss and risks that the planner expected for each controller in test 3 |
