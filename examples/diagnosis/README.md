# Diagnosis examples

Three small files to copy from when you add a reader or a probe, one script that shows how a plugin gets
plugged in, and one that runs the whole analysis loop on a validate row. The long explanation is in
`notes/analysis-agent-guide.zh-CN.md`, and the protocols are in `docs/development/diagnosis-extensions.md`.

| File | What it is | Copy it to |
|---|---|---|
| `train_wait_reader.py` | Reader. For each idle training step, the groups it was still waiting on, with when each was admitted and finished, and on which instances. Reads only `request` and `train`. | `workflow/analysis/experiments/readers/` |
| `solo_finish_reader.py` | Reader. For each idle step, when its slowest request would have finished alone, and how much earlier the step could have started. Needs `instance_detail`. | `workflow/analysis/experiments/readers/` |
| `ready_backlog_probe.py` | Probe. Counts finished groups waiting for their siblings, groups ready and requests in flight, at every consume and publish. Writes `probe/ready_backlog`. | `workflow/analysis/experiments/probes/` |
| `how_it_plugs_in.py` | Not a plugin. Writes a probe file and a reader file into a temporary scratch directory and prints what changed in the program after each step, so you can see how a plugin gets plugged in. The explanation is in `notes/plugin-walkthrough.zh-CN.md`. | stays here |
| `run_example.py` | Re-runs one row, checks it matches, runs the readers you name and prints where the hypothesis tree stands. | stays here |

The copy goes into the analysis agent's scratch directory, which is gitignored, and the analysis scripts
load whatever is in it. Nothing in `srl/` changes. A plugin that proves worth keeping is moved into
`srl/diagnosis/` by a person, and `workflow/_shared/PERMISSIONS.md` says when. The examples here are not
meant to be built in.

## Run it

```bash
export SIMRL_ENV_HOME=<the directory that holds env/>
source $SIMRL_ENV_HOME/env/simrl.sh

# From the main checkout. `run` prints "workspace: running on <fingerprint>", the fingerprint the rows record under `code`.
python workflow/_shared/scripts/workspace run root -- python workflow/validate/experiments/smoke.py
# writes outputs/simulate/validate_smoke/summary.json

mkdir -p workflow/analysis/experiments/readers workflow/analysis/experiments/probes
cp examples/diagnosis/train_wait_reader.py examples/diagnosis/solo_finish_reader.py workflow/analysis/experiments/readers/
cp examples/diagnosis/ready_backlog_probe.py workflow/analysis/experiments/probes/

# The row can be re-run only on code with the same fingerprint, so do not edit `srl/` between the two commands.
python workflow/_shared/scripts/workspace run root -- python examples/diagnosis/run_example.py \
    --summary outputs/simulate/validate_smoke/summary.json \
    --out /tmp/diagnosis_example \
    --readers train_wait solo_finish --probes ready_backlog

rm workflow/analysis/experiments/readers/train_wait_reader.py workflow/analysis/experiments/readers/solo_finish_reader.py \
   workflow/analysis/experiments/probes/ready_backlog_probe.py      # scratch, delete when done
```

`smoke.py` exits 1 on purpose. Its treatment arm is identical to the control, which the
`treatment_differs` gate exists to catch, and the control row it writes is the one this loop diagnoses.
