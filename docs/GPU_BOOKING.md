# GPU booking sheet and rules

One NVIDIA RTX 4070 Ti SUPER is shared by the team. Long rendering and training jobs are strictly serialized through `tools/run_jobs.py`.

## Rules

1. One long job at a time. Do not start a second training or render job while the queue is active.
2. Short interactive tests under five minutes may run outside the queue, but announce them in the team chat first.
3. Queue long jobs before leaving the machine unattended.
4. Do not run rendering and training simultaneously.
5. A job is not reproducible unless its log row includes commit hash, start/end time, duration, and exit code.
6. If a job fails, inspect `jobs/failed/<name>.stdout.log` and `.stderr.log` before retrying.

## Booking template

Copy this table into the team chat or shared sheet:

| Slot | Owner | Job name | Issue | Estimated GPU-h | Command | Status |
| --- | --- | --- | --- | ---: | --- | --- |
| overnight YYYY-MM-DD | name | train-v1-e000 | #29 | 8-16 | `lumen-train configs/train/full.yaml` | queued |

## Queue layout

```text
jobs/
  pending/   # put executable .sh jobs here
  running/   # runner moves the active job here
  done/      # successful jobs
  failed/    # nonzero or interrupted jobs
  log.csv    # append-only queue history
```

## Commands

```bash
# Run every pending job once, in lexical order.
python tools/run_jobs.py --repo-root .

# Keep polling overnight.
python tools/run_jobs.py --repo-root . --watch --poll-seconds 60

# Allow a dirty tree only for local debugging; reproducible runs must be clean.
python tools/run_jobs.py --repo-root . --allow-dirty
```
