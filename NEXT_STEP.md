# When you get home

Phase 0 is running on Vast.ai instance **63705926** (RTX 3090, $0.179 GPU + ~$0.04 disk = $0.22/hr).

Expected completion: ~60–90 min from launch. When it finishes:

- The container stops the GPU on its own → GPU billing ends automatically.
- Only ~$0.015/hr disk cost continues until you destroy the instance.
- Backup safety-stop is scheduled on this Mac at +4h.

## What to run when you want to wrap up

```bash
cd /Users/amm/oss/platos-key-dark-memories
bash scripts/fetch_and_destroy.sh
```

That script:

1. Starts the instance back up if it was stopped.
2. SCPs `results/` + logs into `vast_results/`.
3. Prints exit code, pretty-prints the JSONs.
4. Asks before destroying the instance.

## Manual commands if you need them

- `vastai show instance 63705926` — current state + $/hr
- `vastai stop instance 63705926` — pause GPU billing (storage still accrues)
- `vastai destroy instance 63705926` — delete instance (0 ongoing cost)
- `ssh -i ~/.ssh/hermes_vastai -p <port> root@<host>` — manual inspect

## If something looks wrong

- Tail the live log on the instance: `ssh ... tail -f /workspace/vast_run.log`
- `scripts/vast_run.sh` on disk is exactly what's being executed.
