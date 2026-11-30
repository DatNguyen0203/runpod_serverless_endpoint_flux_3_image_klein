# FLUX Klein agent handoff

Updated 2026-11-30, Asia/Ho_Chi_Minh. Read [TERRA_PLAN.md](TERRA_PLAN.md) for implementation details and acceptance checks.

**Next action:** Start checkpoint 1 by reproducing the false-success exit code with a stdlib test for a COMPLETED job containing `output.error`. Baseline implementation commit: `180e34c`. See `git log -5 --oneline` for subsequent checkpoints.

| Checkpoint | State | Evidence or next check |
|---|---|---|
| Dashboard smoke test | Passed | Endpoint `ntyh1pb0c5mwx0`, job `0db145a0-ed0c-44c9-8b46-7a313b049293-e2`, RTX 5090, 768 × 768 WebP, FP8. Delay 32.61 s, execution 30.22 s, peak allocated VRAM 17.88 GB. |
| 1. CLI exit codes | Pending | Add failure fixture and run isolated unittest suite. |
| 2. Endpoint identity and logs | Pending | CLI currently calls job-output stream for startup logs. |
| 3. README and runbook | Pending | Check examples against updated CLI. |
| 4. Local health | Pending | Last check used `oib2uz5m50punv`. Dashboard endpoint returned 403 with the then-current key. Leave the earlier queued job alone. |
| 5a. Volume reuse | Awaiting next fresh worker | First worker mounted volume `rju5rnxl59`; handler entered download path for ~24.3 s, then built pipeline in ~3.9 s. |
| 5b. Tokenizer | Unverified | Transformers warned about a regex. Compare token IDs against publisher reference before changing loader. |

**Interruption recovery:** Run `git status -sb` and `git log -5 --oneline`, inspect staged and unstaged diffs, then resume at the first incomplete checkpoint. Update this file in the same commit as each finished slice. For partial work record files touched, exact test command and result, blocker, and the next executable step. Use the commit subject or a previous commit hash as a pointer; Git supplies the current checkpoint hash.

**Prompt for a replacement agent:** “Read docs/HANDOFF.md and docs/TERRA_PLAN.md in the current checkout. Compare them with Git status, recent commits and any uncommitted edits. Continue the first unfinished actionable checkpoint, run its checks, and update the handoff with each small commit.”
