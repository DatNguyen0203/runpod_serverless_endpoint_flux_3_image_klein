# FLUX Klein agent handoff

Updated 2026-11-30, Asia/Ho_Chi_Minh. Read [TERRA_PLAN.md](TERRA_PLAN.md) for implementation details and acceptance checks.

**Next action:** Prioritize the 1080p cost acceptance section of TERRA_PLAN.md. Production is confirmed batch. Evaluate Bulk Requests using the new TERRA_PLAN.md section, confirm the actual discount, deploy the crop-enabled release, and measure a pilot including full charges. Benchmark evidence is in benchmark_2026-11-30.json. Checkpoint 2 follows. See `git log -5 --oneline` for checkpoint commits.

| Checkpoint | State | Evidence or next check |
|---|---|---|
| Dashboard smoke test | Passed | Endpoint `ntyh1pb0c5mwx0`, job `0db145a0-ed0c-44c9-8b46-7a313b049293-e2`, RTX 5090, 768 × 768 WebP, FP8. Delay 32.61 s, execution 30.22 s, peak allocated VRAM 17.88 GB. |
| 1080p cost | Open | Local handler crop and JPEG decode passed with mocked inference at 1920 × 1080 and 768². API access restored. Live 8-step 1920 × 1088 job took 5.461 s, 16-step took 9.837 s on worker 7mavmnol9awibm. Final 1080p crop verified locally. Idle timeout reduced from 3600 to 5 s, min/max explicitly set 0/1. Full billed cost acceptance pending. |
| 1. CLI exit codes | Complete | Reproduced false-success responses and corrected sync and status exit codes. `python3 -m unittest discover -s tests -p test_runpod_client.py` passed (4 tests). |
| 2. Endpoint identity and logs | Pending | CLI currently calls job-output stream for startup logs. |
| 3. README and runbook | Pending | Check examples against updated CLI. |
| 4. Local health | Passed | Updated key works. Ignored .env targets ntyh1pb0c5mwx0. Health after tests showed no queued or in-progress jobs and no running workers. |
| 5a. Volume reuse | Awaiting next fresh worker | First worker mounted volume `rju5rnxl59`; handler entered download path for ~24.3 s, then built pipeline in ~3.9 s. |
| 5b. Tokenizer | Unverified | Transformers warned about a regex. Compare token IDs against publisher reference before changing loader. |

**Interruption recovery:** Run `git status -sb` and `git log -5 --oneline`, inspect staged and unstaged diffs, then resume at the first incomplete checkpoint. Update this file in the same commit as each finished slice. For partial work record files touched, exact test command and result, blocker, and the next executable step. Use the commit subject or a previous commit hash as a pointer; Git supplies the current checkpoint hash.

**Prompt for a replacement agent:** “Read docs/HANDOFF.md and docs/TERRA_PLAN.md in the current checkout. Compare them with Git status, recent commits and any uncommitted edits. Continue the first unfinished actionable checkpoint, run its checks, and update the handoff with each small commit.”

## Live cost measurements on 2026-11-30

Three jobs were submitted. The first used the requested 1080 height against the older deployed image and failed its divisibility check after 42.421 s including cold model initialization. This test should have used 1088 before deployment of the crop change. Two corrected jobs succeeded at 1920 × 1088, 8 and 16 steps. A locally cropped 8-step sample is outputs/benchmark_1080p_8steps.jpg. Those outputs remain ignored local artifacts.

The API reported cached pipeline load time 42.08 s. It appears on each response but belongs to this worker's initial load, so count it once. At the earlier screenshot rate of $0.00052/s, 8-step execution is $0.00283972 and 16-step execution is $0.00511524. These are estimates using an unconfirmed current rate. Full cold-start, idle, disk and persistent storage costs still require billing evidence. An isolated request with 42.08 s initialization exceeds the ceiling. A burst may amortize that initialization. Under ideal continuous processing at the 8-step measurement, startup plus 5 s final idle would require at least 12 images to get compute alone below $0.005/image. Gaps, retries and storage increase that requirement.

The saveEndpoint partial mutation defaulted workersMax to 3. A subsequent explicit mutation restored workersMin=0 and workersMax=1 alongside idleTimeout=5. Retain explicit worker bounds in future changes. The crop-enabled code remains local and has not been released. Quality acceptance on representative prompts and the total billed price remain open.

Owner confirmed batch production. Researched RunPod Bulk Requests. The advertised discount is up to 30%, with actual tier unverified. At the earlier screenshot rate and full 30% discount, measured 16-step execution projects to $0.003581/image and 8-step to $0.001988/image before other costs. No bulk batch has been submitted or finalized.
