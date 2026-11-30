# FLUX Klein CLI fixes and deployment verification

Start with [HANDOFF.md](HANDOFF.md) for current progress. The dashboard smoke test passed. The deliverables here are a reliable local CLI, accurate operational guidance, and evidence about the remaining deployment questions. Work through the checkpoints independently so another agent can take over after any commit.

## 1. Make command exit codes reflect the job result

In `scripts/runpod_client.py`, inspect `report`, `cmd_run`, and `cmd_status`. Keep image decoding, URL reporting, CLI arguments, and watch timeouts compatible. Share the result evaluation for synchronous runs and status checks. A nonempty top-level error, a failed terminal status, or a nonempty dictionary `output.error` must yield a nonzero process exit. Print the actionable error once, without dumping image data. If a synchronous call returns a pending job ID, show the status command and clearly indicate that completion is pending. Preserve successful asynchronous submission of a queued job.

Add targeted offline tests in `tests/test_runpod_client.py` using stdlib unittest. Exercise the command entry points with mocked RunPod responses. Isolate the environment with a temporary `ENV_FILE` before importing the CLI, fake credentials, and a temporary output directory. Cover these cases:

| Response | Expected behavior |
|---|---|
| COMPLETED with an inline image | Sync and status exit zero and save the decoded bytes |
| COMPLETED with an S3 URL | Both exit zero and report the URL |
| COMPLETED with output.error | Both exit nonzero and display the handler error |
| FAILED with a top-level error, CANCELLED, TIMED_OUT | Both exit nonzero |
| IN_QUEUE followed by COMPLETED | Async submission succeeds immediately. Status watch polls and returns the final outcome |

Run `python3 -m unittest discover -s tests -p 'test_runpod_client.py'`. Record the result in the handoff. Suggested commit subject is `Fix CLI result handling and cover error responses`.

## 2. Make endpoint identity and worker logs clear

In `scripts/runpod_client.py`, use the endpoint already resolved by `_config()` for a short stderr message before health, status, and logs operations. Print it once per invocation, including during watch. Preserve the JSON body on health stdout. For 403 errors, show the target ID and suggest checking key access and shell overrides. Never echo a key, Authorization header, or full dotenv file.

Keep `logs <job_id>` recognizable to existing callers. Make the default action for this image handler print the console path to the endpoint's Workers and Logs views, with the endpoint and job IDs for correlation. Explain the change in help and docs. Inventory uses of `--once`, `--interval`, and `--timeout` before changing their behavior. If job-output streaming is retained for compatibility, explicitly label it as such, handle the documented JSON response shape, and test it independently. This handler returns a single result. Its startup prints go to console worker logs. See the [RunPod operation reference](https://docs.runpod.io/serverless/endpoints/operation-reference) and [worker logging guide](https://docs.runpod.io/serverless/development/logs).

Extend the offline tests. Verify that an exported endpoint ID overrides the value in the temporary dotenv, stderr names the same ID used for the request, health stdout parses as JSON, dummy credentials never appear, and worker-log guidance returns promptly without polling an unstaged job. Check `python3 scripts/runpod_client.py logs --help` against the implemented behavior. Commit the tested CLI change with a handoff update.

## 3. Align the operating instructions

Update the CLI examples in `README.md` and Step 11 and Troubleshooting in `docs/RUNBOOK.md`. Document the revised exit codes, console logs, and effective endpoint ID. Replace claims that queue or worker counts alone prove the cause with a short sequence: match IDs, inspect Requests, inspect Workers/system logs for placement and startup, then inspect application logs for pipeline readiness. Explain that an idle endpoint with zero minimum workers can receive an asynchronous request. Remove the advice to automatically cancel and resubmit. Keep the observed 5090 measurements labeled as a single run. The reported 3.9 s pipeline build excludes the preceding download step.

Check all examples against CLI help and search both documents for stale references to SSE stdout, automatic resubmission, or idle/ready counts as capacity slots. Run the offline tests and `git diff --check`. Commit the documentation with its handoff update.

## 4. Verify local access without creating a GPU job

Check the effective local endpoint ID without printing secrets. Set only the endpoint ID in the existing ignored local configuration if needed. Preserve its other settings and account for an exported shell override. The intended target is `ntyh1pb0c5mwx0`. Run `python3 scripts/runpod_client.py health`. Acceptance requires that ID on stderr, a successful response, and valid health JSON on stdout. If access returns 403, record the status and endpoint in the handoff. The owner can provision a suitable key directly in their local environment. A secret should never enter Git or a chat transcript. Record the verification result in its own checkpoint. Do not cancel the earlier job on the other endpoint.

## 5. Gather follow-up evidence during normal use

- **Volume reuse.** On the next naturally occurring fresh worker, record worker ID, time, volume mount, and the first model-discovery log. Look for `model found at /runpod-volume/flux-3-image-klein` followed by pipeline readiness. A second request on the same warm worker cannot establish cross-worker persistence. If download recurs, inspect mount ID, resolved path, and required entries in `_model_ready` before changing download behavior.
- **Tokenizer warning.** Record the exact model/tokenizer revision and pinned library version. Compare token IDs from the deployed tokenizer with the model publisher's reference tokenizer for ordinary text, punctuation, and multilingual prompts using identical special-token settings. If the reference is unavailable, record that limitation. If a reproducible mismatch affects this loader, propose the smallest loader-specific fix and preserve the failing input as a regression case. A warning alone is insufficient evidence to switch tokenizer behavior.
- Record each observation separately. CLI work can finish while these checks await a fresh worker or a reference. A deployment change would be a separate decision supported by the results.

## Checkpoint practice for Terra and DeepSeek

At the start of each work session, read the handoff and inspect `git status -sb`, `git log -5 --oneline`, `git diff`, and `git diff --cached`. An interrupted session may have left useful edits ahead of the handoff. Reconcile those edits and rerun the named check before continuing.

Update the handoff as soon as a test reproduces a bug, a verification passes, or a blocker appears. Commit each independently reviewable slice with its tests and handoff entry. Split a long checkpoint at a reproducible test or another coherent stopping point. If a limit is close, save a clearly labeled WIP checkpoint that names any failing test and the exact next action. Stage explicit project files and inspect the staged diff. Keep secrets, raw logs, and generated images out of commits.

A local commit is sufficient for agents sharing this checkout. For another machine, transfer the checkpoint branch through the user's chosen Git workflow. Pushing main or a version tag triggers the image workflow. The CLI and documentation checkpoints require no image release.

## 1080p cost acceptance

Target one usable 1920 × 1080 image for at most $0.005. Evaluate isolated cold requests and back-to-back bursts separately until the owner specifies production traffic. A passing burst average applies only to that burst size and cadence. If each individual request has a hard ceiling, report the highest individual cost too.

On 2026-11-30 the endpoint had zero minimum workers, one maximum worker, a 3,600 s idle timeout, a 40 GB container disk and a 50 GB network volume. At the dashboard's displayed $0.00052/s, nine billed worker seconds cost $0.00468 and ten cost $0.00520. A fully used idle hour costs $1.872 by itself. Confirm the effective GPU rate with each billing sample. Set the shortest supported idle timeout appropriate to the workload before a paid test. For a burst, have the next requests ready before the first finishes. Record startup and shutdown cost once per worker lifetime.

Use the image built from the 1080p crop change and submit `test_input_1080p.json` to the verified endpoint. It renders 1920 × 1088 and crops four rows from the top and bottom. Start at 16 steps, JPEG quality 90, FP8, one image and no upsampler. Decode the returned file and check actual dimensions and visual quality. The previous 768² job is a routing check only. If compute is too high, compare 12 and 8 steps using the same seeds and representative prompts. Reject quality regressions. Evaluate a second GPU by measured cost per accepted image only after establishing the first baseline.

Record release, job and worker IDs, GPU, rate, steps, request cadence, image count, failures, and start/stop times. Use attributable RunPod billing totals over the same window. Divide compute (all workers, including failed attempts and idle), container disk, prorated volume, and any output storage/transfer charges by the number of accepted 1080p images. Keep a separate compute-only figure. For a volume kept between sessions, allocate its full period cost across actual period output. At the documented standard $0.07/GB-month, 50 GB costs about $3.50/month, or $0.0035/image at 1,000 accepted images/month. Use actual charges and output volume for acceptance. Avoid double-counting overlapping startup and job timers. Record the benchmark budget before starting paid experiments. Pricing details are in the [RunPod billing guide](https://docs.runpod.io/serverless/pricing).

## Bulk Requests for confirmed batch production

Owner confirmed batch production on 2026-11-30. Evaluate RunPod Bulk Requests as the primary production path. The [official batch guide](https://docs.runpod.io/serverless/batch-jobs) describes dedicated workers, discounted GPU-dependent rates, multi-hour latency and best-effort scheduling within 24 hours. The console advertises up to 30%. Confirm the account's effective discount through a pilot's charges.

Prepare a JSON array of ordinary input objects. POST it to /batch, then POST /batch/{id}/finalize to start processing. Poll the summary and paginate /batch/{id}/requests. Check both request status and output.error. The current handler returns errors in output. Use unique seeds and record input-to-result mapping. CLI bulk support is still pending.

At the earlier assumed $0.00052/s rate, full 30% compute discount would yield $0.001988/image at the measured 8-step runtime and $0.003581/image at 16 steps. Preserve 16 steps in the quality baseline. Compare against 8 steps with varied prompts and approved image quality. Those estimates exclude other charges and assume the same GPU and speed. Verify actual worker rate, accepted image count and invoice cost before claiming the $0.005 target. Include the 50 GB volume's period cost divided by actual period output.

Before a paid pilot, deploy the exact-1080p crop or explicitly submit 1088 and crop outputs. Use a small pilot, then a 100-image batch across representative prompts once the pilot succeeds. Record all worker startup, compute, storage and failure charges. Finalize only once and persist its ID immediately for cross-agent monitoring. The current one-worker limit for regular traffic does not establish the number of dedicated bulk workers.
