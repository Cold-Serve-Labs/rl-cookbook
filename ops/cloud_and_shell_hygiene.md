---
doc_id: ops-cloud-shell-hygiene
tier: T4:ENV
arch: [ALL]
obj: [OPS, SERVE]
stage: [PREFLIGHT, TRAIN, SERVE]
versions: "Linux FUSE/overlay containers, GNU tar, bash, huggingface_hub/xet 2026, llama.cpp >= b12973"
reverify_by: 2027-03-01
last_verified: 2026-12-07
---

# Ops Errata (`T4:ENV`) — Cloud GPU, Shell, Cache & Filesystem Hygiene

> **Version-pinned Tier 4 (`T4:ENV`) errata (`reverify_by: 2027-03-01`).** Pod/spend caps, `tar` `uid=0`, `HF_HOME` export, and isolated bundle import are checked automatically by `scripts/rl_runtime_guard.py:check_remote_bundle_and_env` (`RLC-069`, `FACT-OPS-POD-CAP-BUGS`); shell wrapping and GGUF patching items below are manual operational checklists.

---

<a id="cloud-pod-caps"></a>
## 1. Cloud Pod & Spend Guardrails

1. **`MAX_PODS_PER_STAGE = 1` (Zero Silent Retries):** Never let an orchestration script relaunch cloud pods on non-zero exit. A single bug behind a per-pod spend cap burned 7 consecutive H200 boot-and-crash cycles (10–15 min setup overhead each). On non-zero exit: terminate pod, pull logs, fix and prove the fix in local CPU `pytest`, then authorize one fresh launch.
2. **Cumulative Stage Budget Cap:** Enforce a **cumulative** spend and wall-time cap across all retries of a stage, not only per pod. Size wall-time bounds as `measured_setup_min + 1.5 * expected_run_min`.
3. **Minimal PyTorch Training Images:** Do not pull bloated serving OCI images (e.g., `vLLM`) onto PyTorch training pods; separate training images from serving/eval images to cut cold-boot tax and prevent wheel clashes.
4. **Save-Before-Eval Flag (`stage_done.flag`):** Write and verify final adapter weights to persistent storage *before* launching post-training eval scripts so an eval bug never discards a completed training run.

---

## 2. Shell, Cache & Filesystem Traps

1. **`HF_HOME` Subshell Leak (`ENOSPC` on Small `/` Root Disks):** Exporting `HF_HOME=/workspace/hf_cache` inside a child `preflight.sh` does **not** persist into subsequent shell commands, silently filling `/` and crashing mid-download.
   - **Fix:** Export `HF_HOME`, `HF_HUB_CACHE`, `HF_XET_HIGH_PERFORMANCE`, and `UV_CACHE_DIR` directly in the outer command **and** set `os.environ.setdefault(...)` at line 1 of every Python entrypoint before importing `huggingface_hub`.
   - **Xet eviction catch:** When reclaiming cache disk space, delete **`$HF_HOME/xet/`** alongside `models--*` — Xet chunk reconstruction caches survive `models--*` deletion.
2. **FUSE `tar` `chown` Failure (`rc = 2`):** Network/FUSE volume mounts (e.g., `/workspace`) reject `chown 1000:1000`.
   - **Fix:** Pack upload tarballs with normalized `uid=0, gid=0` (`tar --owner=0 --group=0 ...`) and extract with `tar --no-same-owner --no-same-permissions -xzf`. Verified fail-closed by `check_remote_bundle_and_env(tar_path=...)`.
3. **Disconnect-Resilient Exit Codes (`nohup`):** Never run `(wait $BPID || echo $? > rc) &` inside a subshell (`wait` returns 127 immediately because `$BPID` is not a child of the subshell). Wrap the command in one shell:
   ```bash
   nohup bash -c 'set -o pipefail; python3 train.py 2>&1 | tee train.log; rc=${PIPESTATUS[0]}; echo $rc > train.rc; exit $rc' >/dev/null 2>&1 &
   ```
4. **Self-Matching `pkill -f` & Orphaned Local GPU Servers:** Bare `pkill -f vllm` kills the launcher shell itself when the pattern appears in its command line — always bracket the first character (`pkill -f '[v]llm'`). When wrapping local Vulkan/CUDA `llama-server` evals in `timeout`, finish with `pkill -9` and verify clean `ps` exit so busy servers do not leak GiBs of RAM.
5. **Zero-Copy In-Place GGUF Patching:** When modifying a single tensor byte span (e.g., `output.weight` on a 14–23 GB GGUF), patch in-place under `ionice -c 3` with pre/post cosine and SHA-256 readback (~10s, 0 GB copied) instead of rewriting the entire file (~271s I/O stall).
