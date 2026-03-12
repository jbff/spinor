# AutoDJ Optimizations Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Improve performance and user feedback by implementing multithreaded scanning and detailed progress reporting in spin mode.

**Architecture:** Use `concurrent.futures.ThreadPoolExecutor` for scanning and introduce a progress callback or direct logging in the mixing engine.

**Tech Stack:** Python, `concurrent.futures`, `tqdm` (optional, will stick to standard prints for simplicity as requested).

---

### Task 1: Multithreaded Scanner

**Files:**
- Modify: `autodj/scanner.py`
- Modify: `autodj/cli.py`

**Step 1: Implement ThreadPoolExecutor in Scanner**
Update `Scanner.scan_directory` to use `ThreadPoolExecutor` to map `analyze` across files.
Ensure it prints progress as files are completed (e.g., `[n/total] Analyzed: filename`).

**Step 2: Update CLI for Scan**
Add `--threads` argument to the `scan` command.
Default to `os.cpu_count()`.

**Step 3: Verify with tests**
Run `pytest tests/test_scanner.py` and verify speedup with a small directory if possible.

**Step 4: Commit**
```bash
git add autodj/scanner.py autodj/cli.py
git commit -m "perf: implement multithreaded scanning"
```

### Task 2: Progress Output in Spin Mode

**Files:**
- Modify: `autodj/engines/pydub_engine.py`
- Modify: `autodj/cli.py`

**Step 1: Add progress prints to PydubAudioEngine**
In `mix`, add print statements for:
- "Processing track [n/total]: [filename]"
- "  - Time-stretching to [target] BPM..." (only if stretching)
- "  - Loading and normalizing..."
- "  - Applying [duration]s crossfade..."

**Step 2: Update CLI for Spin**
Add a summary before mixing: "Starting mix generation for [n] tracks..."

**Step 3: Verify with manual run**
Run `python -m autodj.cli spin ...` and observe the output.

**Step 4: Commit**
```bash
git add autodj/engines/pydub_engine.py autodj/cli.py
git commit -m "feat: add progress output to spin mode"
```
