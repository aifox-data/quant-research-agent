# Scheduled Claude Code resume — Windows install guide

## What it does

Fires Claude Code unattended at a time you pick (e.g. 03:05 AM, just after
your rate limit resets). It reads `.claude-queue/next-task.md`, executes
the task, logs everything to `logs/`, and archives the queue file.

You write a task before bed → wake up to a completed PR / generated
report / ingested corpus.

## Files

| File | Purpose |
|---|---|
| `scripts/scheduled-resume.bat` | The actual entry point Task Scheduler runs |
| `scripts/scheduled-resume.xml` | Task Scheduler import template |
| `.claude-queue/next-task.md` | Where you write your queued task (gitignored by default — change `.gitignore` if you want it tracked) |
| `.claude-queue/processed/` | Where completed queue files + summaries are archived |
| `logs/scheduled-resume_*.log` | Per-run logs |

## One-time setup

1. **Move the project off OneDrive.** This is required — OneDrive sync
   races with Task Scheduler runs and can corrupt the queue file or the
   `.venv`. Recommended path: `C:\dev\quant-research-agent`.

2. **Open the XML and edit three things**:
   - `<StartBoundary>` — your reset time + 5 min, e.g. `T03:05:00`.
   - `<Command>` — path to your `scheduled-resume.bat`.
   - `<UserId>REPLACE_WITH_USERNAME</UserId>` — your Windows username.
     Run `whoami` in cmd to find it (use just the part after `\`).

3. **Open `scheduled-resume.bat` and edit `PROJECT_DIR`** at the top if
   your path isn't `C:\dev\quant-research-agent`.

4. **Verify `claude` is on PATH**. From a fresh cmd:
   ```cmd
   where claude
   ```
   If not found, install Claude Code globally
   (`npm install -g @anthropic-ai/claude-code`) or set `CLAUDE_BIN` to a
   full path inside the .bat.

5. **Enable wake timers in Windows power settings**:
   `Settings → System → Power & battery → Power mode → Additional power
   settings → Change plan settings → Change advanced power settings →
   Sleep → Allow wake timers → Enable`. Without this, `WakeToRun` is
   ignored and a sleeping machine misses the task.

## Install the task

**Option A — PowerShell (admin):**
```powershell
Register-ScheduledTask -Xml (Get-Content -Raw `
  "C:\dev\quant-research-agent\scripts\scheduled-resume.xml") `
  -TaskName "QuantAgentResume"
```

**Option B — cmd (admin):**
```cmd
schtasks /Create /TN "QuantAgentResume" ^
  /XML "C:\dev\quant-research-agent\scripts\scheduled-resume.xml"
```

**Option C — GUI:** open Task Scheduler → Action → Import Task… →
pick the XML.

## Verify

```cmd
schtasks /Query /TN "QuantAgentResume" /V /FO LIST
```

Should show `Status: Ready`, `Next Run Time:` matching your StartBoundary.

## Try it without waiting until 3 AM

```cmd
echo Read README.md and write a one-paragraph summary to .claude-queue\last-summary.md > .claude-queue\next-task.md
schtasks /Run /TN "QuantAgentResume"
```

Then watch the log:
```cmd
dir /od /b logs\scheduled-resume_*.log | findstr /v "^$"
```

(The newest file is at the bottom — open it.)

## Daily workflow

Before bed:
```cmd
notepad .claude-queue\next-task.md
```

Write the task plainly, e.g.:

```
Implement the SEC EDGAR ingestion module per docs/ARCHITECTURE.md
roadmap item #1.

Follow the same code style as src/quant_agent/ingestion/arxiv_loader.py.
Add tests in tests/test_sec_edgar.py covering the parser. Stop after
roughly 90 minutes of work even if not complete.
```

Wake up, check the log + the diff:
```cmd
git diff
type .claude-queue\processed\summary_*.md
```

## Removing the task

```cmd
schtasks /Delete /TN "QuantAgentResume" /F
```

## Safety notes

- The .bat runs `claude --dangerously-skip-permissions`. That is
  required for unattended runs (otherwise it hangs on permission
  prompts) but does mean Claude can edit any file inside the project.
  Keep your queue file scope-limited.
- `git status` before and after to spot unexpected changes.
- `RestartOnFailure` retries 3× with 30-min backoff — handy if your rate
  limit hadn't quite reset at 03:05.
- Logs accumulate in `logs/`. Add a `forfiles /p logs /m *.log /d -30 /c
  "cmd /c del @path"` task if you want auto-cleanup.
