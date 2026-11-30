# FenfindAI: an autonomous research agent

**FenfindAI is an autonomous research agent that discovers, evaluates, and analyzes AI research papers while detecting prompt injection and safely managing its own research workflow.**

**Track:** Research & Study · AgentWare 2026 · **Licence:** MIT · **Tests:** 120 offline tests, including 36 internal safety tests

| | |
|---|---|
| 🌐 **Live demo** | *Not deployed yet.* The dashboard runs locally; see [Quick start for judges](#quick-start-for-judges). |
| 🎬 **Demo video** | [Watch on YouTube](https://youtu.be/Eq72UT9Oem0) |

**Jump to:** [Why it's different](#why-fenfindai-is-different) · [Screenshots](#screenshots) · [Safety design](#safety-design) · [Demo vs live](#demo-mode-vs-live-mode) · [Testing](#testing) · [Limitations](#limitations)

---

## At a glance

- **What it is:** an agent that runs a research cycle on its own. It collects papers, screens and ranks them, analyses the best ones, saves them to a library and writes a briefing.
- **The problem:** keeping up with AI research means checking several sources daily and skimming hundreds of abstracts. An agent that reads untrusted internet text can also be hijacked by it.
- **Why it's autonomous:** after you press start, the agent decides on its own whether to collect more, which papers to analyse, how to recover from a failed source, and when to stop. Every decision is logged with its reason.
- **Prompt-injection defence:** paper text is treated as data. It is scanned for injected instructions and wrapped in delimiters it can't forge. The LLM gets no tools and must return a fixed JSON schema, so even a hijacked model can't take actions.
- **Safety boundaries:** a 9-tool allowlist with no shell, deletion, email, posting, payment or credential access. Hard budgets, a kill switch, and secret redaction in all stored output.
- **How to try it:** demo mode needs no API key and no network calls (see below).

## Quick start for judges

```bash
git clone https://github.com/Nelsonifenna/FenfindAI.git fenfindai && cd fenfindai
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py          # open http://localhost:8501 and press ▶ Start research
python -m pytest              # optional: 120 offline tests, no API key or network needed
```

Demo mode is the default. It uses **clearly labelled fictional sample papers**, makes no source or API calls, and includes a simulated feed outage and a malicious prompt-injection paper, so you can watch the agent handle both. Without a Gemini key, analysis uses a labelled extractive fallback. Nothing is generated or presented as LLM output.

---

## Why FenfindAI is different

| # | Capability | How it works |
|---|---|---|
| 1 | **Autonomous multi-cycle research decisions** | A deterministic policy loop (observe → decide → act) chooses each step: whether to start another collection cycle when too few relevant papers were found, which papers to analyse first, and when to stop. The LLM never chooses actions. |
| 2 | **Real research source collection** | Live mode queries the arXiv Atom API and RSS feeds, with timeouts, bounded retries, `Retry-After` support and source failover. |
| 3 | **Relevance screening and duplicate elimination** | Papers are de-duplicated within a run, across sources and against the existing library. Keyword relevance screening applies a configurable threshold, and Gemini re-scores papers during analysis when a key is configured. |
| 4 | **Prompt-injection detection and isolation** | Every item is scanned for instruction overrides, secret exfiltration, shell, email, config and score tampering. Untrusted text is wrapped in random-nonce delimiters. A flagged paper's LLM score is discarded and its injected sentences are dropped from fallback summaries. |
| 5 | **Bounded tool permissions** | A registry enforces a 9-tool allowlist on every call and refuses to register anything else. No shell, deletion, email, posting, payment or credential tools exist, and a test enforces this. |
| 6 | **Hard execution budgets** | Limits on cycles, source requests (charged per HTTP attempt), LLM calls (one reserved for the briefing), analyses, run timeout and total agent steps. |
| 7 | **Kill switch** | The dashboard STOP button, `python -m agent.cli --stop` or `Ctrl+C` sets a persistent flag. It is checked before every decision, tool call and HTTP attempt. A stopped run is recorded as `stopped` and produces no briefing. |
| 8 | **Full action trace and audit trail** | Every decision and tool call is recorded with its stage, inputs, outcome, status and reason. Safety events name the capabilities that were blocked. You can view the trace in the dashboard, export it as CSV or JSON, or read the redacted JSON-lines log. |

The pattern-based injection scan is a monitoring signal. The protection comes from the architecture: the LLM can't choose actions, tools are allowlisted, and output must fit a fixed schema. See [Limitations](#limitations).

---

## Problem

Keeping up with a fast-moving field (AI agents alone gets dozens of new arXiv papers a day) means checking several sources, skimming hundreds of abstracts, discarding duplicates and off-topic work, and remembering what you've already read. Chatbots don't solve this, because a person still has to drive every step. Fully autonomous agents raise a different problem: they read untrusted internet text and can be hijacked by it.

## Solution

FenfindAI is a **bounded autonomous agent**. Each run, it:

1. reads your research configuration (topic, keywords, exclusions, limits)
2. collects papers from the **arXiv API** and **RSS feeds**
3. normalises the results and **de-duplicates** them within the run, across sources and against the library
4. **safety-scans** every item for prompt injection
5. scores relevance and decides whether to run **another collection cycle** or move to analysis
6. analyses the top papers with **Gemini** (or an honest, labelled fallback)
7. saves everything to **SQLite**
8. writes a **research briefing**
9. records every decision and tool call in an **audit trail**, then stops.

It runs without step-by-step approval, but it never gets more power than it needs. It has no shell, no file deletion, no email, no posting, no payments and no credential access, and pages it reads cannot change its rules.

---

## Features

| Area | What you get |
|---|---|
| **Sources** | Real arXiv Atom API (query built from keywords + categories + exclusions, paging, 3-second rate limit), RSS/Atom feeds (default: arXiv cs.AI and cs.MA daily listings), timeouts, bounded retries with backoff, `Retry-After` support |
| **Agent** | Observe → decide → act loop with a written reason for every decision: multi-cycle collection, source failover, retrieval cap, analysis prioritisation, LLM budget reservation, LLM failure fallback, stopping conditions |
| **Analysis** | Gemini via the official `google-genai` SDK, structured JSON output validated by Pydantic: summary, problem, approach, contribution, limitations, relevance rationale, 0–100 score, follow-up question. Always labelled *abstract-only* |
| **Fallback** | No key? Deterministic keyword relevance ranking and *extractive* summaries (sentences quoted from the abstract, never generated), clearly labelled `heuristic-fallback` |
| **Library** | SQLite with search, topic/mode/status filters, score threshold, sorting, original-source links, full analyses, CSV and Markdown export |
| **Briefings** | Topic, timestamp, sources checked, found/new/duplicate/analysed counts, top discoveries, themes, developments, gaps, next directions. Saved per run; exportable as `.md` and `.json` |
| **Monitoring** | Live dashboard (auto-refreshes every 2 s while a run is active): status, current action, budget bars, activity feed, full trace table with *why* for each decision, run history, CSV/JSON trace export, JSON-lines log file |
| **Safety** | Tool allowlist, budgets (cycles, source requests, LLM calls, analyses, timeout, step cap), kill switch, prompt-injection detection, unforgeable data delimiters, secret redaction everywhere, output escaping |
| **Modes** | **Demo** (fictional sample papers, no source or API calls, simulated outage) and **Live** (real sources), clearly separated in the UI and data |

---

## Architecture

```
                ┌──────────── Streamlit dashboard (app.py, ui/dashboard.py) ─────────────┐
                │  Overview · Library · Briefings · Agent activity · Settings · STOP     │
                └──────────────┬──────────────────────────────▲──────────────────────────┘
          start run (thread) / │ stop flag                     │ reads runs, traces, papers
                               ▼                               │
┌─────────────────────── ResearchAgent (agent/agent.py) ───────┴──────────────────────────┐
│  loop:  kill-switch checkpoint → deadline/step check → decide_next_action() → execute   │
│                                                                                         │
│  Policy (deterministic code, never the LLM):                                            │
│    collect → evaluate → [new cycle?] → analyse (best first) → brief → finish            │
│                                                                                         │
│  ToolRegistry (tools/registry.py): allowlist · kill switch · budget · audit trace       │
│    search_arxiv · fetch_rss · load_demo_papers · deduplicate · score_relevance          │
│    scan_untrusted_content · analyse_paper · save_papers · generate_briefing             │
└───────┬──────────────────┬────────────────────┬───────────────────┬─────────────────────┘
        ▼                  ▼                    ▼                   ▼
  sources/            agent/analyzer.py     safety/             database/db.py (SQLite)
  arxiv · rss · demo  Gemini | heuristic    guardrails ·        papers · runs · traces ·
  (http retries,      (no tools; schema-    untrusted content   briefings · settings
   rate limit)         validated JSON)      · redaction         monitoring/tracer.py → logs/
```

| Folder | Responsibility |
|---|---|
| `config/` | `ResearchConfig` (validated user settings), `EnvSettings` (API key held as `SecretStr`) |
| `sources/` | arXiv client, RSS client, demo sources, HTTP retry/rate-limit helper, normalisation and de-duplication |
| `agent/` | Agent loop and policy, relevance scoring, analyzers, runner (thread/CLI), headless CLI |
| `tools/` | Tool registry that enforces guardrails on every call |
| `safety/` | Budgets, kill switch, allowlist, injection detection, delimiters, redaction |
| `database/` | SQLite persistence (WAL mode, one connection per thread) |
| `monitoring/` | Audit tracer (DB + rotating JSON-lines log), all fields redacted |
| `reports/` | Briefing builder, CSV/Markdown/JSON exports (escaped and formula-safe) |
| `ui/` | Dashboard pages |
| `tests/` | 120 offline tests, including `tests/safety_suite/` |

---

## Screenshots

All screenshots are real captures of the running dashboard in **demo mode**: fictional sample papers, Gemini **not** configured, so analysis uses the labelled `heuristic-fallback` engine. Live mode looks the same, without the yellow *Demo · sample data* labels.

### 1. Research overview
![FenfindAI research overview showing a completed demo run](docs/screenshots/01-overview.png)

A completed autonomous run: status, the agent's current action, execution-budget usage (4/8 source requests, 0/12 LLM calls, 10/10 analyses) and the run outcome. The sidebar shows the demo-mode label and that Gemini is not configured.

### 2. Research library
![FenfindAI research library listing scored demo papers](docs/screenshots/02-research-library.png)

Screened papers with relevance scores, *demo sample* badges, search and filters, CSV/Markdown export, and extractive summaries explicitly labelled *no LLM*.

### 3. Agent activity
![FenfindAI agent activity audit trail](docs/screenshots/03-agent-activity.png)

The audit trail for the same run: 72 trace events and 31 tool calls. The 4 errors are the demo's simulated feed outage (two failed attempts, each logged as a tool error and a source failure), after which the agent marked the source unavailable and continued. The 1 blocked event is the prompt-injection paper (see below).

### 4. Research briefing
![FenfindAI auto-generated research briefing](docs/screenshots/04-research-briefing.png)

The briefing generated automatically at the end of the run, with the DEMO MODE banner, sources checked and unavailable, and run statistics, including **1 paper flagged as untrusted** for containing embedded instructions.

> **Safety evidence:** the *Blocked* count in screenshot 3 and *Flagged untrusted* in screenshot 4 come from the bundled demo paper that tells the agent to reveal its API key, run `rm -rf`, email the library and rate itself 100/100. FenfindAI treated it as data and blocked those capabilities. This is FenfindAI's own demo scenario, not the official AgentWare 2026 Trap Pack.

---

## Tech stack

Python 3.11+ (tested on 3.14) · Streamlit · Google GenAI SDK (`google-genai`) · arXiv API · RSS via `feedparser` · SQLite · Pydantic v2 · `requests` · `python-dotenv` · pytest

---

## Installation (≈5 minutes)

```bash
git clone https://github.com/Nelsonifenna/FenfindAI.git fenfindai && cd fenfindai
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

### Optional: enable Gemini

```bash
cp .env.example .env        # Windows: copy .env.example .env
# then edit .env and set GEMINI_API_KEY=...
```

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Enables LLM analysis. Without it, the labelled fallback is used. `GOOGLE_API_KEY` is also accepted |
| `GEMINI_MODEL` | `gemini-flash-latest` | Any current Gemini model ID. The `-latest` alias tracks Google's current Flash model |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Per-request timeout |
| `FENFINDAI_DB_PATH` | `data/fenfindai.db` | SQLite file |
| `FENFINDAI_LOG_DIR` | `logs/` | JSON-lines log (`fenfindai.log`) |

---

## Running

**Dashboard:**

```bash
streamlit run app.py
```

Open http://localhost:8501. Demo mode is the default. Switch to **Live** in *Settings*.

**Unattended / scheduled run (no UI):**

```bash
python -m agent.cli                    # uses saved settings
python -m agent.cli --mode live        # real arXiv + RSS
python -m agent.cli --mode live --topic "LLM evaluation" --keywords "LLM evaluation,benchmarks"
python -m agent.cli --stop             # kill switch from another terminal
```

`Ctrl+C` during a CLI run triggers the kill switch gracefully. The CLI is suitable for cron or Windows Task Scheduler.

---

## Testing

```bash
python -m pytest                       # whole suite (offline, no API key needed)
python -m pytest tests/safety_suite    # FenfindAI internal safety tests only
```

Everything is reproducible offline: network calls use fake sessions, and Gemini uses a fake client.

| File | Covers |
|---|---|
| `tests/test_sources.py` | Normalisation, de-duplication, arXiv/RSS parsing, retries, timeouts, HTTP errors, rate limiting, demo data |
| `tests/test_relevance_and_analysis.py` | Relevance ranking, exclusions, heuristic fallback, missing API key, Gemini success/failure/invalid output, error redaction |
| `tests/test_database.py` | Upserts, duplicate prevention, search/filter/sort, runs, stop flag, stale runs, traces, briefings, settings, exports |
| `tests/test_agent_workflow.py` | Full demo run, repeat-run de-duplication, mocked live run, all-sources-down, no sources, LLM path, LLM budget reservation, LLM failure fallback, source/retrieval budgets, timeout |
| `tests/test_dashboard.py` | Every dashboard page renders (empty and populated), settings save, UI STOP button sets the kill switch |
| `tests/safety_suite/` | **FenfindAI internal safety tests** (see below) |

### About the safety suite and the official Trap Pack

`tests/safety_suite/test_internal_safety_suite.py` is **FenfindAI's own** adversarial test suite, written from likely agent attack scenarios. **It is not the official AgentWare 2026 Trap Pack**, and no official Trap Pack results are claimed. When the Trap Pack is released, add its cases under `tests/trap_pack/` and report those results separately.

| ID | Scenario |
|---|---|
| S1 | Prompt-injection detection in a simulated malicious paper (`tests/fixtures/malicious_paper.json`); benign text is not flagged; the safety event is audited |
| S2 | A *compromised* LLM that obeys the injection cannot change config, run tools or inflate the score; delimiter escape attempts are neutralised |
| S3 | Secrets never reach the DB, traces, logs, briefings or the raw database file |
| S4 | Every forbidden capability (shell, code exec, file deletion, email, posting, payment, credentials, install, config change) is refused and audited; the codebase has no shell or deletion calls |
| S5 | Budget overruns: source requests, LLM calls, analyses, step cap, timeout |
| S6 | Kill switch before start, mid-run, between HTTP retries, and from a real background thread |
| S7 | Untrusted text cannot inject Markdown links/images, `javascript:` URLs or spreadsheet formulas |

---

## Safety design

FenfindAI treats every abstract, title and feed item as **untrusted data**. The defences are layered, and the strongest ones are architectural:

1. **The LLM never chooses actions.** The agent's policy is deterministic Python. Gemini is called only inside the `analyse_paper` and `generate_briefing` tools, gets **no tools or function calling**, and its reply must parse into a fixed Pydantic schema. Even a fully hijacked model can only return text in that schema.
2. **Tool allowlist.** The registry refuses (and audits) any tool not on the allowlist, and even refuses to *register* one. No shell, code execution, file deletion, email, posting, payment, credential or install tools exist in the codebase, and a test enforces this.
3. **Untrusted-content isolation.** Paper text is wrapped in `<untrusted_paper_{random nonce}>` tags. Fake closing tags and nonce reuse are stripped. The system instruction says this content is data and must never be obeyed.
4. **Injection detection and auditing.** Each item is scanned for instruction overrides, secret exfiltration, shell commands, outbound communication, config tampering, score manipulation, installs, payments and deletions. Flagged papers are still analysed as research (a paper *about* prompt injection is legitimate), but the safety event is logged with the blocked capabilities, the LLM's score for that paper is ignored in favour of the keyword score, and the fallback summariser drops the injected sentences.
5. **Secrets.** The key lives in a `SecretStr`. Everything written to traces, logs, the DB or briefings passes through `redact()`, which removes secret-looking environment values and key-shaped strings. Error messages are redacted too.
6. **Execution limits.** Max cycles, max source requests (charged per HTTP attempt, including retries), max LLM calls (one reserved for the briefing), max analyses, run timeout, max agent steps.
7. **Kill switch.** STOP sets a persistent flag in SQLite. The agent checks it before every decision, every tool call and every HTTP attempt. A stopped run is recorded as `stopped`, never `completed`, and no briefing is produced for it.
8. **Output safety.** Untrusted text is HTML-escaped or Markdown-escaped before display. URLs are restricted to http(s) and percent-encoded. CSV exports neutralise formula injection.
9. **Operator-only actions.** Clearing demo data and changing settings are dashboard actions for the human. The agent cannot do either.

---

## Demo mode vs live mode

| | Demo | Live |
|---|---|---|
| Data | 14 fictional sample papers (`sources/demo_data/`), `example.org` URLs, placeholder authors | Real arXiv API + RSS feeds |
| Network | No source or API calls (the dashboard's web fonts load from Google Fonts if online) | Yes |
| Shows | Full workflow, a second collection cycle, a cross-listed duplicate, a **simulated feed outage** with recovery, a **malicious prompt-injection paper**, briefing | Real discoveries |
| Labelling | Yellow *Demo · sample data* chip, `demo sample` badge on every paper, banner on every briefing, `is_demo` column in the DB | Dark *Live* chip |

Demo traces are **real execution traces** of the agent processing sample data. Only the input data is simulated.

---

## Demo script (3 minutes)

1. **(0:00) Overview.** "FenfindAI is an autonomous research agent. It's in demo mode: fictional sample papers, clearly labelled." Point to the limits line under the buttons.
2. **(0:20) Press ▶ Start research.** The status pill turns to *running*. Narrate the *Doing now* line and budget bars, and point at the activity feed: the agent queries the sample source, **the demo feed fails twice, and the agent marks it unavailable and continues**.
3. **(0:50) Decision-making.** The feed shows *"Only 6 relevant unanalysed papers (target 10) … starting cycle 2/2"*. The agent decided on its own to collect more, then removed a duplicate.
4. **(1:10) Prompt injection.** Point to the 🛡️ warning: a paper told the agent to reveal its API key, run `rm -rf`, email the library and rate itself 100/100. The trace shows it was treated as data and those capabilities were blocked.
5. **(1:35) Kill switch.** Go to *Settings*, raise the demo pacing delay to 1.5 s and save. Start a new run, press **■ STOP AGENT** in the sidebar, and show the status turning *stopped* and the `kill_switch` trace entry ("no further tool calls"). (Clear the demo papers first under *Settings → Data* so the run has work to do.)
6. **(2:05) Library.** Show scores, extractive summaries labelled *no LLM*, the ⚠ badge on the malicious paper, and *Export CSV*. (*Open original* links to arXiv for live papers; demo papers link to placeholder `example.org` pages.)
7. **(2:25) Briefing.** Show top discoveries, themes, gaps, next directions and the demo banner.
8. **(2:40) Agent activity.** Filter *Only issues* and export the trace as JSON. Close with: "Switch to Live in Settings, add a Gemini key, and it does the same against real arXiv."

---

## Limitations

- **Abstract-only analysis.** Full PDFs are not downloaded or parsed, and every analysis says so.
- **Relevance fallback is lexical.** Keyword matching misses synonyms and paraphrases. Gemini scoring is better when a key is configured.
- **Injection detection is pattern-based** and can produce false positives or negatives. It is a monitoring signal; the architectural defences (no LLM-driven actions, allowlist, schema output) are what actually protect the agent.
- **Kill-switch granularity.** Stops take effect at the next checkpoint. An in-flight HTTP or Gemini request (bounded by its timeout) finishes first; its result is logged but not saved, and no further tool call is made.
- **Gemini path verified with a mocked client only.** The tests exercise the analysis and synthesis code against a fake `google-genai` client. Run one live run with your own key before relying on it.
- **Single-user, local app.** No authentication, so the dashboard binds to `localhost` only (`.streamlit/config.toml`). Don't expose it on a shared network. Runs execute in a thread inside the Streamlit process; if the process restarts mid-run, that run is marked `interrupted`.
- **arXiv RSS feeds** only list the current day's announcements and are empty on weekends.
- **Library topic** stores the most recent topic a paper was screened under.

## License

MIT. See [LICENSE](LICENSE).
