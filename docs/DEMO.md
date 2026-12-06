# Demo video script and live-judging runbook

## Part 0: setup (before recording, and before the judging call)

You need three terminal windows and one browser window.

**1. Start TigerGraph** (Docker Desktop must be running):

```sh
cd /Users/gifty/Coding/TigerGraph
docker compose up -d
until curl -fsS http://127.0.0.1:9000/echo >/dev/null; do sleep 5; done; echo "TigerGraph up"
```

The graph `Round2V3` is kept in the Docker volume, so there is no need to rebuild. Allow 1–3 minutes
after the container starts.

**2. Pick a Baseten key with credit.** Edit `.env` so `ROUND2_MODEL_API_KEY` holds the key you will
use on the day (key 5 has $1; one question costs about half a cent). Then check the key:

```sh
./ask.sh "Which nation won the most fencing golds at the 2024 Summer Olympics, and how many?"
```

This should print an answer, a status and a trace with `run_gsql` steps in a few seconds.

**3. Start the web app** (terminal 1, leave it running):

```sh
./serve.sh
```

Open **http://127.0.0.1:8710**. The status pill at the top should read *Live · deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast · Round2V3*; *Replay* means the agent API isn't reachable. The local embedding
model warms up at start, which takes about 10–20 seconds.

**4. Keep terminal 2 for commands** (`ask.sh`, `reproduce.py`, checks), and terminal 3 for
`docker logs` only if something breaks.

**The hosted copy** at https://kultzuki.github.io/TigerGraphV2/ replays recorded runs. It cannot
answer new questions; only `./serve.sh` can.

**Tabs in the app:**

| Tab | What it shows |
|---|---|
| Ask | ask live (with `./serve.sh`) or search the public and dev runs; every answer opens with its trace and per-fact checks |
| Results | the public run and the dev holdout run, the three-pipeline table, and a "Reproduce live" button per question |
| Ledger | the LA 2028 claim ledger as lanes per source, with a time scrubber that re-resolves claims as known at any instant |
| Explore | runs the hybrid search (vector + PageRank) and the event-series search live on TigerGraph |
| Docs | the architecture diagram, the decision steps, the rules, and the commands |

---

## Part 1: demo video script (about 5 minutes)

Record the browser at 1440×900 or larger, with terminal 2 visible for the short CLI parts. Before
recording, ask each live question once, so the warm-up isn't on camera.

### 0:00–0:20 · Opening

**Screen:** the Ask tab with the graph star map.

**Say:**
> This is our Round 2 entry for the TigerGraph Agentic GraphRAG Hackathon: an agent that answers
> questions over 3,530 documents by querying a TigerGraph graph. It weighs sources that disagree,
> tracks what was true at a given time, and says honestly when the corpus has no answer.

### 0:20–1:00 · The problem

**Screen:** the Ledger tab; zoom to the LA 2028 women's omnium records.

**Say:**
> Here's why this is hard. For the LA 2028 women's omnium the corpus has a draft venue allocation
> from 15 June that says Long Beach Arena, a signed final assignment from 1 July that says Carson
> Velodrome, and a tourism website on 27 July that still repeats the draft. The newest document is
> wrong. The system has to know which source is authoritative, and from when.

**Action:** drag the time scrubber from 20 June to 2 July, and show the venue claim switching from
the draft to the final assignment.

### 1:00–1:50 · How it works

**Screen:** the Docs tab, the architecture diagram.

**Say:**
> Documents become graph data first: events, medals, people, films, office terms and 18,971
> passages with vector embeddings, all in TigerGraph, 133,555 vertices and 298,665 edges. The 39
> LA 2028 source records become a claim ledger, with authority, publication time and validity time.
>
> At question time the model plans and calls nine TigerGraph tools through installed GSQL queries.
> The model proposes facts; code decides what's true. Every fact must cite the graph rows that state
> it, code re-checks every number and name and re-runs every calculation, and then code writes the
> answer and the citations.

### 1:50–2:40 · A live question: structured and fast

**Screen:** the Ask tab, live mode.

**Type:** `List every wrestling event at the 2024 Summer Olympics that Japan won.`

**Say (while it runs, about 2 seconds):**
> This one goes through the fast path: one tool call, and code computes the complete list from the
> medal rows.

**Action:** open the trace and point out:
- the `run_gsql` steps (TigerGraph queries with their parameters and row counts);
- the review step;
- the token count and latency at the top.

### 2:40–3:30 · A live question: conflicting sources

**Type:** `Where was the LA 2028 women's omnium originally planned to take place, and where was it actually held?`

**Say:**
> This needs the claim ledger. The answer gives the planned venue from the draft and the venue
> where it was actually held from the signed final assignment, with publication dates and the
> sources cited, and it notes that the tourism page repeats stale data.

**Action:**
- open the per-fact view, show the validated facts and their qualifiers;
- click a citation to show the source document;
- scroll the trace to the `compose` step.

**Say:**
> One composer call wrote this from the evidence the first search returned. The validator checked
> every fact.

### 3:30–4:00 · Honesty

**Type:** `Who won the women's 4 × 100 metres relay at the 2028 Summer Olympics?`

**Say:**
> The corpus has no result for this event. The agent doesn't guess: it runs a corpus-wide search
> first, then answers `not_in_corpus`. An invented answer would score zero.

**Action:** point to the broad `hipporag_search` step in the trace.

### 4:00–4:30 · Results

**Screen:** the Results tab, the three-pipeline table.

**Say:**
> Same model, same graph, same independent judge. Vector RAG gets 57 percent on the public
> questions, GraphRAG 71, and our agentic system 95, at 2.3 seconds median latency. On 40 held-out
> questions we wrote from the corpus, which the system never saw during development, it scores 93
> percent.

### 4:30–4:50 · Reproducible

**Screen:** terminal 2.

```sh
uv run --locked python evaluation/check_submission.py submission/round2 --tag round2-submission-v4.0
```

**Say:**
> The tagged commit produced both answer files. Every trace step that touched TigerGraph matches
> the query log, token totals add up, and one command builds the graph and another answers a
> question file.

### 4:50–5:00 · Close

**Screen:** the README on GitHub.

**Say:**
> Code, answers, traces, logs and the live demo are linked here. Thanks for watching.

---

## Part 2: live judging call (15% of the score, plus the reproduction check)

### Order of the call

1. **Architecture, 2–3 minutes.**
   - Docs tab diagram, or the README "Architecture" section on GitHub.
   - Name the three ideas: a graph built by code plus a claim ledger; the model plans while code
     verifies every fact; time policy and source authority as data.
2. **New questions from the judges.**
   - Type them in the Ask tab (live). For each answer, open the trace and the per-fact checks.
   - If they prefer a terminal, use `./ask.sh "<question>"`, which prints the same answer and trace.
3. **Hidden-set reproduction.**
   - They pick qids (format `r2-001` … `r2-050`). Run:

     ```sh
     uv run --locked python evaluation/reproduce.py submission/round2/answers_hidden.jsonl hackathon-resources-round2/questions_hidden.jsonl --qids r2-007,r2-031 --out-dir outputs/live-repro
     ```

   - It re-runs those questions and prints, per question, whether the status, the citations, the
     TigerGraph query sequence and the answer match the submitted line.
   - **Say this up front:** the model is not byte-deterministic even at temperature 0. In our repeat
     public run, statuses matched 50/50 and query sequences 47/50, while answer wording can vary,
     because the values are validated against the same rows.
   - For public questions, the Results tab has a "Reproduce live" button on every row.
4. **Proof of the rules, if asked:**

   ```sh
   ./scripts/check.sh                       # lock check + 378 offline tests
   uv run --locked python scripts/verify_build_cache.py    # the build needs no model call
   git show round2-submission-v4.0 --stat   # the tagged code
   ```

   The tests include the rule checks: no regex on question text, no question ids, no public question
   wording or gold names in runtime code.
5. **A fresh build, only if they ask.**
   - `./build.sh hackathon-resources-round2/corpus.jsonl` drops and rebuilds the graph in about 5
     minutes, mostly installing queries, with no model call.
   - Say it takes about 5 minutes and offer to continue with questions while it runs in another
     terminal. The live agent can't answer during the rebuild, so start it near the end of the call.

### Exact-code reproduction (optional)

The tag `round2-submission-v4.0` (`d65f893`) produced both answer files. The later commits only add
the baseline pipelines, the web app and docs; the agent's behaviour is unchanged. If a judge wants
the tagged code exactly:

```sh
git worktree add ../TigerGraph-v4.0 round2-submission-v4.0
cp .env ../TigerGraph-v4.0/.env
cd ../TigerGraph-v4.0
uv run --locked python evaluation/reproduce.py submission/round2/answers_hidden.jsonl ../TigerGraph/hackathon-resources-round2/questions_hidden.jsonl --qids r2-007
```

### Rehearsal questions (not public questions; the system answered these fully correctly)

| Style | Question |
|---|---|
| Complete list | Who were all the medallists in the 2002 Winter Olympics doubles luge competition? |
| Trend | How did the number of competitors in the men's modern pentathlon change across the 2000, 2004, 2008, 2012, 2016, and 2020 Summer Olympics? |
| Why (film) | Which rapper was originally offered the lead role of Lucky in John Singleton's 1993 drama Poetic Justice, and why did he decline? |
| Revised result | In the women's 200 m individual medley at the 2024 Paris Olympics, who originally touched the wall in third place, why were they disqualified, and who ended up with the bronze medal? |
| Trap (LA 2028) | What was Caleb Tolliver's 9,000-metre split time when he won the men's 10,000 metres at the 2028 Los Angeles Olympics? (expected: `not_in_corpus`; a pacing model's projection is not a measured split) |

### If something goes wrong

| Problem | Fix |
|---|---|
| The status pill says offline, or questions fail with a TigerGraph error | `docker compose up -d`, wait for `curl -fsS http://127.0.0.1:9000/echo`, then restart `./serve.sh` |
| `HTTP 402: billing or credits exhausted` | switch `ROUND2_MODEL_API_KEY` in `.env` to a key with credit, then restart `./serve.sh` |
| `429` / `529` (rate limit or overload) | the client backs off and retries; wait a few seconds |
| An answer is wrong or partial | open the trace and the per-fact view and explain what the validator accepted or rejected and why. The system shows its reasoning instead of hiding it, which is part of the honesty score. |
| The browser shows old data | hard refresh (Cmd+Shift+R) |

### What to say about the numbers (honest and short)

- **Public:** 95.2% (repeat run 95.3%), 48/50 statuses. **Held-out dev:** 92.6% on 40 unseen
  questions.
- **Three pipelines, same model and judge:** RAG 57.4%, GraphRAG 70.7%, agentic 95.2%.
- **Efficiency:** 2.3 s median and 5.8 s p95 latency; $0.22 for 50 questions; about 16k tokens per
  question on public and 14.7k on hidden. Tokens are our weakest number, because the careful
  multi-turn answers are also the most accurate ones.
