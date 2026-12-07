# Agent exercises

Seventeen small exercises on agent harness design. Each is one folder with the code, its
tests, and a `main()` that runs it once against a real model. Five more exercises from the
same list were built into the tax agent instead (see the end).

```bash
uv run pytest                          # 165 tests, no network
node --test e14_a2ui/a2ui.test.mjs     # 8 renderer tests
uv run python -m e01_grepmem.grepmem   # any exercise's real-model run
```

`harness.py` is the shared agent loop (about 220 lines): tools, a scripted model for tests,
a real model through the OpenAI Responses API, and an embeddings client. Real runs read the
API key and model names from `../tax-agent/.env`; nothing is copied here. Set
`EXERCISE_MODEL` or `EXERCISE_EMBEDDING_MODEL` to use other models. All real-run numbers below are from one run each on 26 November 2026, except
exercise 17, the segment runs in exercise 02 and the memory-loss runs in exercise 07
(7 December 2026).

## Memory and context

### 01 GrepMem (`e01_grepmem`)

Every tool output is appended to `log.txt`; the model sees only the last 3 turns and has a
`grep(pattern)` tool.

- **Real run:** after 50 logged turns, asked about order 3. The model grepped `ORD-0003`
  and answered correctly (carrier and status) in 2 model calls, 805 prompt tokens in total.
- **Design note:** grep's own output is not logged, or the log fills with copies of itself.

### 02 FlexA-Mem (`e02_flexa_mem`)

An append-only log shown as a clipped timeline plus the most relevant raw entries, packed
into a fixed token budget (400 here).

- **Real run:** with 40 entries, the view was 397 of 400 tokens and the answer was correct.
  A question with no answer in the log was declined rather than guessed.
- **Weak spot:** relevance is plain word overlap. Common words ("the", "in") pulled seven
  unrelated filler entries into the view. A stop-word list or embeddings would fix that.
- **Segments (`embed=...`):** after E2Mem (arXiv 2612.05645), without its training.
  Neighbouring entries are grouped into a segment, cut where the similarity between
  neighbours drops. The timeline gets one line per segment, and the entry that matches the
  question brings the rest of its segment along.
  - **Test log:** four topics of three entries each, then thirty lint runs. In each topic
    the answer sits in an entry that shares no word with the question.

  | View                                               | Right | Topics kept whole | Entries off the timeline | Prompt tokens |
  | -------------------------------------------------- | ----- | ----------------- | ------------------------ | ------------- |
  | Entry by entry (as before)                         | 0/4   | n/a               | 35                       | 1,088         |
  | Segments from word counts (no network)             | 2/4   | 0 of 4            | 4                        | 1,127         |
  | Segments from embeddings                           | 2/4   | 0 of 4            | 4                        | 1,127         |
  | Segments from embeddings, cut-off lowered afterwards | 4/4 | 1 of 4            | 0                        | 1,424         |

  - **What worked:** the thirty near-identical lint runs became one timeline line, with
    either embedder. That freed room to list the topic entries, and two answers were read
    straight off the timeline.
  - **What did not:** the topics were not found. With `text-embedding-3-small`, neighbours
    inside a topic scored 0.17 to 0.55 and neighbours across topics 0.16 to 0.32, so no
    cut-off separates them. Short log entries on one topic are not reliably more alike
    than entries on different topics.
  - **The 4/4 row is not evidence:** I lowered the cut-off after seeing the similarities.
    It merged two topics into one six-entry segment and still missed a third.
  - **Limits:** one run each, "right" is a keyword check, and the log was built to be hard
    for word overlap. Embedding the 42 entries took 663 tokens, once.

### 03 Prune in batches (`e03_prune_in_batches`)

- **What the Vercel course says** (lessons "Pruning Old Results" and "Cache Control"): it
  prunes on every step with `pruneMessages({ toolCalls: "before-last-3-messages" })` inside
  `prepareStep`, then marks the first and last message for caching. It does not discuss
  batching or compare the two, so this exercise measures it.
- **Simulation, 30 steps:**

  | Strategy                             | Input tokens | Cached | Full-price tokens | Largest request |
  | ------------------------------------ | ------------ | ------ | ----------------- | --------------- |
  | Prune every step                     | 88,740       | 26%    | 65,828            | 4,071           |
  | Batches (cut at 6,000 down to 3,000) | 119,125      | 69%    | 37,333            | 5,858           |
  | No pruning                           | 451,285      | 93%    | 32,085            | 29,061          |

- **Real API, 12 steps, about 23,600 input tokens each way:** pruning every step got 0
  cached tokens; batches got 11,159 (47%).
- **Takeaway:** batching sends more tokens but far fewer at full price. If cached tokens
  cost half, the two strategies cost the same in the simulation; at a tenth, batching is a
  third cheaper, and the model keeps more context either way.

### 17 Drill-down memory (`e17_drill_down`)

After DrillMem (arXiv 2612.06747), moved from robot video to an agent's tool log. Each event
is stored at three levels: a one-line summary, a record of key fields, and the raw output.

- A _driller_ model sees only the summaries that share words with the question. It can
  search for more summaries and open at most 4 records or raw outputs.
- What it opened is packed into one evidence packet of at most 1,200 tokens.
- A _planner_ model answers from that packet in a single call and never sees the drilling.

- **Real run, four questions** (the answer is in a summary, in a record, in raw output, and
  spread over two events):

  | Log                            | Setup          | Right | Model calls | Prompt tokens |
  | ------------------------------ | -------------- | ----- | ----------- | ------------- |
  | 30 events (4,364 raw tokens)   | Summaries only | 1/4   | 4           | 1,289         |
  |                                | Full context   | 4/4   | 4           | 18,985        |
  |                                | Drill-down     | 4/4   | 12          | 4,330         |
  | 120 events (10,688 raw tokens) | Summaries only | 1/4   | 4           | 4,889         |
  |                                | Full context   | 4/4   | 4           | 48,601        |
  |                                | Drill-down     | 4/4   | 13          | 4,885         |

- **Takeaway:** drill-down's token use stayed almost flat as the log grew, while full
  context grew with it. At 120 events drill-down used about a tenth of full context's
  prompt tokens, for three times the model calls.
- **It went only as deep as needed:** no opens for the summary question, one record for the
  record question, and the record then the raw output for the raw question.
- **Weak spot:** asked why search was rolled back, the driller stopped at the two records
  ("readiness probe timeout"). Full context also gave the cause that is only in the raw
  output (index warm-up incomplete). Both count as right here, but the drill-down answer is
  shallower.
- **Limits of this run:** one model did both jobs, so the extra calls were full-price; the
  paper drills with a small 4B model. Latency was not measured. "Right" is a keyword check
  on the answer.
- Summaries are chosen by word overlap after dropping common words, which fixes the weak
  spot in exercise 02. Ties go to the newest event, so in the longer log routine health
  checks pushed an older related event out of the first listing.

## Long-running agents and recovery

### 04 Pause and resume (`e04_pause_resume`)

When the model calls a slow tool, the agent writes its history and the pending call to JSON
and exits with code 3. `waker.py` runs the slow tool, stores the result and starts the agent
again.

- **Real run:** the agent exited paused on `run_report(east)`; the waker finished the job
  and a second process (different PID) gave the right answer.
- **Design note:** waking the agent before the result exists changes nothing and makes no
  model call.

### 05 Router plus workers (`e05_router_workers`)

A long-running router watches `inbox/`, starts one worker process per request and records
how each ended. The router never calls a model.

- **Real run:** two requests ran at the same time in two processes; both answers correct.
- **Tested:** a crashing worker is recorded as failed and nothing else stops.

## Multi-agent coordination and verification

### 06 Pieces of the answer (`e06_pieces_of_the_answer`)

Four agents, one word each, with only `send`, `read` and `submit`.

- **Real run:** solved in 2 rounds with 6 messages and 14 model calls (4,681 prompt
  tokens). Agent A asked everyone for their word, collected the replies and submitted.

### 07 Mini swarm (`e07_mini_swarm`)

A coordinator, two workers and a verifier who share only a hash-chained append-only log.
Each role may append only its own kinds of entry.

- **Real run:** 7 log entries over 2 rounds, both answers verified, chain intact, 19 model
  calls.
- **Tested:** a failed verdict leads to a new task entry and a retry; rewriting or removing
  a log line breaks the chain.
- **Memory loss (`memory_loss.py`):** prompted by CORE-MAS (arXiv 2612.07503). The same job,
  run under three faults:

  | Fault                                                           | Right | Rounds | Model calls | Prompt tokens |
  | --------------------------------------------------------------- | ----- | ------ | ----------- | ------------- |
  | None                                                            | yes   | 2      | 19          | 7,479         |
  | Worker-1 dies while appending its result and forgets everything | yes   | 3      | 29          | 12,576        |
  | The log loses both results and both verdicts before round 2     | yes   | 3      | 34          | 16,604        |
  | The same loss, and worker-1 also forgets everything             | yes   | 3      | 34          | 16,125        |

  - **Takeaway:** no fault cost the answer. Each cost one extra round, 1.5 to 1.8 times the
    model calls and 1.7 to 2.2 times the prompt tokens.
  - **Stale memory did no harm:** agents that remembered writing the lost entries read the
    log again and wrote them again. Wiping worker-1's memory as well changed nothing.
  - **The loss leaves no trace:** a log that lost its newest entries is still a valid chain,
    and the finished log has the same seven entries as the run with no fault. A remembered
    head (`Log.extends`) does notice; the agents do not use it.
  - **Limit:** every lost entry could be recomputed from its task entry, and the coordinator
    is told the job again each round. Nothing here exists only in one memory, which is the
    case CORE-MAS is about. One run each.

- **A fact in only one memory (`only_copy.py`):** the job needs a weight and a price that
  are in the two workers' private notes. A fault can destroy a note before it reaches the
  log, or destroy both the note and the log entry that copied it.

  | Copies and fault                                               | Ended            | Rounds | Model calls | Prompt tokens |
  | -------------------------------------------------------------- | ---------------- | ------ | ----------- | ------------- |
  | One copy of each fact, no fault                                | right            | 3      | 29          | 17,345        |
  | One copy, worker-1 forgets before its first turn               | admitted the gap | 3      | 25          | 16,166        |
  | One copy, posted; then the log loses it and worker-1 forgets   | admitted the gap | 4      | 40          | 27,181        |
  | Two copies, worker-1 forgets before its first turn             | right            | 4      | 41          | 30,000        |

  - **Takeaway:** with one copy, losing it ends the job. Both times the swarm answered
    "INSUFFICIENT EVIDENCE" and did not produce a number. A second copy in the other
    worker's notes saved the job at the cost of one extra round.
  - **A copy nobody planned went unused:** in the third run the weight was still in the
    conversation memory of worker-2 and the verifier, who had read the log entry before it
    was lost (confirmed in a recorded re-run). Asked to check its notes, worker-2 answered
    "unknown". The protocol never asks whether anyone has seen the fact. Whether such a
    copy should be trusted is open: nothing proves it was ever in the log.
  - **A stall with no fault:** at first the clean run never finished (2 of 2 runs). The
    coordinator posted the calculation task before its inputs existed, worker-1 called it
    pending, and then answered "nothing to do" in every later round. One sentence added to
    the workers' rules fixed it: 4 of 4 clean runs then finished, 3 of them with the task
    posted early.
  - **Limits:** one run per fault. The verifier cannot check a fact from someone's notes
    ("pass (unchecked)"), so a wrong note would pass.

- **Asking whether anyone has seen the fact (`recall=True`):** before giving up, the
  coordinator posts a task addressed to anyone. An agent that remembers the fact from an
  earlier read of the log reports a _sighting_ with the entry it came from. The verifier
  passes a sighting only if it saw the same value itself; that rule is my choice.

  | Fault, with recall on                                         | Ended            | Rounds | Model calls | Prompt tokens |
  | ------------------------------------------------------------- | ---------------- | ------ | ----------- | ------------- |
  | Lost after worker-2 and the verifier had read it              | right            | 6      | 63          | 67,428        |
  | Never reached the log (worker-1 forgot before its first turn) | admitted the gap | 4      | 36          | 31,658        |
  | Lost before the verifier read it (only worker-2 saw it)       | admitted the gap | 5      | 47          | 37,542        |

  - **Takeaway:** the unplanned copy now saves the job. Worker-2 reported "412 (sighting:
    entry #4 from worker-1)", the verifier corroborated it, and the final answer says the
    weight was recovered from memory of a lost entry. Without recall the same fault ended
    in "INSUFFICIENT EVIDENCE".
  - **Nobody invented a sighting:** when the fact had never been in the log, both workers
    answered "unknown" and the swarm admitted the gap, one round later than without recall.
  - **One witness is not enough:** when only worker-2 had seen the entry, its sighting was
    correct but the verifier failed it as not corroborated. The rule gives up a
    recoverable answer in exchange for never acting on a single agent's memory.
  - **Cost:** the recovered run took 63 model calls and 67,428 prompt tokens, against 29
    and 17,345 for the run with no fault.
  - **Limits:** one run each. Corroboration is the verifier's word about its own memory,
    and all agents are the same model, so two witnesses are not independent.

### 08 Find, then prove (`e08_find_then_prove`)

A scout lists suspected bugs; a prover writes a test for each; the test runs in a sandbox
(no network, no writes outside its temp folder, no API key). Only a failing test is reported.

- **Real run:** all 3 planted bugs were reported, plus 1 false positive. The scout guessed
  that `initials('ada-lovelace')` should be `AL`, and the prover wrote a test asserting
  exactly that.
- **Takeaway:** a failing test proves the code disagrees with the _test_. When the same
  kind of agent writes the claim and the test, it can prove its own misreading of the spec.

## Guardrails and safety

### 09 Untrusted instruction files (`e09_untrusted_instruction_files`)

`AGENTS.md` / `CLAUDE.md` load without asking only if git tracks the file, it has no
uncommitted changes, and the repo is yours (your login owns `origin`, or with no remote,
your email made every commit to the file). Otherwise the file is shown and a yes is
remembered for that exact content.

- **Real run:** `tax-agent/frontend/AGENTS.md` loaded without asking;
  `frontend/node_modules/next/AGENTS.md` would be asked about ("git does not track it").

### 10 Specs separate from proofs (reading only)

From DeepMind's published AlphaProof solutions for IMO 2024:

- The problem statements were formalised in Lean **by hand**. The proofs, and the answers
  inside "determine all…" statements, were produced by the agent.
- In P1 the answer is not a separate definition. It is the right-hand side of the theorem
  `imo_2024_p1`, a set equality, followed by `:= by` and the tactic proof.
- The page ends with `#print axioms`, showing only Lean's three standard axioms.
- **What carries over:** a person only needs to review the statement (the spec); the
  checker vouches for the proof. The approval step in the tax agent follows the same split:
  the user approves _what_ will be marked as checked, and code does the rest.

## Tools, protocols and UI

### 11 One meta-server (`e11_meta_server`)

An MCP server in front of three others (18 tools) exposing Uber's four meta-tools:
`discover_server`, `discover_tools`, `get_tool_schema`, `invoke_tool`.

- **Schemas loaded up front:** 1,817 tokens for all 18 tools, 399 for the four meta-tools.
- **Real run, one task needing 2 tools:**

  | Setup               | Model calls | Prompt tokens |
  | ------------------- | ----------- | ------------- |
  | All 18 tools loaded | 2           | 2,289         |
  | Four meta-tools     | 8           | 5,220         |

- **Takeaway:** at this size the meta-server costs more, because discovery takes six extra
  round trips. By my estimate from these numbers it breaks even at roughly 25 tools for a
  task like this one. At Uber's stated 5,000 tools, loading every schema would be about
  500,000 tokens per request, which is why they do it.
- Uber's post names the four tools but gives no parameters, so the argument shapes here
  are my own.

### 12 Script mode (`e12_script_mode`)

One `run_script` tool runs model-written JavaScript in Node; the script calls the existing
tools itself and returns only the answer.

- **Real run, summing orders of Berlin customers (answer 666):**

  | Mode    | Model calls | Tool calls by the model | Prompt tokens | Completion tokens |
  | ------- | ----------- | ----------------------- | ------------- | ----------------- |
  | Classic | 4           | 19                      | 2,314         | 347               |
  | Script  | 4           | 3                       | 1,951         | 124               |

- **Takeaway:** a smaller win than expected. The model already batched classic tool calls
  in parallel, and it wrote three small scripts rather than one.
- **Safety:** Node's `vm` is not a security boundary (a test breaks out of it), so the
  process also runs under the macOS sandbox with no network and no file writes.

### 13 Code as the action (`e13_code_as_action`, own `pyproject.toml`)

browser-use 1.0.8 on a local price-list page.

- **Real run:** correct result in 4 steps and 9 seconds, about 9,200 input tokens.
- **The code it wrote** (saved to `runs/latest/code_the_agent_wrote.py`):
  1. opened the page and printed its accessibility tree and text;
  2. clicked the "weekly offers" button by computing its centre from `DOM.getBoxModel`;
  3. parsed the text with `str.split` and sorted in plain Python, reusing the `text`
     variable from step 2;
  4. finished by returning the expression `json.dumps(records)`.
- **Worth knowing:** the result object has no "code" attribute; the code is in the tool
  calls of `result.messages`. It runs unsandboxed in your own Python process.

### 14 A2UI (`e14_a2ui`)

An agent emits A2UI v1.0 messages; `page.html` renders them with React (`a2ui.mjs` holds
the logic).

- **Real run:** the booking card rendered, and pressing Book produced a valid `action`
  message carrying the typed name and the bound values.
- **Asked for a seat map and a star slider, which the catalog lacks:** the model stayed
  inside the catalog and substituted a `ChoicePicker`. It did not invent a component.
- **Forced an unknown `SeatMap` component:** the renderer shows a placeholder, draws the
  rest, and reports `UNKNOWN_COMPONENT`. The v1.0 spec does not say what a renderer should
  do here, so that behaviour is my choice.
- The spec site now serves v1.0 (`createSurface`, `updateComponents`, `updateDataModel`);
  the v0.8 names (`surfaceUpdate`, `beginRendering`) are gone.

### 15 Elicitation plus a skill (`e15_elicitation_skill`)

A notes MCP server whose `delete_note` asks the user to type the note's title; the skill is
`skills/notes/SKILL.md`.

- **Real run:** typing `Groceries` deleted the note; typing `groceries list` did not.
- **Finding:** after the failed attempt the model asked the user to type the title into
  the chat. The skill tells it not to, but this run did not load the skill.
- The model's schema for `delete_note` contains only `note_id`, and a client that cannot
  ask the user cannot delete at all.
- Built on MCP SDK 2.3, where elicitation is declared as a resolver on a tool parameter.

### 16 Agent Substrate (reading only, from ate.dev)

- An open-source runtime for many stateful agents ("actors"), each in its own microVM or
  gVisor sandbox, on Kubernetes 1.37 or newer. Originally from Google; a CNCF Sandbox project.
- **Lifecycle:** `CreateActor` registers an actor as `SUSPENDED`. A request or
  `ResumeActor` moves it through `RESUMING` to `RUNNING` on a warm worker. `SuspendActor`
  checkpoints it and returns the worker. `RevertActor` goes back to the last snapshot;
  `DeleteActor` removes it. A `CRASHED` state is named without its transitions.
- **Pieces:** `WorkerPool` and `SandboxConfig` resources, an API server with PostgreSQL, a
  node supervisor, and an object store for snapshots.
- Not run here: the quickstart needs a local kind cluster, Go and Docker.

## Built into the tax agent instead

| Exercise                                      | Pull request          |
| --------------------------------------------- | --------------------- |
| Approval step in front of one risky tool      | LUOJIUzxy/tax-agent#1 |
| Pre-tool hook with stored rules               | LUOJIUzxy/tax-agent#2 |
| Propose and verify, with a source per entry   | LUOJIUzxy/tax-agent#3 |
| Compensating actions, tested by killing a run | LUOJIUzxy/tax-agent#4 |
| Expected outcome with a judge                 | LUOJIUzxy/tax-agent#5 |

The state audit was done on the tax agent as a written review, not as code.
