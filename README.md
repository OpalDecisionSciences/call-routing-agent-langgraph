# Call-routing agent in LangGraph

A small, complete agent: it reads a transcript of a phone call to a plumbing, electrical or HVAC
business, classifies it with structured output, routes emergencies to the owner and everything else
into a booking summary, and scores itself against labeled calls. Built in one afternoon
(December 14, 2026) to show how I work in LangGraph. It is modeled on the production voice agent
I run for trade businesses, but contains none of that product's code, prompts, configuration or
transcripts. Every call in `data/` was written for this repository.

```
START -> classify -> (route) -> notify_owner    -> evaluate -> END
                             -> booking_summary -> evaluate -> END
```

| Node | What it does | Deterministic? |
|---|---|---|
| `classify` | Claude with a Pydantic schema: intent, emergency level, trade, job details, confidence | model |
| `route` | conditional edge: `emergency` -> owner, otherwise booking | yes |
| `notify_owner` | writes the owner text; the owner decides the level, the agent only flags | yes |
| `booking_summary` | structured summary with priority and a missing-callback-number flag | yes |
| `evaluate` | compares to the label; a missed emergency is counted as the expensive error | yes |

Design choices, stated so they can be argued with:

- **The model does one job.** Classification is the only non-deterministic step. Routing, acting and
  scoring are plain code, because deterministic software is the more dependable choice where it is enough.
- **The owner decides.** The agent never declares an emergency on its own authority; it flags, with its
  confidence, and hands the decision to a person. `emergency` is reserved for active hazard right now.
- **Evaluation is asymmetric.** A missed emergency (false negative) is reported separately from a false
  alarm, because the two errors do not cost the same.
- **Tests do not need the network.** A keyword classifier stands in for the model so the graph, router,
  checkpointing and scorer are tested deterministically. The real model runs in `run_demo.py`.
- **Checkpointing is on** (`InMemorySaver`), one thread per call, so state after any node can be inspected
  and a run can resume.

## Run

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q            # 8 tests, no API calls

echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env   # git-ignored; never committed
.venv/bin/python run_demo.py            # runs the 10 synthetic calls through Claude, prints the scorecard
```

## Layout

```
call_router/
  schemas.py    Pydantic structured outputs (CallClassification, JobDetails)
  state.py      the graph's TypedDict state
  classify.py   the model node; the classifier is injected so tests swap in a fake
  nodes.py      route(), notify_owner(), booking_summary()
  evaluate.py   per-call evaluation + dataset summary
  graph.py      build_graph(), run_call()
data/synthetic_calls.json   10 labeled synthetic calls (3 trades, 4 emergencies)
tests/                      router, graph, checkpoint and evaluator tests
run_demo.py                 live run with Claude
```

## What I would add next

Per-call cost and latency on the scorecard; a second judge model to grade `details.problem` for faithfulness;
a human-review queue node for `elevated` calls below a confidence threshold; and a replay of recorded
checkpoints after a prompt change, to see which calls flipped.
