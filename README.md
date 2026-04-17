# Multi-turn Branching Eval Example

This directory contains a minimal Braintrust eval for a branching, multi-turn agent. It is designed to answer a specific customer question:

How do you evaluate a conversation where the agent can validly branch based on tool output, even though the dataset row is static?

The answer in this example is:

- keep one dataset row per conversation
- put tool fixtures inside the row
- run a real agent against those fixtures
- score the whole trace once, and emit one score per assistant turn from that trace

## What this demonstrates

[multi_turn_branching_eval.py](/Users/dpg/repos/demos/multi-turn/multi_turn_branching_eval.py) shows four things:

1. A real agent built with the OpenAI Agents SDK.
2. Tool mocking through runtime dependency injection instead of hardcoded test branches.
3. A multi-turn conversation executed with a shared Agents SDK `SQLiteSession`.
4. A Braintrust trace-level scorer that iterates through every `llm` span and returns multiple scores, including one per assistant turn.
5. A `ClosedQA`-style LLM judge applied separately to each assistant turn.
6. A harder scenario set that checks ambiguous follow-ups, zero-route cases, and route-selection correctness.

## Architecture

There are three layers:

### 1. Agent layer

The example agent is a small mileage-expense assistant with two tools:

- `lookup_routes`
- `log_mileage_expense`

Its instructions are deliberately principle-based rather than policy-by-policy. The agent is told to:

- use tools to gather route information
- ask a concise clarification question when the route information is ambiguous
- complete the logging action when the tool output is sufficient
- avoid inventing route details or claiming actions it did not take

That keeps the example closer to a real agent while still making the eval measurable.

### 2. Dependency injection and mocks

The agent tools do not call Google Maps directly. They depend on a `RouteService` interface.

There are two implementations in the file:

- `RealRouteService`
- `FixtureRouteService`

The eval task uses `FixtureRouteService`, which reads the tool output from the dataset row. That means the customer can control the branch without rewriting agent logic.

This is the important point:

- the agent does not need to know it is being mocked
- the tool sees the same interface either way
- the eval row controls the world the agent runs in

In a customer codebase, the only code change needed is introducing an injectable seam between the tool and the external API client.

### 3. Braintrust tracing and scoring

The eval logs one Braintrust `llm` span per assistant turn and one `tool` span per tool invocation.

The scorer uses:

- `trace.get_spans(span_type=["llm"])` to iterate over every assistant turn
- `return [Score(...), Score(...)]` to emit multiple named metrics from one trace-level scorer
- `ClosedQA` to judge each assistant turn against a natural-language criterion for that turn

Each assistant turn is emitted with the same score name, `turn_quality`, so Braintrust can aggregate those turn-level judgments across the full dataset. Turn identity lives in metadata, not in the score name.

The scorer returns:

- one `ClosedQA`-backed `turn_quality` score per assistant turn
- `turn_count_match`
- `branch_correctness`
- `task_completion`
- `final_state_correctness`
- `trajectory_quality`
- `conversation_success`

That gives the user both per-turn visibility and a conversation-level outcome.

## Dataset design

Each dataset row represents one full conversation scenario.

Each row includes:

- `input.trip`
- `input.user_turns`
- `input.tool_fixtures`
- `expected.branch`
- `expected.turn_rubrics`
- `expected.conversation_criteria`

Each `turn_rubrics` entry is a natural-language evaluation criterion, not a hardcoded string match. That makes it much easier to express acceptable behavior for branches like:

- "ask the user to choose between multiple routes"
- "log the selected route after the user chooses one"

This is the recommended pattern for static offline evals with branching behavior.

Instead of trying to mutate turn 2 input after turn 1 runs, the row already defines:

- the user turns for the conversation
- the tool result that should drive the branch
- the rubric for each assistant turn

## Why this fits the customer use case

The customer’s issue is that a live Google Maps result can change the branch, but their dataset is static.

This example resolves that by making the eval deterministic:

- the same user request can appear in multiple rows
- each row can carry a different tool fixture
- the branch becomes intentional and testable

For example:

- one row where the tool returns a single route and the agent should log directly
- one row where the tool returns multiple routes and the user later picks `I-280 N`
- one row where the user follow-up is still ambiguous and the agent should clarify again
- one row where the tool returns zero routes and the agent should avoid claiming success

That is more reliable than trying to compare a dynamic agent response to one fixed `expected` string.

In practice, the harder scenario set produced more useful signal than the original easy benchmark: the aggregate branch and trajectory scores became more informative than per-turn `ClosedQA` alone.

## Quick start

From this directory, create a local virtualenv and install dependencies with `uv`:

```bash
cd /Users/dpg/repos/demos/multi-turn
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Set the required environment variables:

```bash
export OPENAI_API_KEY=...
export BRAINTRUST_API_KEY=...
```

Or copy the example env file and fill it in:

```bash
cp .env.example .env
```

Then run the eval:

```bash
braintrust eval multi_turn_branching_eval.py
```

If you prefer, you can also run it without activating the venv:

```bash
cd /Users/dpg/repos/demos/multi-turn
uv venv
uv pip install -r requirements.txt
.venv/bin/braintrust eval multi_turn_branching_eval.py
```

## What is included

This example directory is intentionally self-contained:

- [multi_turn_branching_eval.py](/Users/dpg/repos/demos/multi-turn/multi_turn_branching_eval.py): the agent, fixtures, eval task, and trace scorer
- [requirements.txt](/Users/dpg/repos/demos/multi-turn/requirements.txt): Python packages needed to run the example
- [.env.example](/Users/dpg/repos/demos/multi-turn/.env.example): sample environment variables to fill in locally
- [.env](/Users/dpg/repos/demos/multi-turn/.env): local env file for your machine
- [README.md](/Users/dpg/repos/demos/multi-turn/README.md): setup and architecture explanation
- [.gitignore](/Users/dpg/repos/demos/multi-turn/.gitignore): keeps the local venv and caches out of the repo

## Environment requirements

You need:

- a Python version that can install `braintrust`, `autoevals`, and `openai-agents`
- an `OPENAI_API_KEY` for the agent and `ClosedQA`
- a `BRAINTRUST_API_KEY` for logging the eval run to Braintrust

Optional:

- if you want to adapt this to real production tools later, replace `FixtureRouteService` with a real implementation behind the same interface

## Adapting this to a customer’s agent

If the customer already has an agent, the recommended migration path is:

1. Keep the agent logic.
2. Move external API access behind a service interface.
3. Pass a fake implementation during evals.
4. Put tool fixtures in dataset rows.
5. Replace turn-by-turn exact-match scoring with a trace-level scorer that emits per-turn metrics.

That keeps the eval realistic without depending on nondeterministic live APIs.

## Limitations

This example is intentionally small.

- The fixture service is in-memory and eval-specific.
- The scoring output is only as good as the per-turn criteria you define.
- `ClosedQA` can still be more lenient than outcome or trajectory-based metrics, so the aggregate scores remain important.

If you want to push this further, the next step is:

- keep the same agent pattern
- keep the same trace-level scorer shape
- refine the per-turn `ClosedQA` criteria or replace them with a richer hybrid scorer

## Files

- [multi_turn_branching_eval.py](/Users/dpg/repos/demos/multi-turn/multi_turn_branching_eval.py): agent, fixtures, eval task, and trace scorer
- [requirements.txt](/Users/dpg/repos/demos/multi-turn/requirements.txt): installable dependencies for the example
- [.env.example](/Users/dpg/repos/demos/multi-turn/.env.example): example local environment file
- [.env](/Users/dpg/repos/demos/multi-turn/.env): local environment file template for immediate use
- [README.md](/Users/dpg/repos/demos/multi-turn/README.md): explanation of the approach and setup
- [.gitignore](/Users/dpg/repos/demos/multi-turn/.gitignore): local environment hygiene
