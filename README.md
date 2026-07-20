# crewai-code-harness

A Claude Code-style coding-agent harness rebuilt from scratch on [CrewAI](https://github.com/crewAIInc/crewAI).

The agent loop inside a tool like Claude Code is nothing special: send the model a task, run whatever tools it requests, feed the results back, repeat until there is a final answer. Anyone can write that loop in thirty lines — and a bare version of it falls apart on a real codebase: it reads the wrong files, loses the goal midway, and fills its context with output it no longer needs.

The difference is not the model. It is the **harness** — the ordinary code wrapped around the model that handles planning, tool execution, delegation, memory, and safety, while the model only decides the next step. The model is the brain; the harness is the hands.

This project rebuilds that harness layer by layer and maps each layer onto the CrewAI feature that provides it:

| Harness layer | What it solves | CrewAI feature |
|---|---|---|
| Agent loop | model decides → tools run → results feed back → repeat | `Crew.kickoff()` |
| File tools | read / list / write; files as external memory | `FileReadTool`, `DirectoryReadTool`, `FileWriterTool` |
| Custom tools | anything the built-ins don't cover | `@tool` decorator (docstring = the tool's manual) |
| Planning | context rot: the goal gets crowded out of context | `planning=True` (crew) + `reasoning=True` (agent) |
| Sub-agents | one context window is not enough for a large repo | `Process.hierarchical` + manager with `allow_delegation=True` |
| Sandbox | shell access must not touch the host machine | [E2B](https://e2b.dev) ephemeral VM via `E2BExecTool` / `E2BPythonTool` |
| Approvals | enforcement outside the model, not polite prompts | `@before_tool_call` hook + `Task(human_input=True)` |
| Memory | facts that survive across runs | `memory=True` (unified, LLM-curated) |
| Checkpoints | resume an interrupted run instead of restarting | `checkpoint=True` (JSON or SQLite stores) |

What the framework does **not** hand you — and where the real engineering lives: the prompts (each agent's role/goal/backstory), the execution environment (the sandbox has to be set up and wired in), and tool selection (which agent gets access to what).

## Architecture

```mermaid
flowchart TD
    U[User objective] --> P[Planner<br/>planning=True]
    P --> M[Engineering Lead<br/>manager, allow_delegation=True]
    M -->|delegate| E[Codebase Explorer<br/>read + list tools]
    M -->|delegate| C[Software Engineer<br/>file tools + sandbox, reasoning=True]
    M -->|delegate| T[Test Runner<br/>run_tests via sandbox]
    E -->|repo map| M
    C -->|edits account.py| W[(workspace/)]
    T --> S[E2B sandbox VM<br/>pytest tests/ -q]
    S -->|pass / fail| M
    G{{"@before_tool_call approval gate"}} -.gates.- C
    G -.gates.- T
    H{{"human_input=True<br/>final answer review"}} -.gates.- M
    M --> MEM[(memory=True<br/>facts across runs)]
    M --> CKPT[(checkpoint=True<br/>resume points)]
```

The manager sees conclusions, not intermediate steps: each specialist works in its own context and returns a summary, which is what keeps a large-repo task inside a single run.

## Code map

| File | Responsibility |
|---|---|
| `code_harness.py` | The entire harness, assembled in 8 commented layers: model, file tools, E2B sandbox + custom `run_tests` tool, the three specialists, the manager, the task with its human approval gate, the `before_tool_call` permission hook, and the crew (planning, memory, checkpointing). Run this. |
| `workspace/account.py` | The test bed: a small `BankAccount` class with two planted bugs (no overdraft check; `transfer` credits the sender instead of the recipient). |
| `workspace/tests/test_account.py` | Five pytest tests — three fail against the buggy implementation, two pass. The agent's rule: fix `account.py` only, never the tests. |
| `requirements.txt` | CrewAI (+tools, +E2B extras), python-dotenv, pytest. |
| `.env.example` | Every key the harness reads, with notes on which are optional. |

How the pieces fit: `code_harness.py` builds the crew and kicks it off with one objective — make the failing suite pass. The planner pins a roadmap into context, the manager delegates (explore → edit → test), all shell/Python runs inside the E2B VM, sensitive tool calls stop at the stdin approval gate, and the run ends only when `pytest` reports 5/5 and you approve the answer. Facts learned along the way land in memory; checkpoints land on disk after each completed task.

## Run it

Python 3.11+.

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in: OPENROUTER_API_KEY, E2B_API_KEY, OPENAI_API_KEY
python code_harness.py
```

You will be asked to approve gated tool calls (file writes, sandbox commands) on stdin, and once more when the crew presents its final answer. Expected outcome on the bundled test bed: the suite goes from **3 failing / 2 passing to 5 passing**, with only `account.py` modified.

To verify the starting state yourself without any agent:

```bash
cd workspace && python -m pytest tests/ -q   # 3 failed, 2 passed
```

Notes:

- No E2B key → the sandbox tools and `run_tests` are simply never defined; there is deliberately no unsandboxed fallback.
- `memory=True` uses OpenAI's `text-embedding-3-large` by default regardless of `MODEL`; point the crew at another embedder or disable memory to skip that key.
- A harness is not free: planning, delegation, and looping all add API calls. Some scaffolding is a workaround for today's model limits rather than a permanent requirement.

## References

- Reference implementation this project follows: [ai-engineering-hub / build-code-harness](https://github.com/patchy631/ai-engineering-hub/tree/main/build-code-harness)
- [CrewAI](https://github.com/crewAIInc/crewAI) · [CrewAI docs](https://docs.crewai.com/)
- [E2B sandboxes](https://e2b.dev)
