"""A Claude Code-style coding-agent harness rebuilt on CrewAI.

The model is the brain: it only ever decides the next step. Everything else --
planning, tool execution, delegation, sandboxing, memory, approvals -- is the
harness, and that is what this file assembles, one layer at a time.
"""

import os

from dotenv import load_dotenv

load_dotenv()

from crewai import LLM, Agent, Crew, Process, Task
from crewai_tools import DirectoryReadTool, FileReadTool, FileWriterTool

# ---------------------------------------------------------------------------
# 1) The brain. Any LiteLLM-supported model string works here; the harness is
#    deliberately model-agnostic (Anthropic, OpenAI, Google, ...).
# ---------------------------------------------------------------------------
MODEL = os.getenv("MODEL", "openrouter/anthropic/claude-sonnet-4-6")
llm = LLM(model=MODEL)

# ---------------------------------------------------------------------------
# 2) The hands: filesystem tools. read/list/write map onto the primitives a
#    coding agent needs, and they double as external memory -- a big search
#    result can be written to a file and only its *name* kept in context.
# ---------------------------------------------------------------------------
read_file = FileReadTool()
write_file = FileWriterTool()  # overwrite-on-write; an "edit" is read-then-write
list_dir = DirectoryReadTool()
filesystem_tools = [read_file, write_file, list_dir]

# ---------------------------------------------------------------------------
# 3) The sandbox. Shell and Python execute inside an E2B VM that is created
#    fresh for the session and destroyed afterwards, so even an approved
#    command can never touch the host machine. There is intentionally no
#    unsandboxed fallback: without an E2B key these tools simply don't exist.
# ---------------------------------------------------------------------------
sandbox_tools = []
exec_tool = None
if os.getenv("E2B_API_KEY"):
    from crewai_tools import E2BExecTool, E2BPythonTool

    exec_tool = E2BExecTool()
    sandbox_tools = [exec_tool, E2BPythonTool()]

# A custom tool via the @tool decorator. The docstring is the tool's manual:
# it tells the model what the tool does and when to reach for it. The tool
# routes through the same E2B instance, so "run the tests" is still sandboxed.
from crewai.tools import tool

if exec_tool is not None:

    @tool("run_tests")
    def run_tests(path: str = "tests/") -> str:
        """Run the pytest suite at the given path inside the sandbox and return the result."""
        return exec_tool.run(command=f"pytest {path} -q")

    custom_tools = [run_tests]
else:
    custom_tools = []

# ---------------------------------------------------------------------------
# 4) The helpers (sub-agents). Each specialist works in its own context and
#    hands back a summary, so the manager never has to hold every file it
#    took to find an answer. role/goal/backstory IS the system prompt --
#    tuning these is the part of the harness no framework flag replaces.
# ---------------------------------------------------------------------------
explorer = Agent(
    role="Codebase Explorer",
    goal="Map the repository and surface the files relevant to the task.",
    backstory=(
        "You read directories and files to build an accurate picture of the "
        "code before any change is made. You never guess at file contents -- "
        "you read them."
    ),
    tools=[read_file, list_dir],
    llm=llm,
    verbose=True,
)

coder = Agent(
    role="Software Engineer",
    goal="Implement the requested change by editing files on disk.",
    backstory=(
        "You write minimal, correct edits. You read a file before you "
        "overwrite it and keep every change scoped to the task at hand."
    ),
    tools=filesystem_tools + sandbox_tools,
    llm=llm,
    # Agent-level reasoning: reflect on the task, draft a plan, refine it
    # (up to max_reasoning_attempts), then inject it before acting. Distinct
    # from crew-level planning below -- this agent thinks through its OWN
    # approach, which matters because disk edits are the hardest to undo.
    reasoning=True,
    verbose=True,
)

tester = Agent(
    role="Test Runner",
    goal="Run the project's tests in the sandbox and report pass/fail with output.",
    backstory=(
        "You execute commands in an isolated sandbox and report exactly what "
        "happened. You never claim a test passed without running it."
    ),
    tools=sandbox_tools + [read_file] + custom_tools,
    llm=llm,
    verbose=True,
)

# ---------------------------------------------------------------------------
# 5) The orchestrator. Process.hierarchical gives the crew a manager that
#    delegates to the specialists and combines their results -- the framework
#    analogue of a lead agent spawning sub-agents. Note allow_delegation is
#    OFF by default; the manager explicitly needs it on.
# ---------------------------------------------------------------------------
manager = Agent(
    role="Engineering Lead",
    goal="Break the request into steps and delegate each to the right specialist.",
    backstory=(
        "You own the outcome. You decide who does what, review their results, "
        "and only finish once the change is implemented and the tests have "
        "actually run."
    ),
    llm=llm,
    allow_delegation=True,
    verbose=True,
)

# ---------------------------------------------------------------------------
# 6) The task. One open-ended objective; the planner and the manager
#    decompose it. human_input=True is the late approval gate: the crew
#    pauses with its finished answer and waits for a human verdict on stdin
#    (webhook-based HITL exists for crews running behind a web app).
# ---------------------------------------------------------------------------
task = Task(
    description=(
        "In the working directory ./workspace, {objective}. "
        "Explore the code first, make the change, then run the tests and report."
    ),
    expected_output="A summary of the files changed and the final test output.",
    human_input=True,
)

# ---------------------------------------------------------------------------
# 7) The early approval gate. Task(human_input=True) reviews the *finished*
#    answer; this hook intercepts a sensitive tool call *before* it runs and
#    can veto it. Enforcement lives outside the model -- a prompt asking the
#    model to be careful is not a safeguard, a gate that returns False is.
# ---------------------------------------------------------------------------
from crewai.hooks import before_tool_call

GATED_TOOLS = {write_file.name, "run_tests", *(t.name for t in sandbox_tools)}


@before_tool_call
def require_approval(context):
    if context.tool_name in GATED_TOOLS:
        response = input(
            f"Approve {context.tool_name} with input {context.tool_input}? [yes/no] "
        )
        if response.strip().lower() != "yes":
            return False  # blocks the call; the agent is told it was denied
    return None  # let it through unchanged


# ---------------------------------------------------------------------------
# 8) The loop, the plan, the memory, the checkpoints.
#    - crew.kickoff() IS the agent loop: model decides, tools run, results
#      feed back, repeat until a final answer with no tool calls.
#    - planning=True: an AgentPlanner writes a step-by-step plan up front and
#      keeps it in context -- the antidote to context rot (the planner LLM
#      defaults to gpt-4o-mini; swap it like any other model).
#    - memory=True: a unified, LLM-curated memory. After each task, useful
#      facts are extracted and stored; future runs retrieve what's relevant.
#      Shared by all agents in the crew unless one brings its own.
#    - checkpoint=True: a snapshot after every completed task (config, task
#      state, memory, intermediate results, history) so an interrupted run
#      resumes instead of restarting. JSON or SQLite stores are built in;
#      Crew, Flow, and Agent all accept `checkpoint`, children inherit.
# ---------------------------------------------------------------------------
crew = Crew(
    agents=[explorer, coder, tester],
    tasks=[task],
    manager_agent=manager,
    process=Process.hierarchical,
    planning=True,
    planning_llm=LLM(model=os.getenv("PLANNING_MODEL", "openrouter/openai/gpt-4o-mini")),
    memory=True,
    checkpoint=True,
    verbose=True,
)

if __name__ == "__main__":
    # A concrete, automatically checkable objective: ./workspace ships a
    # pytest suite that starts at 3 failing / 2 passing because of two real
    # bugs. The rule of the exercise: fix the implementation, never the tests.
    result = crew.kickoff(
        inputs={
            "objective": (
                "make the failing pytest suite pass. Users report two bugs "
                "in account.py: withdrawals can overdraw an account past zero, "
                "and a transfer does not move money into the recipient's "
                "account. Read account.py and the tests under tests/, fix ONLY "
                "account.py (never edit a test), and run `pytest tests/ -q` "
                "until every test passes."
            ),
        }
    )
    print(result)
