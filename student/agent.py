"""Your agent. You may change everything in this file.

The harness calls solve(task, model, env) once per project:
- task: what the project is, where its workspace is, your tools' help text and the limits
  (see testagent/run.py, class Task).
- model: the course model with the project's token budget. Call model.query(messages) as often as
  you like; it raises LimitsExceeded when the budget is used up. It is the only model you may use.
- env: a shell in the workspace. env.execute({"command": "ls"}) runs a command there.

Write your new tests into tests_new/ in the workspace. Whatever is there when solve() returns is kept.

The starter agent below is plain mini-swe-agent: one loop with one prompt. Replace it with whatever
design you like (several phases, several conversations, your own loop), as long as every model call
goes through `model`.
"""

import json
import shlex
from pathlib import Path

import yaml
from minisweagent.agents.default import DefaultAgent


# Testing technique configuration
ENABLE_STATIC_ANALYSIS = True
ENABLE_EP_BVA = True
ENABLE_MODEL_BASED = True
ENABLE_METAMORPHIC = True

# Compact static analysis
STATIC_ANALYSIS_TOP_K = 10

# Compact EP/BVA
EP_BVA_TOP_K = 5
EP_BVA_MAX_CANDIDATES = 6

# Compact state discovery
STATE_MODEL_TOP_K = 3

# Compact metamorphic analysis
METAMORPHIC_TOP_K = 5
METAMORPHIC_MAX_SOURCES = 6
METAMORPHIC_MAX_CASES = 4


def run_static_analysis(task, env) -> str:
    """Run static analysis and return ranked testing targets."""

    if not ENABLE_STATIC_ANALYSIS:
        return "Static analysis is disabled."

    package = shlex.quote(str(task.package))

    command = (
        f"static_analysis {package} "
        f"--summary --top {STATIC_ANALYSIS_TOP_K}"
    )

    try:
        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:
            return (
                "Static analysis failed. "
                "Continue with manual project exploration."
            )

        output = json.loads(result["output"])

        return json.dumps(output, separators=(",", ":"))

    except Exception as error:
        return (
            f"Static analysis unavailable: {error}. "
            "Continue with manual project exploration."
        )


def run_ep_bva(task, env) -> str:
    """Generate targeted EP/BVA candidates."""

    if not ENABLE_EP_BVA:
        return "EP/BVA is disabled."

    package = shlex.quote(str(task.package))

    command = (
        f"ep_bva --from-source {package} "
        f"--top {EP_BVA_TOP_K} "
        f"--summary "
        f"--max-candidates {EP_BVA_MAX_CANDIDATES}"
    )

    try:
        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:
            return (
                "EP/BVA analysis failed. "
                "Continue with manual input analysis."
            )

        output = json.loads(result["output"])

        return json.dumps(
            output,
            separators=(",", ":")
        )

    except Exception as error:
        return (
            f"EP/BVA unavailable: {error}. "
            "Continue with manual input analysis."
        )


def run_state_model(task, env) -> str:
    """Discover promising model-based testing targets."""

    if not ENABLE_MODEL_BASED:
        return "Model-based testing is disabled."

    package = shlex.quote(str(task.package))

    command = (
        f"state_model --from-source {package} "
        f"--summary --top {STATE_MODEL_TOP_K}"
    )

    try:

        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:
            return (
                "State model discovery failed. "
                "Continue with other testing techniques."
            )

        output = json.loads(result["output"])

        return json.dumps(
            output,
            separators=(",", ":")
        )

    except Exception as error:

        return (
            f"State model discovery unavailable: {error}. "
            "Continue with other testing techniques."
        )


def run_metamorphic(task, env) -> str:
    """Generate static-guided metamorphic testing candidates."""

    if not ENABLE_METAMORPHIC:
        return "Metamorphic testing is disabled."

    package = shlex.quote(str(task.package))

    command = (
        f"metamorphic --from-source {package} "
        f"--top {METAMORPHIC_TOP_K} "
        f"--max-sources {METAMORPHIC_MAX_SOURCES} "
        f"--max-cases {METAMORPHIC_MAX_CASES} "
        f"--summary"
    )

    try:

        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:
            return (
                "Metamorphic analysis failed. "
                "Continue with other testing techniques."
            )

        output = json.loads(result["output"])

        return json.dumps(
            output,
            separators=(",", ":")
        )

    except Exception as error:

        return (
            f"Metamorphic analysis unavailable: {error}. "
            "Continue with other testing techniques."
        )

# Agent execution control
INITIAL_EXPLORATION_LIMIT = 4
PROGRESS_CHECK_INTERVAL = 2

# Conversation context management
MAX_CONTEXT_TURNS = 6
MAX_OBSERVATION_CHARS = 3000

# Token budget management
LOW_TOKEN_THRESHOLD = 80000
CRITICAL_TOKEN_THRESHOLD = 30000


def build_managed_context(
    messages,
    max_turns=MAX_CONTEXT_TURNS,
    max_observation_chars=MAX_OBSERVATION_CHARS
):
    """Construct a bounded model context without changing the trajectory."""

    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    if max_observation_chars < 100:
        raise ValueError("Observation limit is too small")

    # Preserve the original system and task prompts.
    initial_messages = messages[:2]

    # Locate assistant turns. Each turn may contain one or
    # more tool calls followed by their observations.
    assistant_indices = [
        index
        for index, message in enumerate(messages)
        if index >= 2
        and message.get("role") == "assistant"
    ]

    # Retain complete recent interaction groups.
    if len(assistant_indices) > max_turns:

        start_index = assistant_indices[-max_turns]

        recent_messages = messages[start_index:]

    else:

        recent_messages = messages[2:]

    selected = initial_messages + recent_messages

    managed = []

    for message in selected:

        # Copy the message so the original is preserved.
        copied = dict(message)

        if copied.get("role") == "tool":

            content = copied.get("content", "")

            if (
                isinstance(content, str)
                and len(content) > max_observation_chars
            ):

                marker = (
                    "\n[Observation shortened by "
                    "context manager. Re-read a focused "
                    "section if necessary.]\n"
                )

                available = (
                    max_observation_chars - len(marker)
                )

                head_size = available // 2
                tail_size = available - head_size

                copied["content"] = (
                    content[:head_size]
                    + marker
                    + content[-tail_size:]
                )

        managed.append(copied)

    return managed



def count_generated_test_files(env, directory):
    """Count generated pytest files without using the LLM."""

    directory = shlex.quote(str(directory))

    command = (
        f"find {directory} -type f "
        f"-name 'test_*.py' -print"
    )

    try:

        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:
            return None

        return len([
            line
            for line in result.get("output", "").splitlines()
            if line.strip()
        ])

    except Exception:
        return None



class ControlledTestingAgent(DefaultAgent):
    """Testing agent with managed context and progress controls."""

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.control_events = []

        self.low_budget_warning_sent = False
        self.critical_budget_warning_sent = False

        self.context_statistics = []

    def add_control_message(self, content):
        """Add an execution-time instruction to the agent."""

        message = self.model.format_message(
            role="user",
            content=content
        )

        self.add_messages(message)

        self.control_events.append({
            "model_calls": self.n_calls,
            "message": content,
            "tokens_left": getattr(
                self.model,
                "tokens_left",
                None
            )
        })

    def monitor_progress(self):
        """Intervene when exploration delays test generation."""

        directory = self.extra_template_vars.get(
            "new_tests_dir",
            "tests_new"
        )

        calls = self.n_calls

        if calls < INITIAL_EXPLORATION_LIMIT:
            return

        if (
            calls - INITIAL_EXPLORATION_LIMIT
        ) % PROGRESS_CHECK_INTERVAL != 0:
            return

        test_files = count_generated_test_files(
            self.env,
            directory
        )

        if test_files == 0:

            self.add_control_message(
                f"PROGRESS CONTROL: You have completed "
                f"{calls} model calls but have not written "
                f"any pytest test files. "
                f"Stop broad project exploration. "
                f"Use the documentation and analysis "
                f"already available to select one well-supported "
                f"testing target. "
                f"Your next action should create a meaningful "
                f"test_*.py file in {directory}. "
                f"Write a small batch of specification-supported "
                f"tests, then validate them before exploring "
                f"another target."
            )

    def monitor_budget(self):
        """Adapt priorities to the remaining course token budget."""

        remaining = getattr(
            self.model,
            "tokens_left",
            None
        )

        if remaining is None or remaining <= 0:
            return

        if remaining <= CRITICAL_TOKEN_THRESHOLD:

            if not self.critical_budget_warning_sent:

                self.critical_budget_warning_sent = True

                self.add_control_message(
                    f"CRITICAL TOKEN BUDGET: Approximately "
                    f"{remaining} tokens remain. "
                    f"Do not perform broad source exploration. "
                    f"Preserve existing meaningful tests. "
                    f"If no tests exist, immediately write "
                    f"a small specification-supported test file. "
                    f"Otherwise prioritize validation, "
                    f"essential corrections and submission. "
                    f"Submit before the remaining budget expires."
                )

        elif remaining <= LOW_TOKEN_THRESHOLD:

            if not self.low_budget_warning_sent:

                self.low_budget_warning_sent = True

                self.add_control_message(
                    f"LOW TOKEN BUDGET: Approximately "
                    f"{remaining} tokens remain. "
                    f"Prioritize executable tests over further "
                    f"exploration. Write any remaining "
                    f"high-confidence tests, validate them "
                    f"and prepare for submission."
                )

    def step(self):
        """Monitor progress before the normal agent step."""

        self.monitor_progress()

        self.monitor_budget()

        return super().step()

    def query(self):
        """Query the course model using bounded context."""

        full_messages = self.messages

        managed_messages = build_managed_context(
            full_messages
        )

        managed_length = len(managed_messages)

        full_chars = sum(
            len(str(message.get("content", "")))
            for message in full_messages
        )

        managed_chars = sum(
            len(str(message.get("content", "")))
            for message in managed_messages
        )

        self.context_statistics.append({
            "call": self.n_calls + 1,
            "full_messages": len(full_messages),
            "managed_messages": managed_length,
            "full_characters": full_chars,
            "managed_characters": managed_chars,
            "tokens_left_before_call": getattr(
                self.model,
                "tokens_left",
                None
            )
        })

        # Temporarily expose the managed context to
        # the inherited query implementation.
        self.messages = managed_messages

        try:

            # Preserve DefaultAgent's step limits,
            # cost accounting and course model access.
            return super().query()

        finally:

            # Retain messages added by the inherited query.
            new_messages = self.messages[managed_length:]

            # Restore the original full trajectory.
            self.messages = full_messages

            self.messages.extend(new_messages)

    def serialize(self, *extra_dicts):
        """Preserve additional architectural measurements."""

        return super().serialize(
            *extra_dicts,
            {
                "hybrid_control": {
                    "control_events": self.control_events,
                    "context_statistics":
                        self.context_statistics,
                    "configuration": {
                        "initial_exploration_limit":
                            INITIAL_EXPLORATION_LIMIT,
                        "progress_check_interval":
                            PROGRESS_CHECK_INTERVAL,
                        "max_context_turns":
                            MAX_CONTEXT_TURNS,
                        "max_observation_chars":
                            MAX_OBSERVATION_CHARS,
                        "low_token_threshold":
                            LOW_TOKEN_THRESHOLD,
                        "critical_token_threshold":
                            CRITICAL_TOKEN_THRESHOLD
                    }
                }
            }
        )


def solve(task, model, env) -> None:

    # Phase 1: Load prompts
    prompts = yaml.safe_load(
        (Path(task.student_dir) / "prompts" / "agent.yaml")
        .read_text()
    )

    # Phase 2: Static analysis
    static_analysis_results = run_static_analysis(
        task, env
    )

    # Phase 3: Equivalence partitioning and BVA
    ep_bva_results = run_ep_bva(
        task, env
    )

    # Phase 4: Stateful class discovery
    state_model_results = run_state_model(
        task, env
    )

    # Phase 5: Metamorphic testing
    metamorphic_results = run_metamorphic(
        task, env
    )

    # Phase 6: Initialize LLM agent
    agent = ControlledTestingAgent(
        model,
        env,
        system_template=prompts["system_template"],
        instance_template=prompts["instance_template"],
        step_limit=task.step_limit,
        cost_limit=0,
        output_path=task.trajectory_path,
    )


    # Phase 7: Generate targeted tests
    agent.run(
        project=task.project,
        package=task.package,
        summary=task.summary,
        new_tests_dir=task.new_tests_dir,
        max_tests=task.max_tests,
        tools=task.tools,

        static_analysis=static_analysis_results,
        ep_bva=ep_bva_results,
        state_model=state_model_results,
        metamorphic=metamorphic_results,

        static_analysis_enabled=ENABLE_STATIC_ANALYSIS,
        ep_bva_enabled=ENABLE_EP_BVA,
        model_based_enabled=ENABLE_MODEL_BASED,
        metamorphic_enabled=ENABLE_METAMORPHIC,
    )
