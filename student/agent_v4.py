"""Hybrid V4: technique-specific phased testing agent.

Each testing phase uses a fresh conversation while sharing
the course model, token budget and target project workspace.

The final phase independently reviews generated test oracles.
Automatic quality control runs throughout execution.
"""

import json
import shlex
from pathlib import Path

import yaml
from minisweagent.agents.default import DefaultAgent


# ============================================================
# Configuration
# ============================================================

ENABLE_STATIC_ANALYSIS = True
ENABLE_EP_BVA = True
ENABLE_MODEL_BASED = True
ENABLE_METAMORPHIC = True
ENABLE_QUALITY_CONTROL = True
ENABLE_ORACLE_REVIEW = True

STATIC_ANALYSIS_TOP_K = 10

EP_BVA_TOP_K = 5
EP_BVA_MAX_CANDIDATES = 6

STATE_MODEL_TOP_K = 3

METAMORPHIC_TOP_K = 5
METAMORPHIC_MAX_SOURCES = 6
METAMORPHIC_MAX_CASES = 4

# Smaller conversation windows for focused phases.
MAX_CONTEXT_TURNS = 4
MAX_OBSERVATION_CHARS = 3000

INITIAL_EXPLORATION_LIMIT = 3
PROGRESS_CHECK_INTERVAL = 2

QUALITY_FEEDBACK_MAX_CHARS = 2000

# Phase-specific budget allocation.
EP_BVA_BUDGET = 120000
MODEL_BASED_BUDGET = 120000
METAMORPHIC_BUDGET = 80000
ORACLE_REVIEW_BUDGET = 60000

GLOBAL_TOKEN_RESERVE = 20000

# Minimum estimated headroom before another request.
MIN_REQUEST_HEADROOM = 8000

# Limit initial deterministic analysis context.
MAX_ANALYSIS_CHARS = 10000


# ============================================================
# Deterministic analysis helpers
# ============================================================

def execute_analysis(env, command, label):
    """Execute a deterministic analysis tool."""

    try:

        result = env.execute({
            "command": command,
            "timeout": 120
        })

        if result.get("returncode") != 0:

            return (
                f"{label} failed. "
                "Use focused specification exploration."
            )

        data = json.loads(result["output"])

        content = json.dumps(
            data,
            separators=(",", ":")
        )

        if len(content) > MAX_ANALYSIS_CHARS:

            content = (
                content[:MAX_ANALYSIS_CHARS]
                + "\n[Analysis shortened. "
                "Request focused results if needed.]"
            )

        return content

    except Exception as error:

        return f"{label} unavailable: {error}"


def run_static_analysis(task, env):

    if not ENABLE_STATIC_ANALYSIS:
        return "Static analysis disabled."

    package = shlex.quote(str(task.package))

    return execute_analysis(
        env,
        f"static_analysis {package} "
        f"--summary --top {STATIC_ANALYSIS_TOP_K}",
        "Static analysis"
    )


def run_ep_bva(task, env):

    if not ENABLE_EP_BVA:
        return "EP/BVA disabled."

    package = shlex.quote(str(task.package))

    return execute_analysis(
        env,
        f"ep_bva --from-source {package} "
        f"--top {EP_BVA_TOP_K} "
        f"--summary "
        f"--max-candidates {EP_BVA_MAX_CANDIDATES}",
        "EP/BVA"
    )


def run_state_model(task, env):

    if not ENABLE_MODEL_BASED:
        return "Model-based testing disabled."

    package = shlex.quote(str(task.package))

    return execute_analysis(
        env,
        f"state_model --from-source {package} "
        f"--summary --top {STATE_MODEL_TOP_K}",
        "State model discovery"
    )


def run_metamorphic(task, env):

    if not ENABLE_METAMORPHIC:
        return "Metamorphic testing disabled."

    package = shlex.quote(str(task.package))

    return execute_analysis(
        env,
        f"metamorphic --from-source {package} "
        f"--top {METAMORPHIC_TOP_K} "
        f"--max-sources {METAMORPHIC_MAX_SOURCES} "
        f"--max-cases {METAMORPHIC_MAX_CASES} "
        f"--summary",
        "Metamorphic testing"
    )


# ============================================================
# Context management
# ============================================================

def build_managed_context(
    messages,
    max_turns=MAX_CONTEXT_TURNS,
    max_observation_chars=MAX_OBSERVATION_CHARS
):
    """Preserve initial prompts and recent complete turns."""

    if max_turns < 1:
        raise ValueError("max_turns must be positive")

    if max_observation_chars < 100:
        raise ValueError("Observation limit is too small")

    initial = messages[:2]

    assistant_indices = [
        index
        for index, message in enumerate(messages)
        if index >= 2
        and message.get("role") == "assistant"
    ]

    if len(assistant_indices) > max_turns:

        start = assistant_indices[-max_turns]

        recent = messages[start:]

    else:

        recent = messages[2:]

    managed = []

    for message in initial + recent:

        copied = dict(message)

        if copied.get("role") == "tool":

            content = copied.get("content", "")

            if (
                isinstance(content, str)
                and len(content) > max_observation_chars
            ):

                marker = (
                    "\n[Observation shortened. "
                    "Use focused reads if needed.]\n"
                )

                available = (
                    max_observation_chars - len(marker)
                )

                head = available // 2
                tail = available - head

                copied["content"] = (
                    content[:head]
                    + marker
                    + content[-tail:]
                )

        managed.append(copied)

    return managed


# ============================================================
# Quality control
# ============================================================

def run_quality_gate(env, prune=False):

    command = "quality_gate"

    if prune:
        command += " --prune"

    try:

        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:

            return {
                "error": result.get(
                    "output",
                    "Quality gate failed"
                )
            }

        return json.loads(result["output"])

    except Exception as error:

        return {
            "error": str(error)
        }


def get_test_inventory(env):
    """Return a compact inventory of existing test files."""

    try:

        result = env.execute({
            "command": (
                "if [ -d tests_new ]; then "
                "find tests_new -type f "
                "-name 'test_*.py' -print; "
                "fi"
            )
        })

        if result.get("returncode") != 0:

            return "Test inventory unavailable."

        output = result.get("output", "").strip()

        return output[:3000] or "No existing test files."

    except Exception as error:

        return f"Test inventory unavailable: {error}"


# ============================================================
# Technique-specific phase agent
# ============================================================

class PhasedTestingAgent(DefaultAgent):

    def __init__(
        self,
        model,
        env,
        *,
        phase_name,
        phase_budget,
        minimum_remaining=GLOBAL_TOKEN_RESERVE,
        **kwargs
    ):

        super().__init__(
            model,
            env,
            **kwargs
        )

        self.phase_name = phase_name

        self.phase_budget = phase_budget

        self.minimum_remaining = minimum_remaining

        self.starting_tokens = model.tokens_left

        self.previous_request_cost = 0

        self.control_events = []

        self.context_statistics = []

        self.quality_events = []

        self.last_quality_result = None

        initial_report = (
            run_quality_gate(env)
            if ENABLE_QUALITY_CONTROL
            else {}
        )

        self.initial_fingerprints = dict(
            initial_report.get("fingerprints", {})
        )

        self.test_fingerprints = dict(
            self.initial_fingerprints
        )

        self.last_quality_result = initial_report

        self.progress_warning_sent = False

        self.phase_budget_warning_sent = False

    # --------------------------------------------------------
    # Phase resource accounting
    # --------------------------------------------------------

    @property
    def phase_tokens_used(self):

        return max(
            0,
            self.starting_tokens - self.model.tokens_left
        )

    @property
    def phase_tokens_left(self):

        local_remaining = (
            self.phase_budget - self.phase_tokens_used
        )

        global_remaining = (
            self.model.tokens_left
            - self.minimum_remaining
        )

        return max(
            0,
            min(local_remaining, global_remaining)
        )

    def add_control_message(self, content):

        message = self.model.format_message(
            role="user",
            content=content
        )

        self.add_messages(message)

        self.control_events.append({
            "phase": self.phase_name,
            "model_calls": self.n_calls,
            "message": content,
            "global_tokens_left":
                self.model.tokens_left,
            "phase_tokens_left":
                self.phase_tokens_left
        })

    def finish_phase(self, reason):
        """End this phase without ending the entire solve."""

        message = {
            "role": "exit",
            "content": reason,
            "extra": {
                "exit_status": reason,
                "submission": ""
            }
        }

        return self.add_messages(message)

    # --------------------------------------------------------
    # Phase budget enforcement
    # --------------------------------------------------------

    def can_request_model(self):

        # Estimate the next request size using the
        # previous observed token consumption.
        estimated_request = max(
            MIN_REQUEST_HEADROOM,
            int(self.previous_request_cost * 1.25)
        )

        if (
            self.phase_tokens_left
            <= estimated_request
        ):

            return False

        return True

    def monitor_phase_budget(self):

        remaining = self.phase_tokens_left

        warning_threshold = max(
            MIN_REQUEST_HEADROOM * 3,
            self.previous_request_cost * 3
        )

        if (
            remaining <= warning_threshold
            and not self.phase_budget_warning_sent
        ):

            self.phase_budget_warning_sent = True

            self.add_control_message(
                f"PHASE BUDGET WARNING: approximately "
                f"{remaining} tokens remain in this phase. "
                "Stop broad exploration. Complete outstanding "
                "test corrections and finish this phase."
            )

    # --------------------------------------------------------
    # Progress monitoring
    # --------------------------------------------------------

    def monitor_progress(self):

        if self.phase_name == "oracle_review":
            return

        if self.n_calls < INITIAL_EXPLORATION_LIMIT:
            return

        if (
            self.n_calls - INITIAL_EXPLORATION_LIMIT
        ) % PROGRESS_CHECK_INTERVAL != 0:
            return

        report = run_quality_gate(self.env)

        if "error" in report:
            return

        current = report.get(
            "fingerprints",
            {}
        )

        changed = any(
            self.initial_fingerprints.get(name)
            != fingerprint
            for name, fingerprint in current.items()
        )

        if not changed:

            self.add_control_message(
                f"PHASE PROGRESS CONTROL: "
                f"{self.n_calls} calls have completed "
                "without creating or modifying tests "
                "during this phase. "
                "Use the supplied technique-specific "
                "analysis and documented behavior. "
                "Write a small batch of meaningful "
                "tests now instead of continuing "
                "broad source inspection."
            )

    # --------------------------------------------------------
    # Automatic quality monitoring
    # --------------------------------------------------------

    def monitor_test_quality(self):

        if not ENABLE_QUALITY_CONTROL:
            return

        report = run_quality_gate(self.env)

        if "error" in report:

            self.quality_events.append({
                "model_calls": self.n_calls,
                "error": report["error"]
            })

            return

        current = report.get("fingerprints", {})

        invalid = report.get("invalid_files", [])

        previous_invalid = (
            self.last_quality_result or {}
        ).get("invalid_files", [])

        changed = [
            name
            for name, fingerprint in current.items()
            if self.test_fingerprints.get(name)
            != fingerprint
        ]

        removed = [
            name
            for name in self.test_fingerprints
            if name not in current
        ]

        self.test_fingerprints = current

        self.last_quality_result = report

        if (
            not changed
            and not removed
            and invalid == previous_invalid
        ):

            return

        event = {
            "phase": self.phase_name,
            "model_calls": self.n_calls,
            "changed_files": changed,
            "removed_files": removed,
            "total_valid": report["total_valid"],
            "total_invalid": report["total_invalid"],
            "invalid_files": invalid
        }

        if invalid:

            diagnostics = "\n".join(
                f"{item['file']}: "
                + "; ".join(item["violations"])
                for item in invalid
            )

            self.add_control_message(
                "AUTOMATIC QUALITY CONTROL FAILED:\n"
                + diagnostics[:QUALITY_FEEDBACK_MAX_CHARS]
                + "\nCorrect these generated files. "
                "Never import sys or modify sys.path. "
                "Use ordinary package imports."
            )

            event["collection_status"] = "skipped"

            self.quality_events.append(event)

            return

        if not current:

            event["collection_status"] = "no_files"

            self.quality_events.append(event)

            return

        try:

            result = self.env.execute({
                "command": (
                    "PYTHONDONTWRITEBYTECODE=1 "
                    "check_tests"
                ),
                "timeout": 150
            })

            output = result.get("output", "") or ""

            returncode = result.get("returncode")

            event["check_tests_returncode"] = (
                returncode
            )

            event["check_tests_output"] = (
                output[-QUALITY_FEEDBACK_MAX_CHARS:]
            )

            if returncode == 0:

                event["collection_status"] = (
                    "checker_passed"
                )

                self.add_control_message(
                    "AUTOMATIC QUALITY CONTROL PASSED:\n"
                    + output[-700:]
                    + "\nThis is a structural check only. "
                    "Verify test expectations using "
                    "documented public behavior."
                )

            else:

                event["collection_status"] = (
                    "checker_failed"
                )

                self.add_control_message(
                    "AUTOMATIC QUALITY CONTROL FAILED:\n"
                    + output[-QUALITY_FEEDBACK_MAX_CHARS:]
                    + "\nCorrect the reported problems."
                )

        except Exception as error:

            event["collection_status"] = "error"

            event["error"] = str(error)

        self.quality_events.append(event)

    # --------------------------------------------------------
    # Controlled execution
    # --------------------------------------------------------

    def step(self):

        # Programmatic phase termination.
        # No model call is required to move to the next phase.
        if not self.can_request_model():

            return self.finish_phase(
                "PhaseBudgetReached"
            )

        self.monitor_phase_budget()

        self.monitor_progress()

        result = super().step()

        if (
            not self.messages
            or self.messages[-1].get("role") != "exit"
        ):

            self.monitor_test_quality()

        return result

    # --------------------------------------------------------
    # Managed query
    # --------------------------------------------------------

    def query(self):

        full_messages = self.messages

        managed = build_managed_context(
            full_messages
        )

        managed_length = len(managed)

        tokens_before = self.model.tokens_left

        stats = {
            "phase": self.phase_name,
            "call": self.n_calls + 1,
            "full_messages": len(full_messages),
            "managed_messages": managed_length,
            "full_characters": sum(
                len(str(m.get("content", "")))
                for m in full_messages
            ),
            "managed_characters": sum(
                len(str(m.get("content", "")))
                for m in managed
            ),
            "global_tokens_left_before":
                tokens_before,
            "phase_tokens_left_before":
                self.phase_tokens_left
        }

        self.context_statistics.append(stats)

        self.messages = managed

        try:

            return super().query()

        finally:

            added = self.messages[managed_length:]

            self.messages = full_messages

            self.messages.extend(added)

            self.previous_request_cost = max(
                0,
                tokens_before - self.model.tokens_left
            )

            stats["observed_request_tokens"] = (
                self.previous_request_cost
            )

    # --------------------------------------------------------
    # Experimental instrumentation
    # --------------------------------------------------------

    def serialize(self, *extra_dicts):

        return super().serialize(
            *extra_dicts,
            {
                "hybrid_control": {
                    "phase": self.phase_name,
                    "phase_budget": self.phase_budget,
                    "phase_tokens_used":
                        self.phase_tokens_used,
                    "phase_tokens_left":
                        self.phase_tokens_left,
                    "control_events":
                        self.control_events,
                    "context_statistics":
                        self.context_statistics,
                    "quality_events":
                        self.quality_events
                }
            }
        )


# ============================================================
# Phase configuration
# ============================================================

def build_phases():

    phases = []

    if ENABLE_EP_BVA:

        phases.append({
            "name": "ep_bva",
            "budget": EP_BVA_BUDGET,
            "analysis": run_ep_bva,
            "prefix": "test_ep_"
        })

    if ENABLE_MODEL_BASED:

        phases.append({
            "name": "model_based",
            "budget": MODEL_BASED_BUDGET,
            "analysis": run_state_model,
            "prefix": "test_model_"
        })

    if ENABLE_METAMORPHIC:

        phases.append({
            "name": "metamorphic",
            "budget": METAMORPHIC_BUDGET,
            "analysis": run_metamorphic,
            "prefix": "test_meta_"
        })

    if ENABLE_ORACLE_REVIEW:

        phases.append({
            "name": "oracle_review",
            "budget": ORACLE_REVIEW_BUDGET,
            "analysis": None,
            "prefix": "test_review_"
        })

    return phases


# ============================================================
# Harness entry point
# ============================================================

def solve(task, model, env) -> None:

    prompts = yaml.safe_load(
        (
            Path(task.student_dir)
            / "prompts"
            / "agent.yaml"
        ).read_text()
    )

    phases = build_phases()

    # Run static analysis once and reuse the results.
    static_results = run_static_analysis(
        task,
        env
    )

    trajectory_path = Path(
        task.trajectory_path
    )

    trajectory_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    phase_summaries = []

    phase_trajectories = []

    all_context_statistics = []

    all_control_events = []

    all_quality_events = []

    total_calls = 0

    final_quality_result = None

    initial_tokens = model.tokens_left

    last_trajectory = None

    try:

        for index, phase in enumerate(phases):

            phase_name = phase["name"]

            # Preserve the planned allowance for subsequent
            # phases, including independent oracle review.
            future_budget = sum(
                p["budget"]
                for p in phases[index + 1:]
            )

            reserve = (
                future_budget + GLOBAL_TOKEN_RESERVE
            )

            available = max(
                0,
                model.tokens_left - reserve
            )

            allocation = min(
                phase["budget"],
                available
            )

            if allocation <= MIN_REQUEST_HEADROOM:

                phase_summaries.append({
                    "phase": phase_name,
                    "status": "SkippedInsufficientBudget",
                    "allocated_tokens": allocation,
                    "tokens_used": 0,
                    "model_calls": 0
                })

                continue

            # Respect the original total step limit.
            if task.step_limit > 0:

                remaining_steps = (
                    task.step_limit - total_calls
                )

                if remaining_steps <= 0:

                    phase_summaries.append({
                        "phase": phase_name,
                        "status": "SkippedStepLimit",
                        "tokens_used": 0,
                        "model_calls": 0
                    })

                    continue

                remaining_phases = len(phases) - index

                phase_step_limit = max(
                    1,
                    remaining_steps // remaining_phases
                )

            else:

                phase_step_limit = 0

            # Obtain only the current technique's analysis.
            if phase["analysis"] is not None:

                analysis = phase["analysis"](
                    task,
                    env
                )

            else:

                analysis = (
                    "Review the generated test suite "
                    "against public specifications."
                )

            inventory = get_test_inventory(env)

            phase_path = trajectory_path.with_name(
                f"trajectory_{phase_name}.json"
            )

            agent = PhasedTestingAgent(
                model,
                env,
                phase_name=phase_name,
                phase_budget=allocation,
                minimum_remaining=reserve,
                system_template=prompts[
                    "system_template"
                ],
                instance_template=prompts[
                    "instance_template"
                ],
                step_limit=phase_step_limit,
                cost_limit=0,
                output_path=phase_path
            )

            phase_start_tokens = model.tokens_left

            status = "Unknown"

            try:

                result = agent.run(
                    project=task.project,
                    package=task.package,
                    summary=task.summary,
                    new_tests_dir=task.new_tests_dir,
                    max_tests=task.max_tests,
                    tools=task.tools,
                    phase=phase_name,
                    phase_budget=allocation,
                    file_prefix=phase["prefix"],
                    existing_tests=inventory,
                    static_analysis=static_results,
                    technique_analysis=analysis
                )

                status = result.get(
                    "exit_status",
                    "Finished"
                )

            except Exception as error:

                status = type(error).__name__

                # Record unexpected failures without silently
                # treating them as successful execution.
                agent.control_events.append({
                    "phase": phase_name,
                    "error": str(error)
                })

            finally:

                total_calls += agent.n_calls

                spent = max(
                    0,
                    phase_start_tokens - model.tokens_left
                )

                phase_summaries.append({
                    "phase": phase_name,
                    "status": status,
                    "allocated_tokens": allocation,
                    "tokens_used": spent,
                    "model_calls": agent.n_calls,
                    "remaining_global_tokens":
                        model.tokens_left,
                    "trajectory": phase_path.name
                })

                all_context_statistics.extend(
                    agent.context_statistics
                )

                all_control_events.extend(
                    agent.control_events
                )

                all_quality_events.extend(
                    agent.quality_events
                )

                last_trajectory = agent.serialize()

                phase_trajectories.append(
                    last_trajectory
                )

                phase_path.write_text(
                    json.dumps(
                        last_trajectory,
                        indent=2
                    )
                )

            if model.tokens_left <= 0:
                break

    finally:

        # Perform final deterministic cleanup even when
        # a generation or review phase fails.
        if ENABLE_QUALITY_CONTROL:

            final_quality_result = run_quality_gate(
                env,
                prune=True
            )

        # Preserve the main trajectory expected by the harness.
        combined = (
            dict(last_trajectory)
            if last_trajectory is not None
            else {
                "info": {},
                "messages": [],
                "trajectory_format":
                    "mini-swe-agent-1.1"
            }
        )

        combined["hybrid_control"] = {
            "architecture": "hybrid_v4",
            "phase_summaries": phase_summaries,
            "context_statistics":
                all_context_statistics,
            "control_events":
                all_control_events,
            "quality_events":
                all_quality_events,
            "final_quality_result":
                final_quality_result,
            "total_model_calls":
                total_calls,
            "total_tokens_used":
                initial_tokens - model.tokens_left,
            "remaining_tokens":
                model.tokens_left,
            "configuration": {
                "ep_bva_budget": EP_BVA_BUDGET,
                "model_based_budget": MODEL_BASED_BUDGET,
                "metamorphic_budget": METAMORPHIC_BUDGET,
                "oracle_review_budget": ORACLE_REVIEW_BUDGET,
                "global_token_reserve": GLOBAL_TOKEN_RESERVE,
                "max_context_turns": MAX_CONTEXT_TURNS,
                "max_observation_chars":
                    MAX_OBSERVATION_CHARS
            }
        }

        combined["phase_trajectories"] = (
            phase_trajectories
        )

        # The main messages list represents the final phase.
        # Complete independent histories are preserved above
        # and in their individual trajectory files.
        combined.setdefault("info", {})

        combined["info"]["phase_count"] = len(
            phase_trajectories
        )

        combined["info"].setdefault(
            "model_stats",
            {}
        )

        combined["info"]["model_stats"]["api_calls"] = (
            total_calls
        )

        trajectory_path.write_text(
            json.dumps(
                combined,
                indent=2
            )
        )
