"""Hybrid V5: confidence-based testing and focused oracle review.

Reuses the V4 phased testing architecture and adds:

- Actual collected pytest test-count monitoring.
- Technique-specific generation targets.
- Programmatic termination when a test target is reached.
- Independent file-by-file oracle review.
- Explicit review decisions and outcome tracking.
- Increased token allocation for semantic test review.

All phases share the supplied course model and workspace.
"""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import shlex
import sys

from pathlib import Path

import yaml


# ============================================================
# Load the preserved V4 implementation
# ============================================================

V4_PATH = Path(__file__).with_name("agent_v4.py")

V4_SPEC = importlib.util.spec_from_file_location(
    "hybrid_v4_reusable",
    V4_PATH
)

if V4_SPEC is None or V4_SPEC.loader is None:
    raise ImportError("Unable to load agent_v4.py")

v4 = importlib.util.module_from_spec(V4_SPEC)

sys.modules[V4_SPEC.name] = v4

V4_SPEC.loader.exec_module(v4)


# ============================================================
# V5 configuration
# ============================================================

ENABLE_EP_BVA = True
ENABLE_MODEL_BASED = True
ENABLE_METAMORPHIC = True
ENABLE_ORACLE_REVIEW = True

EP_BVA_BUDGET = 100000
MODEL_BASED_BUDGET = 100000
METAMORPHIC_BUDGET = 60000
ORACLE_REVIEW_BUDGET = 120000

GLOBAL_TOKEN_RESERVE = 20000

EP_BVA_TEST_TARGET = 20
MODEL_BASED_TEST_TARGET = 20
METAMORPHIC_TEST_TARGET = 15

MIN_GENERATION_BUDGET = 8000
MIN_REVIEW_BUDGET = 4000

REVIEW_PROGRESS_INTERVAL = 2

MAX_REVIEW_SOURCE_CHARS = 12000

VALID_REVIEW_DECISIONS = {
    "retain",
    "correct",
    "remove"
}


# ============================================================
# Actual pytest test inventory
# ============================================================

def run_inventory(env):
    """Retrieve actual collected pytest test counts."""

    try:

        result = env.execute({
            "command": "test_inventory --summary",
            "timeout": 150
        })

        if result.get("returncode") != 0:

            return {
                "collection_success": False,
                "errors": [
                    result.get(
                        "output",
                        "Inventory execution failed"
                    )
                ]
            }

        return json.loads(result["output"])

    except Exception as error:

        return {
            "collection_success": False,
            "errors": [str(error)]
        }


def summarize_inventory(report):
    """Create compact inventory information for the LLM."""

    if not report.get("collection_success"):

        return (
            "Test inventory unavailable. "
            "Resolve collection and compliance problems.\n"
            + str(report.get("errors", []))[:1500]
        )

    return json.dumps(
        {
            "total_tests": report.get("total_tests", 0),
            "phase_counts": report.get("phase_counts", {}),
            "files": report.get("files", [])
        },
        separators=(",", ":")
    )


# ============================================================
# Review decision helpers
# ============================================================

def extract_action_commands(message):
    """Extract shell commands from supported action formats."""

    actions = (
        message.get("extra", {}).get("actions")
        or message.get("tool_calls", [])
    )

    commands = []

    for action in actions:

        command = action.get("command", "")

        if not command:

            arguments = action.get(
                "function", {}
            ).get(
                "arguments",
                "{}"
            )

            if isinstance(arguments, str):

                try:

                    arguments = json.loads(arguments)

                except ValueError:

                    arguments = {}

            if isinstance(arguments, dict):

                command = arguments.get(
                    "command",
                    ""
                )

        if isinstance(command, str) and command:

            commands.append(command)

    return commands


def extract_review_decision(command):
    """Accept only a standalone review decision command."""

    try:

        parts = shlex.split(command)

    except ValueError:

        return None

    if len(parts) != 2:

        return None

    if parts[0] != "echo":

        return None

    prefix = "REVIEW_DECISION="

    if not parts[1].startswith(prefix):

        return None

    decision = parts[1][len(prefix):]

    if decision not in VALID_REVIEW_DECISIONS:

        return None

    return decision


def assess_review_decision(
    decision,
    filename,
    initial_fingerprints,
    report
):
    """Check whether a declared decision matches file state.

    This verifies file changes, not semantic correctness.
    """

    if "error" in report:

        return False, "Quality gate unavailable."

    current = report.get("fingerprints", {})

    valid_files = set(
        report.get("valid_files", [])
    )

    invalid_files = {
        item["file"]
        for item in report.get("invalid_files", [])
    }

    exists = (
        filename in current
        or filename in valid_files
        or filename in invalid_files
    )

    before = initial_fingerprints.get(filename)

    after = current.get(filename)

    if decision == "retain":

        if (
            filename in valid_files
            and before is not None
            and after == before
        ):

            return True, "File retained unchanged."

        return False, (
            "Retain requires the original file "
            "to remain compliant and unchanged."
        )

    if decision == "correct":

        if (
            filename in valid_files
            and before is not None
            and after is not None
            and after != before
        ):

            return True, "Compliant file was modified."

        return False, (
            "Correct requires an actual modification "
            "to the reviewed file."
        )

    if decision == "remove":

        if not exists:

            return True, "Reviewed file was removed."

        return False, (
            "Remove requires the reviewed file "
            "to be absent."
        )

    return False, "Unknown review decision."


# ============================================================
# Focused file loading
# ============================================================

def load_review_source(env, filename):
    """Supply the reviewer with the target file immediately."""

    try:

        path = shlex.quote(filename)

        result = env.execute({
            "command": (
                f"head -c {MAX_REVIEW_SOURCE_CHARS} "
                f"{path}"
            ),
            "timeout": 30
        })

        if result.get("returncode") != 0:

            return (
                "Unable to preload the review file. "
                "Read the assigned file directly."
            )

        output = result.get("output", "")

        if len(output) >= MAX_REVIEW_SOURCE_CHARS:

            return (
                output[:MAX_REVIEW_SOURCE_CHARS]
                + "\n[File may be incomplete. "
                "Read remaining sections before deciding.]"
            )

        return output

    except Exception as error:

        return f"Unable to preload review file: {error}"


# ============================================================
# V5 phased agent
# ============================================================

class ConfidenceTestingAgent(v4.PhasedTestingAgent):
    """Extend V4 with test-count and review controls."""

    def __init__(
        self,
        *args,
        test_target=0,
        max_tests=100,
        review_file=None,
        initial_inventory=None,
        **kwargs
    ):

        super().__init__(*args, **kwargs)

        self.test_target = test_target

        self.max_tests = max_tests

        self.review_file = review_file

        self.review_decision = None

        self.review_decision_attempts = []

        self.inventory_events = []

        self.inventory = (
            initial_inventory
            if initial_inventory is not None
            else {
                "collection_success": False
            }
        )

    # --------------------------------------------------------
    # Test-count monitoring
    # --------------------------------------------------------

    def refresh_inventory(self):

        self.inventory = run_inventory(
            self.env
        )

        event = {
            "phase": self.phase_name,
            "model_calls": self.n_calls,
            "collection_success":
                self.inventory.get(
                    "collection_success",
                    False
                ),
            "total_tests":
                self.inventory.get("total_tests"),
            "phase_counts":
                self.inventory.get("phase_counts", {}),
            "errors":
                self.inventory.get("errors", [])
        }

        self.inventory_events.append(event)

        if not event["collection_success"]:

            self.add_control_message(
                "TEST INVENTORY FAILED:\n"
                + str(event["errors"])[:1500]
                + "\nResolve compliance or collection "
                "problems before adding more tests."
            )

            return

        count = event["phase_counts"].get(
            self.phase_name,
            0
        )

        self.add_control_message(
            f"TEST INVENTORY: Current phase has "
            f"{count}/{self.test_target} collected tests. "
            f"The entire suite contains "
            f"{event['total_tests']}/{self.max_tests} "
            f"collected tests. "
            "Parameterized cases count individually. "
            "Prioritize distinct, high-confidence tests "
            "rather than maximizing test volume."
        )

    def target_reached(self):
        """Stop generation only after successful collection."""

        if self.phase_name == "oracle_review":

            return False

        if not self.inventory.get(
            "collection_success"
        ):

            return False

        if (
            self.last_quality_result or {}
        ).get("invalid_files"):

            return False

        # Do not terminate generation while the most
        # recent automatic checker reports a problem.
        if self.quality_events:

            latest = self.quality_events[-1]

            if latest.get("error"):

                return False

            if latest.get("collection_status") in {
                "checker_failed",
                "skipped",
                "error"
            }:

                return False

        phase_count = self.inventory.get(
            "phase_counts",
            {}
        ).get(
            self.phase_name,
            0
        )

        total_count = self.inventory.get(
            "total_tests",
            0
        )

        return (
            phase_count >= self.test_target
            or total_count >= self.max_tests
        )

    # --------------------------------------------------------
    # Extend automatic quality monitoring
    # --------------------------------------------------------

    def monitor_test_quality(self):

        previous_fingerprints = dict(
            self.test_fingerprints
        )

        previous_invalid = (
            self.last_quality_result or {}
        ).get("invalid_files", [])

        # Preserve V4's existing compliance and
        # assertion/collection validation.
        super().monitor_test_quality()

        if self.phase_name == "oracle_review":

            return

        current_invalid = (
            self.last_quality_result or {}
        ).get("invalid_files", [])

        changed = (
            previous_fingerprints
            != self.test_fingerprints
        )

        invalid_changed = (
            previous_invalid != current_invalid
        )

        if not changed and not invalid_changed:

            return

        if current_invalid:

            self.inventory = {
                "collection_success": False,
                "errors": [
                    "Noncompliant generated files remain"
                ]
            }

            return

        self.refresh_inventory()

    # --------------------------------------------------------
    # Review-specific resource management
    # --------------------------------------------------------

    def can_request_model(self):

        if self.phase_name != "oracle_review":

            return super().can_request_model()

        # A focused review has a smaller initial prompt
        # than the full V4 generation conversation.
        estimated_request = max(
            3000,
            int(self.previous_request_cost * 1.25)
        )

        return (
            self.phase_tokens_left
            > estimated_request
        )

    # --------------------------------------------------------
    # Review progress monitoring
    # --------------------------------------------------------

    def monitor_progress(self):

        if self.phase_name != "oracle_review":

            return super().monitor_progress()

        if self.n_calls == 0:

            return

        if (
            self.n_calls % REVIEW_PROGRESS_INTERVAL
            != 0
        ):

            return

        if self.review_decision is not None:

            return

        self.add_control_message(
            f"FOCUSED REVIEW CONTROL: You are reviewing "
            f"only {self.review_file}. "
            f"You have completed {self.n_calls} calls. "
            "Stop repeatedly reading unrelated files. "
            "Use focused specification evidence, "
            "make justified corrections if needed, "
            "and issue exactly one review decision. "
            "An unchanged correct file may be retained. "
            "Do not invent corrections merely to "
            "demonstrate progress."
        )

    # --------------------------------------------------------
    # Review decision processing
    # --------------------------------------------------------

    def process_review_decision(self):

        if self.phase_name != "oracle_review":

            return

        latest_assistant = None

        for message in reversed(self.messages):

            if message.get("role") == "assistant":

                latest_assistant = message

                break

        if latest_assistant is None:

            return

        for command in extract_action_commands(
            latest_assistant
        ):

            decision = extract_review_decision(
                command
            )

            if decision is None:

                continue

            report = v4.run_quality_gate(
                self.env
            )

            accepted, reason = assess_review_decision(
                decision,
                self.review_file,
                self.initial_fingerprints,
                report
            )

            self.review_decision_attempts.append({
                "file": self.review_file,
                "decision": decision,
                "accepted": accepted,
                "reason": reason,
                "model_calls": self.n_calls
            })

            if accepted:

                self.review_decision = decision

                return

            self.add_control_message(
                "REVIEW DECISION NOT ACCEPTED: "
                + reason
                + "\nFinish the intended review action "
                "and issue the corresponding decision."
            )

    # --------------------------------------------------------
    # Controlled execution
    # --------------------------------------------------------

    def step(self):

        if self.target_reached():

            return self.finish_phase(
                "TestTargetReached"
            )

        if self.review_decision is not None:

            return self.finish_phase(
                "ReviewDecisionRecorded"
            )

        previous_calls = self.n_calls

        result = super().step()

        if (
            self.messages
            and self.messages[-1].get("role") == "exit"
        ):

            return result

        if self.n_calls > previous_calls:

            self.process_review_decision()

        # Terminate immediately after a verified
        # review decision without another API request.
        if self.review_decision is not None:

            return self.finish_phase(
                "ReviewDecisionRecorded"
            )

        if self.target_reached():

            return self.finish_phase(
                "TestTargetReached"
            )

        return result

    # --------------------------------------------------------
    # Final review outcome
    # --------------------------------------------------------

    def review_outcome(self):

        report = v4.run_quality_gate(
            self.env
        )

        if "error" in report:

            return {
                "file": self.review_file,
                "outcome": "unverified",
                "decision": self.review_decision,
                "completed": False,
                "error": report["error"]
            }

        current = report.get(
            "fingerprints",
            {}
        )

        before = self.initial_fingerprints.get(
            self.review_file
        )

        after = current.get(
            self.review_file
        )

        all_files = (
            set(self.initial_fingerprints)
            | set(current)
        )

        outside_changes = sorted(
            name
            for name in all_files
            if name != self.review_file
            and self.initial_fingerprints.get(name)
            != current.get(name)
        )

        completed = False

        if self.review_decision is not None:

            completed, _ = assess_review_decision(
                self.review_decision,
                self.review_file,
                self.initial_fingerprints,
                report
            )

        if completed:

            outcomes = {
                "retain": "retained",
                "correct": "modified",
                "remove": "removed"
            }

            outcome = outcomes[
                self.review_decision
            ]

        elif before is not None and after is None:

            outcome = "removed_or_invalid_unconfirmed"

        elif before != after:

            outcome = "modified_unconfirmed"

        else:

            outcome = "unreviewed"

        return {
            "file": self.review_file,
            "outcome": outcome,
            "decision": self.review_decision,
            "completed": completed,
            "before_fingerprint": before,
            "after_fingerprint": after,
            "outside_scope_changes": outside_changes,
            "decision_attempts":
                self.review_decision_attempts
        }

    # --------------------------------------------------------
    # Experimental instrumentation
    # --------------------------------------------------------

    def serialize(self, *extra_dicts):

        data = super().serialize(
            *extra_dicts
        )

        control = data.setdefault(
            "hybrid_control",
            {}
        )

        control.update({
            "architecture": "hybrid_v5",
            "test_target": self.test_target,
            "inventory_events":
                self.inventory_events,
            "review_file": self.review_file,
            "review_decision":
                self.review_decision,
            "review_decision_attempts":
                self.review_decision_attempts
        })

        return data


# ============================================================
# Generation phase configuration
# ============================================================

def build_generation_phases():

    phases = []

    if ENABLE_EP_BVA:

        phases.append({
            "name": "ep_bva",
            "budget": EP_BVA_BUDGET,
            "target": EP_BVA_TEST_TARGET,
            "analysis": v4.run_ep_bva,
            "prefix": "test_ep_"
        })

    if ENABLE_MODEL_BASED:

        phases.append({
            "name": "model_based",
            "budget": MODEL_BASED_BUDGET,
            "target": MODEL_BASED_TEST_TARGET,
            "analysis": v4.run_state_model,
            "prefix": "test_model_"
        })

    if ENABLE_METAMORPHIC:

        phases.append({
            "name": "metamorphic",
            "budget": METAMORPHIC_BUDGET,
            "target": METAMORPHIC_TEST_TARGET,
            "analysis": v4.run_metamorphic,
            "prefix": "test_meta_"
        })

    return phases



# ============================================================
# Concurrent deterministic analysis
# ============================================================

def run_concurrent_analysis(task, env, phases):
    """
    Execute all enabled deterministic testing engines
    concurrently before the first LLM request.

    No model calls are made during this stage.
    """

    analysis_jobs = {
        "static_analysis": v4.run_static_analysis
    }

    for phase in phases:

        analysis_jobs[phase["name"]] = phase["analysis"]

    results = {}

    print("[Analysis] Starting concurrent execution")

    with ThreadPoolExecutor(
        max_workers=len(analysis_jobs)
    ) as executor:

        futures = {
            name: executor.submit(
                analysis_function,
                task,
                env
            )
            for name, analysis_function
            in analysis_jobs.items()
        }

        for name, future in futures.items():

            try:

                results[name] = future.result()

                print(f"[Analysis] {name}: completed")

            except Exception as error:

                results[name] = (
                    f"{name} unavailable: {error}. "
                    "Continue with focused manual analysis."
                )

                print(f"[Analysis] {name}: failed")

    print("[Analysis] All analysis jobs finished")

    return results


# ============================================================
# Main harness entry point
# ============================================================

def solve(task, model, env) -> None:

    prompts = yaml.safe_load(
        (
            Path(task.student_dir)
            / "prompts"
            / "agent.yaml"
        ).read_text()
    )

    trajectory_path = Path(
        task.trajectory_path
    )

    trajectory_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    phases = build_generation_phases()

    initial_tokens = model.tokens_left

    # Execute deterministic analysis concurrently.
    analysis_results = run_concurrent_analysis(
        task,
        env,
        phases
    )

    static_results = analysis_results["static_analysis"]

    phase_summaries = []

    phase_trajectories = []

    review_results = []

    all_context_statistics = []

    all_control_events = []

    all_quality_events = []

    all_inventory_events = []

    total_calls = 0

    last_trajectory = None

    # --------------------------------------------------------
    # Step-limit allocation
    # --------------------------------------------------------

    def allocate_steps(remaining_units):

        if task.step_limit <= 0:

            return 0

        remaining = (
            task.step_limit - total_calls
        )

        if remaining <= 0:

            return None

        return max(
            1,
            remaining // max(1, remaining_units)
        )

    # --------------------------------------------------------
    # Execute one independent conversation
    # --------------------------------------------------------

    def run_unit(
        phase_name,
        unit_name,
        budget,
        reserve,
        step_limit,
        analysis,
        prefix,
        test_target,
        inventory,
        review_file=None,
        review_source=""
    ):

        nonlocal total_calls
        nonlocal last_trajectory

        phase_path = trajectory_path.with_name(
            f"trajectory_{unit_name}.json"
        )

        agent = ConfidenceTestingAgent(
            model,
            env,
            phase_name=phase_name,
            phase_budget=budget,
            minimum_remaining=reserve,
            test_target=test_target,
            max_tests=task.max_tests,
            review_file=review_file,
            initial_inventory=inventory,
            system_template=prompts[
                "system_template"
            ],
            instance_template=prompts[
                "instance_template"
            ],
            step_limit=step_limit,
            cost_limit=0,
            output_path=phase_path
        )

        start_tokens = model.tokens_left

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
                phase_budget=budget,
                phase_test_target=test_target,
                file_prefix=prefix,
                existing_tests=summarize_inventory(
                    inventory
                ),
                static_analysis=(
                    static_results
                    if phase_name != "oracle_review"
                    else ""
                ),
                technique_analysis=analysis,
                review_file=review_file or "",
                review_source=review_source
            )

            if isinstance(result, dict):

                status = result.get(
                    "exit_status",
                    "Finished"
                )

            else:

                status = "Finished"

        except Exception as error:

            status = type(error).__name__

            agent.control_events.append({
                "phase": phase_name,
                "error": str(error)
            })

        finally:

            total_calls += agent.n_calls

            spent = max(
                0,
                start_tokens - model.tokens_left
            )

            final_inventory = run_inventory(env)

            summary = {
                "phase": phase_name,
                "unit": unit_name,
                "status": status,
                "allocated_tokens": budget,
                "tokens_used": spent,
                "model_calls": agent.n_calls,
                "remaining_global_tokens":
                    model.tokens_left,
                "test_target": test_target,
                "collected_tests":
                    final_inventory.get("total_tests"),
                "phase_counts":
                    final_inventory.get("phase_counts", {}),
                "collection_success":
                    final_inventory.get(
                        "collection_success",
                        False
                    ),
                "trajectory": phase_path.name
            }

            if review_file is not None:

                outcome = agent.review_outcome()

                review_results.append(outcome)

                summary["review_file"] = review_file

                summary["review_outcome"] = (
                    outcome["outcome"]
                )

            phase_summaries.append(summary)

            all_context_statistics.extend(
                agent.context_statistics
            )

            all_control_events.extend(
                agent.control_events
            )

            all_quality_events.extend(
                agent.quality_events
            )

            all_inventory_events.extend(
                agent.inventory_events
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

    # --------------------------------------------------------
    # Generation phases
    # --------------------------------------------------------

    try:

        for index, phase in enumerate(phases):

            future_budget = sum(
                p["budget"]
                for p in phases[index + 1:]
            )

            review_reserve = (
                ORACLE_REVIEW_BUDGET
                if ENABLE_ORACLE_REVIEW
                else 0
            )

            reserve = (
                future_budget
                + review_reserve
                + GLOBAL_TOKEN_RESERVE
            )

            allocation = min(
                phase["budget"],
                max(
                    0,
                    model.tokens_left - reserve
                )
            )

            inventory = run_inventory(env)

            target = phase["target"]

            if inventory.get(
                "collection_success"
            ):

                existing_total = inventory.get(
                    "total_tests",
                    0
                )

                existing_phase = inventory.get(
                    "phase_counts",
                    {}
                ).get(
                    phase["name"],
                    0
                )

                remaining_capacity = max(
                    0,
                    task.max_tests - existing_total
                )

                target = min(
                    target,
                    existing_phase + remaining_capacity
                )

            remaining_units = (
                len(phases) - index
                + int(ENABLE_ORACLE_REVIEW)
            )

            step_limit = allocate_steps(
                remaining_units
            )

            skip_reason = None

            if allocation <= MIN_GENERATION_BUDGET:

                skip_reason = (
                    "SkippedInsufficientBudget"
                )

            elif step_limit is None:

                skip_reason = "SkippedStepLimit"

            elif inventory.get(
                "collection_success"
            ) and (
                inventory.get("total_tests", 0)
                >= task.max_tests
                or inventory.get(
                    "phase_counts", {}
                ).get(phase["name"], 0)
                >= target
            ):

                skip_reason = "SkippedTestTargetReached"

            if skip_reason is not None:

                phase_summaries.append({
                    "phase": phase["name"],
                    "status": skip_reason,
                    "allocated_tokens": allocation,
                    "tokens_used": 0,
                    "model_calls": 0
                })

                continue

            analysis = analysis_results[phase["name"]]

            run_unit(
                phase_name=phase["name"],
                unit_name=phase["name"],
                budget=allocation,
                reserve=reserve,
                step_limit=step_limit,
                analysis=analysis,
                prefix=phase["prefix"],
                test_target=target,
                inventory=inventory
            )

        # ----------------------------------------------------
        # Focused oracle review
        # ----------------------------------------------------

        if ENABLE_ORACLE_REVIEW:

            initial_review_report = (
                v4.run_quality_gate(env)
            )

            review_files = sorted(
                initial_review_report.get(
                    "valid_files",
                    []
                )
            )

            # Noncompliant files are not preloaded
            # into reviewer prompts.
            for item in initial_review_report.get(
                "invalid_files",
                []
            ):

                review_results.append({
                    "file": item["file"],
                    "outcome": "unreviewed_noncompliant",
                    "completed": False
                })

            review_start_tokens = (
                model.tokens_left
            )

            total_review_budget = min(
                ORACLE_REVIEW_BUDGET,
                max(
                    0,
                    model.tokens_left
                    - GLOBAL_TOKEN_RESERVE
                )
            )

            for index, filename in enumerate(
                review_files
            ):

                files_remaining = (
                    len(review_files) - index
                )

                spent = (
                    review_start_tokens
                    - model.tokens_left
                )

                remaining_review = max(
                    0,
                    total_review_budget - spent
                )

                remaining_review = min(
                    remaining_review,
                    max(
                        0,
                        model.tokens_left
                        - GLOBAL_TOKEN_RESERVE
                    )
                )

                allocation = (
                    remaining_review
                    // files_remaining
                )

                step_limit = allocate_steps(
                    files_remaining
                )

                skip_reason = None

                if allocation <= MIN_REVIEW_BUDGET:

                    skip_reason = (
                        "insufficient_budget"
                    )

                elif step_limit is None:

                    skip_reason = "step_limit"

                current_report = (
                    v4.run_quality_gate(env)
                )

                if filename not in current_report.get(
                    "valid_files",
                    []
                ):

                    skip_reason = (
                        "file_unavailable_or_invalid"
                    )

                if skip_reason is not None:

                    review_results.append({
                        "file": filename,
                        "outcome": "unreviewed",
                        "completed": False,
                        "reason": skip_reason
                    })

                    continue

                # Preserve the budget assigned
                # to all subsequent review files.
                reserve = (
                    GLOBAL_TOKEN_RESERVE
                    + remaining_review
                    - allocation
                )

                inventory = run_inventory(env)

                source = load_review_source(
                    env,
                    filename
                )

                run_unit(
                    phase_name="oracle_review",
                    unit_name=(
                        f"oracle_review_{index + 1:02d}"
                    ),
                    budget=allocation,
                    reserve=reserve,
                    step_limit=step_limit,
                    analysis="",
                    prefix="test_review_",
                    test_target=0,
                    inventory=inventory,
                    review_file=filename,
                    review_source=source
                )

    finally:

        # Preserve V4's deterministic final gate.
        final_quality_result = (
            v4.run_quality_gate(
                env,
                prune=True
            )
        )

        final_inventory = run_inventory(env)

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
            "architecture": "hybrid_v5",
            "phase_summaries": phase_summaries,
            "review_results": review_results,
            "context_statistics":
                all_context_statistics,
            "control_events":
                all_control_events,
            "quality_events":
                all_quality_events,
            "inventory_events":
                all_inventory_events,
            "final_quality_result":
                final_quality_result,
            "final_inventory":
                final_inventory,
            "total_model_calls":
                total_calls,
            "total_agent_calls":
                total_calls,
            "total_tokens_used":
                initial_tokens - model.tokens_left,
            "remaining_tokens":
                model.tokens_left,
            "configuration": {
                "ep_bva_budget":
                    EP_BVA_BUDGET,
                "model_based_budget":
                    MODEL_BASED_BUDGET,
                "metamorphic_budget":
                    METAMORPHIC_BUDGET,
                "oracle_review_budget":
                    ORACLE_REVIEW_BUDGET,
                "global_token_reserve":
                    GLOBAL_TOKEN_RESERVE,
                "ep_bva_test_target":
                    EP_BVA_TEST_TARGET,
                "model_based_test_target":
                    MODEL_BASED_TEST_TARGET,
                "metamorphic_test_target":
                    METAMORPHIC_TEST_TARGET
            }
        }

        combined["phase_trajectories"] = (
            phase_trajectories
        )

        combined["info"] = dict(
            combined.get("info", {})
        )

        combined["info"]["phase_count"] = len(
            phase_trajectories
        )

        # Preserve the model's own recorded API statistics.
        # Agent-side query counts are recorded separately
        # in hybrid_control.total_agent_calls.

        trajectory_path.write_text(
            json.dumps(
                combined,
                indent=2
            )
        )
