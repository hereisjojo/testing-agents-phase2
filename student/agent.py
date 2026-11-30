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

Testing agents with specification extraction and live monitoring.
"""

import importlib.util
import json
import shlex
from pathlib import Path

import yaml
from minisweagent.agents.default import DefaultAgent


# Configuration
ENABLE_SPEC_EXTRACT = True
SPEC_TOP = 10
SPEC_MAX_CHARS = 4500

ENABLE_EP_BVA = True
EP_BVA_TOP = 8
EP_BVA_MAX_CHARS = 4000

ENABLE_STATE_MODEL = True
STATE_MODEL_TOP = 6
STATE_MODEL_MAX_CHARS = 4000

ENABLE_CONTEXT_MANAGEMENT = True


# Load monitoring module
monitor_path = Path(__file__).with_name("monitor.py")

monitor_spec = importlib.util.spec_from_file_location(
    "student_monitor",
    monitor_path
)

monitor_module = importlib.util.module_from_spec(monitor_spec)
monitor_spec.loader.exec_module(monitor_module)

LiveMonitor = monitor_module.LiveMonitor
MonitoredModel = monitor_module.MonitoredModel
MonitoredEnvironment = monitor_module.MonitoredEnvironment

# Load context management component
context_path = Path(__file__).with_name(
    "context_manager.py"
)

context_spec = importlib.util.spec_from_file_location(
    "student_context_manager",
    context_path
)

context_module = importlib.util.module_from_spec(
    context_spec
)

context_spec.loader.exec_module(context_module)

ContextManagedModel = (
    context_module.ContextManagedModel
)

# Deterministic specification extraction
def run_spec_extract(task, env, monitor):

    if not ENABLE_SPEC_EXTRACT:
        return {"status": "disabled"}

    monitor.emit(
        "SPEC",
        message="Extracting specifications..."
    )

    command = (
        f"spec_extract {shlex.quote(task.package)} "
        f"--top {SPEC_TOP} "
        f"--max-chars {SPEC_MAX_CHARS}"
    )

    try:
        result = env.execute({"command": command})

        if result.get("returncode") != 0:
            raise RuntimeError(result.get("output", ""))

        report = json.loads(result["output"])

        monitor.emit(
            "SPEC",
            message=(
                f"APIs={report['total_apis']} | "
                f"Discrepancies={report['discrepancies']} | "
                f"Existing tests={report['existing_test_cases']} | "
                f"Matched tests={report['matched_test_cases']} | "
                f"APIs with evidence={report['apis_with_test_evidence']} | "
                f"Targets={report['returned_targets']}"
            )
        )

        return {"status": "success", **report}

    except Exception as error:

        monitor.emit(
            "SPEC",
            message=f"Extraction failed: {str(error)[:300]}"
        )

        return {
            "status": "failed",
            "error": str(error)[:300]
        }


# Algorithmic equivalence partitioning and BVA
def run_ep_bva(task, env, monitor):

    if not ENABLE_EP_BVA:
        return {"status": "disabled"}

    monitor.emit(
        "EP_BVA",
        message="Generating boundary and partition inputs..."
    )

    command = (
        f"ep_bva {shlex.quote(task.package)} "
        f"--top {EP_BVA_TOP} "
        f"--max-chars {EP_BVA_MAX_CHARS}"
    )

    try:

        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:
            raise RuntimeError(
                result.get("output", "")
            )

        report = json.loads(
            result["output"]
        )

        monitor.emit(
            "EP_BVA",
            message=(
                f"Targets={report['total_targets']} | "
                f"Opportunities={report['total_opportunities']} | "
                f"Scenarios={report['total_scenarios']} | "
                f"Returned={report['returned_opportunities']}"
            )
        )

        return {
            "status": "success",
            **report
        }

    except Exception as error:

        monitor.emit(
            "EP_BVA",
            message=f"Analysis failed: {str(error)[:300]}"
        )

        return {
            "status": "failed",
            "error": str(error)[:300]
        }
    
# Model/state-based testing
def run_state_model(task, env, monitor):

    if not ENABLE_STATE_MODEL:

        return {
            "status": "disabled"
        }

    monitor.emit(
        "STATE_MODEL",
        message="Generating state-based testing scenarios..."
    )

    command = (
        f"state_model {shlex.quote(task.package)} "
        f"--top {STATE_MODEL_TOP} "
        f"--max-chars {STATE_MODEL_MAX_CHARS}"
    )

    try:

        result = env.execute({
            "command": command
        })

        if result.get("returncode") != 0:

            raise RuntimeError(
                result.get("output", "")
            )

        report = json.loads(
            result["output"]
        )

        monitor.emit(
            "STATE_MODEL",
            message=(
                f"Test files={report['test_files']} | "
                f"Existing tests={report['test_functions']} | "
                f"Traces={report['observed_traces']} | "
                f"Scenarios={report['total_scenarios']} | "
                f"Returned={report['returned_scenarios']}"
            )
        )

        return {
            "status": "success",
            **report
        }

    except Exception as error:

        monitor.emit(
            "STATE_MODEL",
            message=(
                f"Analysis failed: {str(error)[:300]}"
            )
        )

        return {
            "status": "failed",
            "error": str(error)[:300]
        }


def solve(task, model, env) -> None:
    monitor = LiveMonitor(task, model)

    # Compact context before every official model request.
    managed_model = ContextManagedModel(model, enabled=ENABLE_CONTEXT_MANAGEMENT)

    monitored_model = MonitoredModel(managed_model, monitor)
    monitored_env = MonitoredEnvironment(env, monitor)

    monitor.start()

    monitor.emit(
    "CONTEXT",
    message=(
        "Enabled"
        if ENABLE_CONTEXT_MANAGEMENT
        else "Disabled"
    )
)

    status = "Unknown"

    try:

        # Load original prompt
        prompts = yaml.safe_load(
            (Path(task.student_dir) / "prompts" / "agent.yaml").read_text()
        )

        # Extract specifications before the first model request
        specification = run_spec_extract(
            task,
            monitored_env,
            monitor
        )

        # Generate algorithmic testing inputs
        ep_bva_report = run_ep_bva(
            task,
            monitored_env,
            monitor
        )

        # State based model
        state_model_report = run_state_model(
            task,
            monitored_env,
            monitor
        )

        # Original DefaultAgent configuration
        agent = DefaultAgent(
            monitored_model,
            monitored_env,
            system_template=prompts["system_template"],
            instance_template=prompts["instance_template"],
            step_limit=task.step_limit,
            cost_limit=0,
            output_path=task.trajectory_path,
        )

        # Original execution loop
        result = agent.run(
            project=task.project,
            package=task.package,
            summary=task.summary,
            new_tests_dir=task.new_tests_dir,
            max_tests=task.max_tests,
            tools=task.tools,

            # Specification extraction additions
            enable_spec_extract=ENABLE_SPEC_EXTRACT,
            specification=json.dumps(
                specification,
                separators=(",", ":")
            ),

            # Algorithmic EP/BVA
            enable_ep_bva=ENABLE_EP_BVA,
            ep_bva_report=json.dumps(
                ep_bva_report,
                separators=(",", ":")
            ),

            # State based model
            enable_state_model=ENABLE_STATE_MODEL,
            state_model_report=json.dumps(
                state_model_report,
                separators=(",", ":")
            ),
        )

        if isinstance(result, dict):
            status = result.get("exit_status", "Unknown")
        else:
            status = "Finished"

    except BaseException as error:
        status = type(error).__name__
        raise

    finally:
        monitor.finish(status)
        
