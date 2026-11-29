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

# Static analysis configuration
STATIC_ANALYSIS_TOP_K = 25

# EP/BVA configuration
EP_BVA_TOP_K = 10
EP_BVA_MAX_CANDIDATES = 15

# Model-based testing configuration
STATE_MODEL_TOP_K = 10

# Metamorphic testing configuration
METAMORPHIC_TOP_K = 10
METAMORPHIC_MAX_SOURCES = 10
METAMORPHIC_MAX_CASES = 8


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

        return json.dumps(output, indent=2)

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
    agent = DefaultAgent(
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
