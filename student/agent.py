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
ENABLE_EP_BVA = False
ENABLE_MODEL_BASED = False
ENABLE_METAMORPHIC = False

# Static analysis configuration
STATIC_ANALYSIS_TOP_K = 25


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


def solve(task, model, env) -> None:

    # Phase 1: Load agent prompts
    prompts = yaml.safe_load(
        (Path(task.student_dir) / "prompts" / "agent.yaml")
        .read_text()
    )

    # Phase 2: Perform static analysis
    static_analysis_results = run_static_analysis(
        task, env
    )

    # Phase 3: Initialize the LLM agent
    agent = DefaultAgent(
        model,
        env,
        system_template=prompts["system_template"],
        instance_template=prompts["instance_template"],
        step_limit=task.step_limit,
        cost_limit=0,
        output_path=task.trajectory_path,
    )

    # Phase 4: Generate targeted tests
    agent.run(
        project=task.project,
        package=task.package,
        summary=task.summary,
        new_tests_dir=task.new_tests_dir,
        max_tests=task.max_tests,
        tools=task.tools,
        static_analysis=static_analysis_results,
    )

