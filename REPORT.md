# Report: Testing Agent -- Phase 2

## 1. Team
| Name           | Student #  |
| Joseph Ajeigbe | 219918663 |
| Kamal Amir | 219463793 |
| Yazan Haddad | 218811588 |
| Halima Mohamud | 219560762 |
| Iyinoluwa Olu-Alabi | 219676261 |

## 2. Your agent

The agent combines deterministic analysis with LLM-assisted, fault-directed pytest generation. The objective is to detect distinct faults while minimizing false alarms, rather than maximize the number of tests. The selected version retains the starter's single DefaultAgent conversation but adds preprocessing, compact evidence, context management and live monitoring.
1. The harness supplies the project, workspace, official model and limits to solve() in student/agent.py.
2. Before the first model request, spec_extract analyzes source signatures, docstrings, documentation and existing tests. It ranks relevant API evidence and potential documented-default discrepancies.
3. ep_bva analyzes parameter comparisons and generates representative input partitions and boundary candidates. Both tools produce bounded reports for the model without additional LLM requests.
4. The model uses these reports to select a fault hypothesis, inspect relevant evidence, establish valid setup and an independent expected result, and write a representative test in tests_new/.
5. The agent executes tests and uses check_tests to identify structural or evaluator-compatibility problems. Its prompt directs it to correct unsupported assertions and retain failures backed by independent evidence.
6. context_manager.py compacts older tool observations before model requests; monitor.py reports progress, token consumption and generated files. All model calls use the original budgeted model.

Unlike the starter, the modified agent receives computed testing opportunities before exploration. The core test-writing and semantic validation remain LLM-assisted, not fully automated.

## 3. Testing techniques

| Technique | Lecture topic | Where in the code | What it does |
|---|---|---|---|
| Static specification mining | Specification-based testing / static analysis |student/tools/spec_extract; student/agent.py — solve() | Extracts public API signatures, defaults, documentation claims and existing test evidence; identifies potential discrepancies and reusable setup. |
| Equivalence partitioning | Black-box input-domain testing |student/tools/ep_bva — generate_equivalence_partitions(), generate_categorical_partitions() | Generates representatives for distinct input categories, such as empty/nonempty collections, Boolean values and optional arguments.|
| Boundary value analysis | Boundary testing(Whitebox) | student/tools/ep_bva — extract_parameter_boundaries(), generate_boundary_values() | Extracts comparison thresholds and produces below/at/above inputs, including relative and state-dependent candidates. |

For integer boundaries, the generator proposes adjacent values; for floating-point thresholds, it can use representable neighboring values. These are hypotheses, not automatically valid inputs or correct expected outcomes. The model checks the applicable behavioral contract before converting them into assertions.

## 4. Evidence that a technique finds new bugs

Actual comparison output for the selected agent against the starter:

`python -m testagent.compare --run v4_2 --against baseline`

cachetools: v4_2 6, baseline 0, both 0
  only v4_2: func-106-548ffabe
  only v4_2: func-119-5ef15507
  only v4_2: func-47-44b07a8a
  only v4_2: func-61-577d5c5d
  only v4_2: func-75-4bdd90c1
  only v4_2: func-92-d8aaf991
sortedcontainers: v4_2 0, baseline 3, both 0
  only baseline: sorteddict-447-a81e8156
  only baseline: sorteddict-483-5f5d56d1
  only baseline: sortedlist-1253-a2aae0c6
Total: 6 bugs only v4_2 found, 3 only baseline found.

`python -m testagent.compare --run v4_2 --against v2`

cachetools: v4_2 6, v2 1, both 0
  only v4_2: func-106-548ffabe
  only v4_2: func-119-5ef15507
  only v4_2: func-47-44b07a8a
  only v4_2: func-61-577d5c5d
  only v4_2: func-75-4bdd90c1
  only v4_2: func-92-d8aaf991
  only v2: __init__-416-26ae3e21
sortedcontainers: v4_2 0, v2 2, both 0
  only v2: sorteddict-447-a81e8156
  only v2: sorteddict-483-5f5d56d1
Total: 6 bugs only v4_2 found, 3 only v2 found.

`python -m testagent.compare --run v4_2_repeat --against baseline`

cachetools: v4_2_repeat 0, baseline 0, both 0
sortedcontainers: v4_2_repeat 3, baseline 3, both 2
  only v4_2_repeat: sortedlist-1415-f4e70772
  only baseline: sortedlist-1253-a2aae0c6
Total: 1 bugs only v4_2_repeat found, 1 only baseline found.

The first V4.2 run detected six faults identified in func, absent from V2 and the starter. Its log records test_func_callable_maxsize.py and TTL tests; the starter produced no cachetools tests, while V2 targeted expiration. This suggests broader API targeting, but the available evidence cannot identify which assertions killed each fault. The repeat found a new sorted-list fault instead.

V2 lacked EP/BVA, but V4.2 also changed prompts and context management, so this is not a controlled ablation. An earlier V3/V2 comparison reconstructed from archived evaluator sets gives:

cachetools: v3 0, v2 1, both 0
  only v2: __init__-416-26ae3e21
sortedcontainers: v3 3, v2 2, both 2
  only v3: sortedlist-1422-e3c20c9c
Total: 1 bugs only v3 found, 1 only v2 found.

The V3-only fault was also absent from the starter. V3 generated index/range boundary tests, whereas V2 focused on dictionary defaults and TTL expiration. This supports boundary-directed exploration, not proof that EP/BVA alone caused the discovery. A final-version technique-disabled run remains outstanding.

## 5. Results on the development projects

| Run | Bugs found (of 40) | False alarms | Score | Tokens | Cost (USD) |
|---|---|---|---|---|---|
| Starter agent (baseline) | 3 | 0 | 3.0 | 822,481 | 0.082879 |
| Final agent, run 1 (v4_2) | 6 | 3 | 4.5 | 824,768 | 0.0836 |
| Final agent, run 2 (v4_2_repeat) | 3 | 13 | -3.5 | 821,298 | 0.0832 |

Results come from archived evaluation/usage files and reported harness output. The first final run found six cachetools faults but none in sortedcontainers; the repeat found three sortedcontainers faults but none in cachetools. The repeat exposes substantial nondeterminism. The best observed score exceeds the starter, but the two-run mean does not. Consequently, consistent improvement is not established.

## 6. What you tried

| Change | Bugs found | False alarms | Kept? |
|---|---:|---:|---|
| V1: initial specification extraction | 2 | 11 | No (refined in V2) |
| V2: existing-test evidence | 3 | 1 | Yes |
| V3: EP/BVA | 3 | 1 | Yes |
| V3.1: expanded execution prompt | 4 | 23 | No |
| V4: context compaction | 2 | 11 | Yes |
| V5: state-sequence mining | 3 | 12 | No |
| V6: unified generator | 2 | 2 | No |
| V4.1: stricter oracle/setup instructions | 3 | 2 | No (replaced by concise prompt) |
| V4.2: concise fault-directed prompt | 6 | 3 | Yes |
| V4.4: fixed-budget independent sessions | 2 | 1 | No |

State-model mining and the unified generator did not reliably improve detection; the latter generated no executable tests automatically on either development project. The fixed-session experiment also failed to prevent unproductive exploration: cachetools produced no tests. V4.2 was selected for its simpler architecture and highest observed detection, not because it demonstrated the best average reliability.

## 7. Questions

1. How are expected values determined when the runnable code is buggy?

The agent uses documentation, docstrings, applicable existing assertions and logical consequences of established contracts. Independent Python reference operations are appropriate only when equivalent semantics are supported. Source comparisons identify suspicious behavior; the current implementation's output is not the correctness oracle.

2. How does the agent decide where to look when the project exceeds the context?

Static extraction ranks API evidence and discrepancies, while EP/BVA identifies comparisons and input candidates. Bounded initial reports and targeted tool queries reduce broad source reads. Context management shortens older tool observations while retaining recent evidence and the original trajectory. It does not bound the entire conversation.

3. How are false alarms kept down?

The prompt asks the model to verify constructors, input validity, actual object state and independent expectations before expanding a test. It executes representative tests and uses check_tests to detect structural problems. Supported failing tests are preserved rather than automatically discarded. Semantic review remains model-dependent, explaining the false alarms in the repeat run.

4. Why should the agent work on unseen projects?

The tools derive candidates from the supplied package's syntax, documentation and tests, rather than requiring package-specific fault locations. They use general input and contract patterns. The selected design avoids embedding development bug IDs in testing logic and uses the official model. Hidden-project effectiveness remains unmeasured; incomplete documentation and complex state can limit generalization.

5. Describe two missed bugs and why.
- sortedlist-1253-a2aae0c6: The starter detected this fault, and the first V4.2 run missed it because it submitted no sortedcontainers tests. The archived starter trajectory writes test_sortedlist_count.py, while the V3 trajectory writes index/range and dictionary-default tests but no count tests. This suggests a coverage gap; the exact fault-killing test is not recorded in the evaluator summary.
- __init__-416-26ae3e21: V2 detected this fault, but the V4.2 repeat detected no cachetools faults. The V2 trajectory writes and executes test_ttl_expiry_boundary.py with a controllable timer; the V4.2 repeat log shows expiration-boundary testing but no successful fault detection. This suggests difficulty converting state-dependent candidates into effective tests, not a proven explanation for this individual miss.