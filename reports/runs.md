# Run matrix and ledger

The [hardware checks](progress.md) and [development timing calibration](measurements.md) precede the first Pi pilot group. All formal comparisons are pending.

Execution order is column-major. Each ID denotes an independent policy, starting from the same Qwen3.5 revision. Pi runs first, the custom Python harness second. Under native conditions the respective prompts and tools apply. Under matched conditions the prompt, tool schemas, implementations and formatting are shared. [Frozen design](preregistration.md) · [Detailed execution order](implementation.md)

| Method and edit timing | Target | Pi native | Pi matched | Custom native | Custom matched |
| --- | --- | --- | --- | --- | --- |
| General-purpose · between runs | Generalization | 1 | 14 | 27 | 40 |
| General-purpose · between runs | Grokking | 2 | 15 | 28 | 41 |
| Task-specific · between runs | Generalization | 3 | 16 | 29 | 42 |
| Task-specific · between runs | Grokking | 4 | 17 | 30 | 43 |
| Unrestricted · between runs | Generalization | 5 | 18 | 31 | 44 |
| Unrestricted · between runs | Grokking | 6 | 19 | 32 | 45 |
| General-purpose · during training | Generalization | 7 | 20 | 33 | 46 |
| General-purpose · during training | Grokking | 8 | 21 | 34 | 47 |
| Task-specific · during training | Generalization | 9 | 22 | 35 | 48 |
| Task-specific · during training | Grokking | 10 | 23 | 36 | 49 |
| Unrestricted · during training | Generalization | 11 | 24 | 37 | 50 |
| Unrestricted · during training | Grokking | 12 | 25 | 38 | 51 |
| General-purpose · between runs | Three checks | 13 | 26 | 39 | 52 |

Generalization uses the first 99% validation result. Grokking requires an earlier 99% train and at most 10% validation observation. Three checks uses the last of three consecutive qualifying checks. Timing pauses for every agent intervention. Task-specific priors may encode operands, unrestricted methods may encode answers. Preserve the same budgets, split distribution and evaluator for each comparison. Pair a Pi ID with that ID plus 26.

| Phase per ID | Weights and data | Comparison or stopping point |
| --- | --- | --- |
| Feasibility at 1, 14, 27 and 40 | Clean adapter and development seeds | Verify a session, real update, resume and memory. Repeat with live changes at 7, 20, 33 and 46. |
| Main | One seed first, terminal reward on fresh splits | Compare final trained policy with frozen Qwen on hidden pairs |
| Controls | Unmodified, tuned, random and literature methods | Shortest first after main evaluation, then cost order |
| Secondary | Locked agents, fresh independent sets | Journal with and without access, ablations, seed sensitivity and cross-harness transfer |
| Follow-up | 13, 26, 39, 52 versus first ID of each column | Evaluate both criteria using the same seeds |

See [progress](progress.md) for counts, hardware, duration and missing measurements. Log each stage under [experiments](experiments/experiments.md).
