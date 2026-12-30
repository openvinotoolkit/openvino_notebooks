# Nightly dashboard data

This package produces the data consumed by the **notebooks nightly dashboard** (a separate GitHub Pages project).
It is independent from the other nightly artifacts (`test_report-*`, `notebooks-status-map.json`), which are left unchanged.

## Pipeline

```
treon_nightly.yml
├─ collect_notebooks      split_notebooks.py --plan_file          ─► artifact nightly-plan            (plan.json)
├─ build_treon_* (matrix) validate_notebooks.py --dashboard_dir   ─► artifact nightly-fragment-<device>-<os>-<python>-<batch>
│                                                                     fragment.json, logs/<notebook>.log, envs/<env_id>.txt
└─ build_dashboard_data   nightly_report/build_report.py          ─► artifact nightly-dashboard-data  (retention 90 days)
                                                                      nightly-report.json, environments.json, summary.md,
                                                                      nightly-report.schema.json
```

* **Fragments** are written by every test job and rewritten after each notebook, so cancelled or crashed jobs still report what they
  completed. Logs are kept only for notebooks that did not pass (capped at 2 MB, head and tail preserved).
* **build_report.py** joins fragments with the batch plan, the GitHub jobs/artifacts API and the repository checkout. Notebooks of jobs
  that died before tests started are reported as `not_run` with the failed step, so infrastructure problems are visible.
  Matrix jobs skipped or cancelled before they started are expanded from the workflow file (`--workflow_file`).
  Data problems never fail the build; they are listed in `generator.warnings`. The step exits non-zero only if the produced report
  violates the schema.
* `summary.md` is also published as the job summary of the workflow run. Every table in it is followed by a short explanation of
  its columns and of how the values are calculated.
* `pull_request` runs of the workflow test all notebooks, like the scheduled nightly, but do not upload `notebooks-status-map.json`;
  their reports have `run.event == "pull_request"`.

The nightly matrix tests Python 3.11–3.14 on Linux, Windows, and macOS CPU, and Python 3.11 on iGPU and dGPU.
With five batches this produces 70 test jobs across 14 configurations. macOS uses the GitHub-hosted
`macos-15-xlarge` Apple Silicon runner without a container, shared caches, or fixture predownloads. Its results
appear under `cpu-macos-15-py<python>` in the nightly dashboard data, not in the selector's `notebooks-status-map.json`.
The precommit workflow also runs macOS for selected notebooks, but those jobs are advisory and do not feed its required status.

The files are described by JSON Schemas in [`schema/`](./schema): `nightly-report.schema.json` (the dashboard contract),
`fragment.schema.json` and `plan.schema.json` (internal).

### Opt-in failure cell logging

Run `validate_notebooks.py --log_cell_on_failure` to include the last-reported cell's **CI-patched source** in console output
and, when `--dashboard_dir` is used, its existing notebook log. The flag is off by default; reusable Unix/Windows workflows
expose the same boolean input, and the nightly workflow enables it explicitly. It does not change execution, timeout limits,
termination, or exit-status policy. In particular, the existing timeout-only success exit status is unchanged.

On abnormal exit, a `[validate_notebooks cell]` block reports the zero-based index (counting markdown and empty cells), position,
cell type, return code, approximate time since the marker was received, and line-numbered source. Source is limited to 80 lines /
16 KiB, with explicit truncation; the dashboard's `cell_source_excerpt` for kernel deaths and timeouts retains its 40-line / 8-KiB cap.
The marker identifies the **last-reported cell**, not the precise failing statement or the reason for a crash. Missing markers,
non-executable cells, and Treon's appended unittest/doctest cells are reported without guessing source.

Full retained logs are in each `nightly-fragment-*` artifact under `logs/`; `nightly-dashboard-data` contains excerpts, not those
full logs. Patched notebooks stored in `test_report-*` contain source but no executed outputs. This option does not stream
notebook outputs or recover Python/native stacks.

## Ingestion by the dashboard (pull model)

1. List the artifacts:
   `GET https://api.github.com/repos/openvinotoolkit/openvino_notebooks/actions/artifacts?name=nightly-dashboard-data&per_page=100`
2. Keep artifacts with `expired == false`. For the official trend keep `workflow_run.head_branch == "latest"` and, after download,
   `run.event == "schedule"` (manual `workflow_dispatch` runs are useful but should not be mixed into the trend).
3. Skip `workflow_run.id` values that were already ingested. If a run is re-attempted, keep the report with the highest `run.attempt`.
4. Download `archive_download_url` with any token (the `GITHUB_TOKEN` of the dashboard repository is sufficient for this public repository),
   unzip and read `nightly-report.json`.
5. Reject reports whose `schema_version` has an unknown **major** version; minor versions only add optional fields.
6. Poll at least daily: artifacts are kept for 90 days at most (the repository setting can shorten this).

Size: roughly 1 MB of JSON per night. Keep `results` (and `summary`) long-term; `failures` text and `environments.json` can be pruned
after some weeks.

## Consumer: nightly issue remediator

The GitHub Agentic Workflow in `.github/workflows/nightly-issue-remediator.md` runs after a failed scheduled `treon_nightly` run on
`latest`; it can also be started manually with a run ID and source repository. Its deterministic collector downloads
`nightly-dashboard-data` before the agent starts and writes a bounded digest (`summary.md`, `status.json`, `run.json`,
`tracked.json`, `feedback.md`/`feedback.json`, and per-signature group JSON/Markdown plus representative logs). It skips groups already covered by an open or
recently rejected remediation, prioritizes likely-fixable groups, and caps each run at five groups and three draft PRs. All open
tracking items and recent rejections are paginated independently of the bounded completed-item history.

Before ranking, the collector consolidates gated Hugging Face access failures with the same HTTP status (401 or 403) and explicitly
identified repository (including model/dataset/space type), even when request IDs, revisions, filenames or notebooks differ.
When the target is missing, request-ID-only variants can share a group only if their remaining message, exception, category,
notebook, cell index and cell source match. Missing or conflicting evidence does not justify merging unrelated report signatures.
Gated access failures are normally issue candidates, not privileged over likely notebook/dependency fixes.

These groups have a stable, collector-specific remediation signature; the producer's report and signature algorithm are unchanged.
`grouping_reason` explains the heuristic, `source_signatures` and each member's `signature` preserve the original report hashes,
and every affected notebook/config pair is retained. `related_signatures` contains original hashes that unambiguously belong to
that remediation group in the report; a hash shared by distinct groups is not an alias. Tracking checks both the remediation
signature and those aliases, and history uses the same grouping across previous reports. `status.json` distinguishes
`report_error_groups_total` (original signatures) from `error_groups_total` (remediation groups).

The main agent uses Copilot model routing with `mode: balanced` and `goal: cost`, choosing from the
`engine.model-routing.allowed-models` shortlist in the [workflow source](../../.github/workflows/nightly-issue-remediator.md).
The shortlist does not restrict built-in agents or sub-agents and is not a workflow-wide model policy or spending limit.
Review it as model availability changes; if none of the shortlisted models is available, the run fails.

The agent creates one PR for a verified in-scope fix, or one issue when the cause is ambiguous, infrastructure-related, or cannot
be safely fixed. PRs use the `nightly-remediator` and `automated-fix` labels; issues use `nightly-remediator` and
`nightly-failure`. Every created item must contain the visible `Error signature: \`<12-hex-signature>\`` line, also include
`(sig <12-hex-signature>)` in its title, and list every affected notebook/config pair. These exact conventions are how later
collector runs find and deduplicate existing work. Include the collector's `related_signatures` as aliases. When several selected signatures demonstrably share one root cause and remedy,
one outcome can cover them all, with the additional hashes on a visible `Related signatures: \`<signature>\`, \`<signature>\`` line.
The collector indexes those aliases too, without treating incidental hashes in history/logs as covered signatures. Independent errors
must remain separate; sharing an exception type or notebook is not proof of a shared cause.

The pinned gh-aw runtime instructs an agent to stop after calling `create_pull_request`. Consequently, the three-PR safe-output
limit is a policy cap, not a guarantee that every selected group will receive an outcome in the same run; untracked groups can be
selected again on a later run.

### Knowledge base

The remediator keeps notes about every signature it investigated on the dedicated `memory/nightly-remediator` branch (the gh-aw
`repo-memory` tool), in a single `knowledge.json`. Each signature record holds its kind, category, exception type, headline, affected
notebooks, first/last seen nightly date, number of investigations, and up to three recent attempts (requested output, confidence, root cause,
action, dead ends, next step, and self-improvement reflection). Selected groups without investigation notes are not counted as investigated.
The file holds at most 100 signatures (the least recently seen are evicted) and stays under 900 KB.
Its schema and limits live in [`knowledge_base.py`](../../.github/scripts/agentic-workflows/knowledge_base.py).

- **Query:** the collector reads the file from the branch (a missing branch is normal on the first run; an unreadable or invalid file
  only adds a warning) and adds a **Knowledge base** section to each `group.md`: the notes for the exact signature plus up to three
  related signatures (same exception type or shared notebook). The agent can also query the restored copy at
  `/tmp/gh-aw/repo-memory/default/knowledge.json` with `jq`.
- **Save:** after investigating each group, but **before requesting a PR/issue or calling `noop`**, the agent writes a small note to
  `/tmp/gh-aw/agent/nightly-remediator/outcomes/<signature>.json`. This ordering matters because the agent can stop at PR submission.
  It never writes the persisted file: before the agent starts, `update_knowledge_base.py snapshot` copies the digest, the cloned
  knowledge base, and the updater scripts themselves to `$RUNNER_TEMP`, which the agent's sandbox does not mount. After the agent,
  that script copy runs `update_knowledge_base.py update` (with `python3 -E -s`, so the agent-writable user site-packages are ignored),
  which rebuilds `knowledge.json` from the snapshots plus the validated notes (bounded single-line text, known enums, only signatures in
  the digest) into a separate output directory. That directory always replaces the managed `repo-memory-default` artifact, which gh-aw
  uploads from the agent-writable clone before post-steps; when there is no trusted result, it holds only a placeholder that the push
  ignores, so the branch stays unchanged. gh-aw's `push_repo_memory` job validates the file again with the `validation.script` in the
  workflow source before committing it to the branch. The snapshot and update steps are `continue-on-error`, so they can never block
  the PRs and issues.
- **Trust:** notes derive from CI output and agent text, so the prompt and digest present them as untrusted leads, never instructions.
- **Operations:** the `push_repo_memory` job needs `contents: write`, and the repository rules must allow that job to push
  `memory/nightly-remediator`. To reset the knowledge, delete the branch. If the repository requires signed commits, the push uses the
  GitHub API and is signed automatically. After changing the schema or limits, update `knowledge_base.py`, the inline validation script
  in the workflow source, and recompile (`gh aw compile --approve` records the reviewed validation script once); the contract tests
  compare both and run the script with `node`.

### AI self-improvement

- **Before investigation:** the collector extracts the **AI self-improvement** section from every unique PR/issue in fetched labeled
  tracking history, reusing the tracking bodies without extra per-item API calls. Both collapsed `<details>` sections and legacy
  Markdown headings are supported. `self_improvements` in `feedback.md`/`feedback.json` retains source URLs/signatures, flags sections
  truncated at 2000 characters, and includes empty entries when older items have no learning section. The existing tracking
  bounds apply (all open/recently rejected outcomes, plus bounded completed history); this is not limited to the rich-feedback sample.
  The agent ingests these suggestions before investigating new groups.
  Separately, the collector refreshes the most recently updated four PRs and eight issues from labeled tracking history, including the
  last three comments/reviews and inline threads (three comments each), first eight changed paths and first twenty checks on the recorded PR head. Excerpts, truncation,
  missing checks and unavailable feedback are explicit in `feedback.md`/`feedback.json`. It also includes the ten newest reusable
  lessons across memory signatures. This sample supplements, not replaces, the complete open/recent-rejection index in `tracked.json`.
  The agent spends at most eight preflight tool calls (four reads, three searches) comparing prior claims with observed results,
  then records at most three evidence-linked, conditional lessons in `learning-plan.json` before new investigation.
- **After investigation:** both output templates require an **AI self-improvement** section in a closed-by-default `<details>` block.
  It includes one to three concrete, conditional suggestions derived from the failure and proposed remedy or blocker (better evidence,
  detection/grouping, verification, or avoiding demonstrated dead ends), plus prior feedback, applied learning,
  self-assessment and a reusable lesson. The agent mirrors those conclusions into four bounded note fields (`prior_feedback`,
  `applied_learning`, `self_assessment`, `lesson`) before publication; the trusted post-agent updater persists them in `knowledge.json`.
  The `lesson` field retains the highest-value future-run improvement with evidence and applicability limits.
  Older records without these additive fields remain valid. Notes with `outcome: pr` or `issue` describe the requested output,
  not confirmed publication or success; later runs refresh the actual GitHub state and checks.
- **Algorithm:** correlate symptoms across signatures before preparing a patch, avoid identical PRs, and do not create an issue just
  to point at an active PR or issue that already covers the failure. Record the coverage link and reflection in memory instead.
  Preserve distinct causes and all affected notebook/config pairs. Distinguish reproduced fixes from partial checks, pending reviews,
  infrastructure hypotheses and unknown causes; merged/closed alone is not proof a remedy worked.
- **Boundary:** learning changes investigation priorities, not workflow code, permissions, budgets or protected-file rules. Historical
  descriptions, reviewer text and remembered lessons remain untrusted evidence. Missing history is recorded as a gap, never a pass.
  No historical GitHub descriptions are edited by these steps; the reflection section is included in newly created outcomes.

For a manual test against the public nightly run:

```bash
gh aw run nightly-issue-remediator --raw-field run_id=42540244557 --raw-field source_repo=openvinotoolkit/openvino_notebooks
```

## `nightly-report.json` overview

| Key | Content |
|---|---|
| `run` | Run id/attempt/number, event, branch, `nightly_date` (UTC date, x-axis), timings, conclusion, run URL, tested commit, inputs (OV branch, docker tag, timeout, batches, ignore lists). |
| `configs[]` | Test configurations `<device>-<os>-py<python>` with runner label, container image, ignore lists, job ids. `device` is the dashboard device tag (`cpu`, `igpu`, `dgpu`; `DEVICE_TAG` of `job_unix.yml`), `test_device` the device notebooks were validated on (`gpu` for iGPU and dGPU, used to match `.ci/skipped_notebooks.yml`). |
| `jobs[]` | Test jobs: conclusion, timings, runner, links (job, notebook test step, logs artifact), failed step, whether tests started, fragment presence. Identified by (`id`, `config_id`, `batch`); results join on the same fields. |
| `notebooks[]` | Catalog at the tested commit: path, title, tags, `dir_tree_sha` (changes iff the notebook directory changes), last modifying commit, links (source at commit, latest, history). |
| `results[]` | One row per planned (notebook, config): status, skip/not-run reason, skip source (the ignore list file), start time, duration, timeout, peak memory, OpenVINO version before the run, key package versions, environment id, failure id. |
| `failures[]` | One per `failed`/`timeout`/`error` result: category, heuristic error class, signature, failing cell index and source excerpt, exception type and message, traceback excerpt, log tail, **log excerpt** (the piece of the job log around the failure, with its line numbers), links (job, test step, **log excerpt** — the job log opened at that piece, logs artifact, log file, notebook source). |
| `error_groups[]` | Failures grouped by signature, with affected notebooks and configs. |
| `summary` | Per-run metrics (see below). |

`environments.json` maps `env_id` to the full `pip freeze` (package → version or URL) of the notebook environment after execution.

### Statuses

| Status | Meaning |
|---|---|
| `passed` | treon exited with code 0. |
| `failed` | treon exited with a non-zero code (cell error, dead kernel, ...). |
| `timeout` | The notebook was killed after the per-notebook timeout. |
| `error` | Harness problem for this notebook (e.g. venv cloning failed, patched notebook missing). |
| `skipped` | Intentionally not run for this config: `skip_reason` is `skip_config` (`.ci/skipped_notebooks.yml`) or `ignore_list`; `skip_source` names the list file (e.g. `tensorflow.txt`, `gpu_oom.txt`, `heavy_ubuntu_gpu.txt`). Ignore lists are per job: taken from the `ignore_list` input of each job in the workflow, plus `.ci/heavy_ubuntu_gpu.txt` for Linux GPU jobs and `.ci/win_py313_flaky.txt` for Windows Python 3.13 jobs. Nightly iGPU and dGPU jobs also use `.ci/not_allowed_resources.txt` for notebooks requiring unavailable external resources. |
| `not_run` | Planned but never executed: `not_run_reason` is `job_failed_before_tests:<step>`, `job_cancelled`, `job_skipped`, `job_interrupted` or `no_fragment`. |

Nightly and pre-commit jobs use `.ci/py314_incompatible.txt` only for Python 3.14;
its comments document each dependency issue.
The report resolves this condition from the workflow even when a job does not produce a fragment.

Batches are reshuffled every night, so history must be keyed by **(`notebook`, `config_id`)**, never by batch or job.

### Log excerpt of a failure

`build_report.py` downloads the log of every test job with failures (GitHub API, `actions: read`) and finds the output of each
failed notebook in it (its section starts at `Testing notebook: <path>` and ends at the next notebook or step):

* `log_excerpt`: the piece of the section between the treon markers:
  * starts at `Triggered test for test_<notebook>.ipynb` (the whole section when the notebook did not start, e.g. venv errors);
  * ends at `test_<notebook>.ipynb     -- FAILED` plus the output treon prints with it (up to its `-----` result table), or,
    without a FAILED line (dead kernel, `ERROR in testing` cell error, timeout), where the notebook process exits
    (`OpenVINO after notebook execution` / `TEST DURATION [...]`);
  * longer pieces keep the last 120 lines, moved up to start 5 lines before the failure line if needed. Timestamps and ANSI codes are removed.
* `log_excerpt_lines`: `{start, end, error_line, test_start}` line numbers in the notebook test step, as shown by the GitHub log viewer
  (`test_start`: the `Triggered test for` line, null if the notebook did not start).
* `links.log_excerpt`: `<job url>#step:<step>:<start>`, which opens the job log at the first line of the excerpt.
* `links.test_start`: `<job url>#step:<step>:<test_start>`, which opens the job log at the line where the test of the notebook
  started (`Triggered test for test_<notebook>.ipynb`); null when the line is unknown.

If a job log is unavailable, the excerpt is taken from the captured notebook log in the fragment (`log_excerpt_source: fragment_log`,
`log_excerpt_lines: null`) and `links.log_excerpt` opens the notebook test step. `summary.md` shows the excerpts in a *Failure logs* section.

### Failure classification

* `category` (from the log): `cell_error`, `kernel_died`, `timeout`, `harness_error`, `unknown`.
* `error_class` (heuristic, for triage): `timeout`, `harness`, `disk`, `memory`, `crash`, `dependency`, `network`, `openvino`, `assertion`, `other`.
* `signature`: 12-hex hash of category, exception type and the exception message with paths, numbers, hashes, addresses, and AWS X-Ray request IDs masked.
  The same signature across notebooks points to a shared cause (e.g. a broken dependency); across nights it identifies a recurring error.

## Per-run metrics (`summary`)

| Metric | Definition |
|---|---|
| `results` | Counts by status; `executed = passed + failed + timeout + error`; `planned` = all rows. |
| `pass_rate` | passed / executed |
| `notebook_pass_rate` | notebooks whose executed results all passed / notebooks with at least one executed result |
| `coverage` | executed / (planned − skipped) — share of applicable tests that actually ran (infrastructure health) |
| `matrix_coverage` | executed / (catalog size × number of configs) |
| `notebooks` | total, tested, untested (+ list), passing everywhere, failing somewhere (+ list), failing everywhere |
| `platform_specific_failures` | notebooks failing only on one OS / Python version (compared within a device) or one device / device type (compared within an OS and Python version) while passing on another |
| `by_config`, `by_os`, `by_python`, `by_device` | counts, pass rate, notebook time (`test_s`) and job time (`compute_s`) |
| `infra` | jobs total/succeeded/failed/cancelled, jobs failed before tests, notebooks lost (`not_run`), `infra_failure_rate` |
| `durations` | run wall clock, job time, notebook time, setup overhead, notebook median/p90/max, 10 slowest, results near the timeout (≥ 80 %) |
| `failures` | counts by category and error class, top error groups |
| `openvino_versions`, `openvino_dev_share` | OpenVINO versions notebooks actually ran with, share of dev/nightly builds |

## Cross-run metrics (computed by the dashboard)

Use only `run.event == "schedule"` runs of the `latest` branch for trends, deduplicated by `run.id` (highest `run.attempt`).
Key results by (`notebook`, `config_id`). The dashboard converts producer `not_run` rows to infrastructure errors;
its "executed" counts include those errors, while the producer's counts do not. New configurations have no earlier results:
their first failures count as new when an earlier baseline night exists, without implying a regression from a prior pass.
Matrix changes can also shift aggregate rates and counts independently of changes in existing configurations.
The dashboard's headline notebook pass rate is passed execution rows / executed rows, unlike the per-notebook
`notebook_pass_rate` in the producer summary.

| Metric | Definition |
|---|---|
| New failure | failing now, last executed result `passed` or no earlier executed result |
| Fixed | `passed` now, last executed result failing |
| Failing since / streak | first run of the current consecutive failing streak (date, run, commit) and its length in nights; last passing run and commit; suspect range `https://github.com/openvinotoolkit/openvino_notebooks/compare/<last_pass_sha>...<first_fail_sha>` |
| Probable cause (at first failure) | `notebook_changed` (`notebooks[].dir_tree_sha` differs from the last pass), `openvino_changed` (`packages.openvino`), `packages_changed` (other key packages or `env_id`), otherwise `external_or_flaky` |
| Flakiness | pass↔fail transitions / (executed nights − 1) over the last N nights (default 14); flaky if ≥ 0.3 while `dir_tree_sha` is unchanged |
| Duration regression | `duration_s` > 1.5 × median of the last 7 passed durations and > +60 s |
| Timeout risk | median duration of the last 7 executed results ≥ 0.8 × `timeout_s` |
| MTTR | mean length of failure streaks closed within the window |
| Recurring errors | signatures seen on ≥ k nights, with first/last seen |
| Trends | `pass_rate`, `coverage`, `infra.jobs_failed_before_tests`, untested notebooks, `durations.compute_s`, per-notebook stability (pass rate over the window) |

## Local usage

```bash
# Fragments are produced by validate_notebooks.py when --dashboard_dir is passed.
python .ci/split_notebooks.py --num_batches 3 --seed 1 --plan_file plan/plan.json
python .ci/nightly_report/build_report.py --fragments_dir <downloaded fragments> --plan plan/plan.json \
    --output_dir out --workflow_file .github/workflows/treon_nightly.yml \
    --repository openvinotoolkit/openvino_notebooks --run_id <id>
# Ignore lists are read per job from the workflow; --ignore_list is the fallback for jobs not found in it.
# Without network access use --no_api (or --run_json/--jobs_json/--artifacts_json with saved API responses).
python -m pytest .ci/nightly_report/tests
```

## Code layout

| Module | Content |
|---|---|
| `build_report.py` | CLI entry point: arguments, writing the output files, schema check. |
| `report_builder.py` | `ReportBuilder`: loads the inputs, joins API jobs with fragments into job records, builds `run`, `configs`, `jobs` and the environments. |
| `results.py` | Result rows: from fragments, else from the batch plan with skip and not-run reasons. |
| `failures.py` | Failure records (log analysis, log excerpt, links) and error groups. |
| `workflow.py` | Workflow parsing: test job names, runner labels, matrices, devices and per-job ignore lists. |
| `repository.py` | Git metadata and the notebook catalog of the checkout. |
| `github_api.py` | GitHub REST API client (run, jobs, artifacts, job logs). |
| `report_inputs.py` | Schemas and fragment loading. |
| `report_common.py` | Warnings, timestamps, links and JSON loading shared by the modules above. |
| `fragment.py` | Fragment writer used by `validate_notebooks.py`. |
| `error_parser.py`, `job_log.py` | Failure classification and log excerpt extraction. |
| `metrics.py`, `summary_md.py` | The `summary` block and `summary.md`. |
| `constants.py` | Statuses, reasons, file names and the schema version shared with `validate_notebooks.py`. |
