# The common commands. `just --list` shows them; agents use these instead of memorised ones.

set shell := ["bash", "-euo", "pipefail", "-c"]
set dotenv-path := "infra-local/.env"
# The env file wins over the shell, which on this machine exports another project's variables.
set dotenv-override := true

compose := "docker compose -f infra-local/docker-compose.yml"
# GPU memory in use, in MiB, above which `llm-up` takes the card as held (an idle desktop: about 600)
llm_gpu_idle_mib := "2000"
# Every crate of the tree, an untracked one included: a crate not yet added is still tested.
rust_manifests := "git ls-files --cached --others --exclude-standard -- '*Cargo.toml'"

# List the recipes
default:
    @just --list

# One-time setup of a fresh clone: environment, git hook, guard self-test
setup:
    cd pipelines && uv sync
    pre-commit install
    bash .claude/hooks/test-guard.sh

# Fast Python unit tests (what pre-commit runs)
test:
    cd pipelines && uv run pytest tests/unit -q

# Run one pipeline step with the environment: `just step normalize_bank --start-date 2021-03-05 --end-date 2021-03-05`
step name *args:
    cd pipelines/src && uv run python -m steps.{{name}} {{args}}

# Run a scratch Python script with the environment and the pipelines' modules, from its own directory: `just scratch trace-sample/measure.py 2021-03-04` (a `.py` file under ~/.local/state/shelkyr/scratch/; any other path is refused). For a study: a reported number comes from a recipe of its own
scratch script *args:
    root="$(realpath -- "$HOME/.local/state/shelkyr/scratch")" && \
    path="$(realpath -- "$root"/{{quote(script)}})" && \
    if [[ "$path" != "$root"/*.py || ! -f "$path" ]]; then echo "scratch: $path is not a .py file under $root" >&2; exit 1; fi && \
    cd "$(dirname -- "$path")" && \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH={{quote(justfile_directory() / "pipelines/src")}} \
        uv run --no-sync --project {{quote(justfile_directory() / "pipelines")}} python "$path" {{args}}

# Replay a scenario: `just replay experiments/skeleton.toml --scenario 2021-03-12-01 [--speed 60]` (a scenario of an eval day is refused without `--eval-days-granted-by-owner`). A window by hand, publish-only: `just replay experiments/publish-only.toml --start 2021-03-04T10:00:00+08:00 --end 2021-03-04T11:00:00+08:00`
replay experiment *args:
    experiment="$(realpath -- {{quote(experiment)}})" && cd pipelines/src && uv run python -m replayer "$experiment" {{args}}

# Replay one experiment on a list of scenarios, one after the other, stopping at the first failure: `just replay-scenarios experiments/fixed-rate-15min.toml 2021-03-04-02 2021-03-04-04` (`days`: every day scenario; `train`, `tuning`: the day scenarios of that role). The whole list is checked against the catalogue first, eval days included: a scenario of an eval day needs the owner's grant, `--eval-days-granted-by-owner`, passed on to every replay
replay-scenarios experiment +scenarios:
    experiment="$(realpath -- {{quote(experiment)}})" && cd pipelines/src && \
    names="$(uv run python -m scoring.catalogue {{scenarios}})" && \
    options=() && for token in {{scenarios}}; do if [[ "$token" == --* ]]; then options+=("$token"); fi; done && \
    for name in $names; do \
        uv run python -m replayer "$experiment" --scenario "$name" "${options[@]}" || { status=$?; echo "replay-scenarios: stopped at $name (exit $status)" >&2; exit "$status"; }; \
    done

# An experiment's result over a list of scenarios, its latest done run on each pooled: `just aggregate experiments/fixed-rate-15min.toml 2021-03-04-02 2021-03-04-04` (`days`: every day scenario; `train`, `tuning`: the day scenarios of that role; `--eval-days-granted-by-owner` when the owner granted scoring eval days; `--allow-excluded` for an experiment kept out of report tables)
aggregate experiment +args:
    experiment="$(realpath -- {{quote(experiment)}})" && cd pipelines/src && uv run python -m scoring.aggregate "$experiment" {{args}}

# Score the root-cause explainer on a trigger supplied at each incident's t0, offline and label-aware: `just score-explainer tuning --wait 180` (`train`, `tuning`, `days` or scenario names; `--wait`: one of the waits of `scoring.supplied_trigger`, in seconds; a scenario of an eval day is refused without `--eval-days-granted-by-owner`). The explainer is by default the constant of the train days, the number to beat. `--explainer rules-v1|rules-v2|rules-v3 --calibration <version>` scores a version of the rules explainer instead, on the detector rules of rule-levels-v4, with `--source rules|families` and `--design D1|D2` (defaults rules, D1); it reads the bronze telemetry up to each trigger's read limit and the two normal state versions from Postgres. `--explainer llm-v1|llm-v2 --mode alone|reviewer --calibration <version>` scores the LLM explainer, `--repeats N` times (1 to 5, default 3), each on its own, with `--swap-components` for the contamination check (train days only); it needs `just llm-up` first and `just llm-down` after. Logs one MLflow run, with one run per repeat inside it for the LLM explainer (needs `just up`)
score-explainer +args:
    cd pipelines/src && uv run python -m scoring.explainer_result {{args}}

# Score the root-cause explainer end to end, on each detection of the frozen detector rule-levels-v4 (its latest done run on each day scenario, as `just aggregate` takes them; nothing is replayed): `just score-end-to-end tuning --wait 300 --explainer rules-v2 --calibration family-calibration-train-v2`. The arguments and explainers of `score-explainer`, `llm-v1` and `llm-v2` included (a scenario of an eval day is refused without `--eval-days-granted-by-owner`). Each detection is a trigger carrying its time, read up to it plus the wait; the detections are scored twice (every one, the dismissed ones removed), each incident on the candidates of its matched detection. Reads Postgres (read only), bronze and the labels; logs one MLflow run (needs `just up`)
score-end-to-end +args:
    cd pipelines/src && uv run python -m scoring.end_to_end_result {{args}}

# Report the weight at which a random detector scores 0 on the day scenarios, and its score at the stored NAB_A_FP (needs `just up`; reads the labels and the catalogue, writes nothing; checks nothing)
calibrate-nab:
    cd pipelines/src && uv run python -m scoring.calibrate_nab

# Profile the train days, offline and label-aware: incident visibility on container metrics and business KPIs, user-facing episodes. `just train-profile [2021-03-04 ...] [--output DIR]` (default: every train day, files under ~/.local/state/shelkyr/train-profile/); any day that is not a train day is refused. Reads bronze and the labels, writes local files only (needs `just up`)
train-profile *args:
    cd pipelines/src && uv run python -m scoring.train_profile {{args}}

# Evidence for the exclusion windows of the unlabelled user-facing episodes, on all ten days (the tuning and eval days' KPIs and telemetry read under the owner's grant of 2026-12-02; nothing scored): `just episode-evidence [2021-03-04 ...] [--output DIR]` (default: every dataset day, files under ~/.local/state/shelkyr/user-episodes/). Reads bronze and the labels, writes local files only (needs `just up`)
episode-evidence *args:
    cd pipelines/src && uv run python -m scoring.episode_evidence {{args}}

# Write the catalogue of replay scenarios, scenarios/bank.toml, from the labels (needs `just up`)
scenarios:
    cd pipelines/src && uv run python -m scoring.build_catalogue

# Run service-anomaly-detector with the environment; its JSON log also goes to ~/.local/state/shelkyr/logs/.
# Stop it with Ctrl-C, or `kill <pid>` (the pid of `just` or the one its "starting" line logs): both stop it gracefully.
detector:
    mkdir -p "$HOME/.local/state/shelkyr/logs"
    cd service-anomaly-detector && cargo build --release
    # exec: the binary replaces the recipe's shell, so a signal to `just` reaches it; behind a
    # pipe it would not. tee -i ignores Ctrl-C and drains the last lines once the binary exits.
    exec service-anomaly-detector/target/release/service-anomaly-detector > >(tee -ia "$HOME/.local/state/shelkyr/logs/service-anomaly-detector.log") 2>&1

# Python integration tests: need `just up` first. A selection: `just test-integration tests/integration/test_steps_fit_series_spread.py`
test-integration *args="tests/integration":
    cd pipelines && uv run pytest -q {{args}}

# Format check, ruff, pyrefly and the two project lints
lint:
    cd pipelines && uv run ruff format --check .
    cd pipelines && uv run ruff check .
    cd pipelines && uv run pyrefly check
    cd pipelines && uv run python src/devtools/secret_hygiene_lint.py
    cd pipelines && uv run python src/devtools/dataset_io_lint.py

# Tests of every Rust crate (a database-backed suite needs the bootstrapped test database), then the committed sqlx query cache checked against the stack's schema (needs `just up`)
test-rust:
    {{rust_manifests}} | xargs -r scripts/cargo-each.sh "test"
    @# The crate's .cargo/config.toml forces sqlx offline and onto the test cluster; the check
    @# lifts both for this one command and gives it the stack's URL on the command, never exported.
    cd service-anomaly-detector && DATABASE_URL="$SHELKYR_DATABASE_URL" cargo sqlx prepare --check -- --all-targets --config env.SQLX_OFFLINE.force=false --config env.DATABASE_URL.force=false

# Regenerate service-anomaly-detector/.sqlx after a query or a migration changes (needs `just up`, migrations applied); commit the result
sqlx-prepare:
    cd service-anomaly-detector && DATABASE_URL="$SHELKYR_DATABASE_URL" cargo sqlx prepare -- --all-targets --config env.SQLX_OFFLINE.force=false --config env.DATABASE_URL.force=false

# fmt and clippy (warnings denied) on every Rust crate
lint-rust:
    {{rust_manifests}} | xargs -r scripts/cargo-each.sh "fmt --check;clippy --all-targets -- -D warnings"

# Mutation report on the lines changed since BASE (default: uncommitted work); exits 0 whatever survived
mutate base="HEAD":
    scripts/mutate-diff.sh {{base}}

# Test of the mutation script itself, on a throwaway Rust crate (needs cargo-mutants)
test-mutate:
    scripts/test-mutate-diff.sh

# Everything pre-commit checks, on the staged files
check:
    pre-commit run

# Start the local stack: `just up`, `just up connect`, `just up monitoring`
up profile="":
    {{compose}} {{ if profile == "" { "" } else { "--profile " + profile } }} up -d --wait

# Stop the stack; containers and volumes are kept
stop:
    {{compose}} --profile '*' stop

# Start the LLM explainer's local model, on the whole GPU, and wait until it is healthy (about 2 minutes; `just logs llm` follows it). Refused when the card is already in use
llm-up:
    @running="$({{compose}} --profile llm ps -q --status running llm)"; \
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"; \
    if [[ -z "$running" ]]; then \
        if (( used > {{llm_gpu_idle_mib}} )); then echo "llm-up: the GPU is in use ($used MiB, idle is under {{llm_gpu_idle_mib}}): free it first, see nvidia-smi" >&2; exit 1; fi; \
        echo "llm-up: loading the model, about 2 minutes; progress: just logs llm"; \
    fi
    {{compose}} --profile llm up -d --wait --wait-timeout 600 llm

# Stop the local model and free the GPU; the rest of the stack is untouched
llm-down:
    {{compose}} --profile llm stop llm

# Service status and health
ps:
    {{compose}} --profile '*' ps

# Follow the logs of one service
logs service:
    {{compose}} logs -f --tail 100 {{service}}

# Check the running stack: every login, a refused wrong login, isolation (needs `just up`)
smoke:
    scripts/smoke-stack.sh

# Validate the compose file (all profiles) and run the compose lint
compose-check:
    scripts/compose-check.sh

# Schema migrations: `just migrate status | up | down 1 | create <name>`
migrate *args:
    infra-local/migrate.sh {{args}}

# psql on the stack's Postgres, as its admin over the container's socket (no password): `just psql`, `just psql -c '\d+ detection'`, a host file `just psql -f - < q.sql`. Schema changes go through `just migrate`, never here
[positional-arguments]
psql *args:
    @# -T unless stdin and stdout are both a terminal: a TTY adds \r to the output of a script or
    @# an agent. "$@" passes each argument whole, spaces and quotes included, to psql. Quiet (@):
    @# the output is read by scripts and agents.
    @{{compose}} exec $([ -t 0 ] && [ -t 1 ] || echo -T) postgres sh -c 'exec psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" "$@"' psql "$@"
