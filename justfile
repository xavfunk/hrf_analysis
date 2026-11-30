# HRF analysis — run `just` to list recipes.
# Examples:
#   just run masks --sub 19
#   just run fir --sub 19 --ses 01 --set confounds.orthogonalize=fir_design
#   just submit glmsingle --sub 19 20
#   just pipeline                 # all steps for all sessions, chained with afterok
#   just pipeline --dry-run

set positional-arguments

default:
    @just --list

# create / update the pixi environment
install:
    pixi install

# list discovered subject/session pairs
sessions *args:
    pixi run python -m hrf_analysis list "$@"

# run one step locally: masks | confounds | fir | glmsingle | summarize
run step *args:
    pixi run python -m hrf_analysis "$@"

# submit one step as a SLURM array
submit step *args:
    pixi run python -m hrf_analysis submit "$@"

# submit the full chain (masks -> confounds -> fir, masks -> glmsingle, -> summarize)
pipeline *args:
    pixi run python -m hrf_analysis submit pipeline "$@"

# synthetic-data tests
test *args:
    pixi run pytest -q "$@"

# tail the newest log of a step
log step:
    @tail -n 50 "$(ls -t $(pixi run -q python -c 'from hrf_analysis.config import load_settings; print(load_settings()["paths"]["logs"])')/{{step}}/*.out | head -1)"
