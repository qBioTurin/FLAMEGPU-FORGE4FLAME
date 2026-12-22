#!/bin/bash

# Let Shiny reject outdated simulator images before they change results.
if [ "${1:-}" = "--f4f-sensitivity-api-version" ]; then
  echo "1"
  exit 0
fi

set -e

: '
  FLAMEGPU2 Agent-Based Model

  abm_sensitivity.sh

  Generate the configuration file, build and run the sensitivity analysis for ABM.


  Inputs:
      -expdir or --experiment_dir:  directory with the scenario to simulate
      -ob     or --only_build:      build the model without execute it
      -g      or --debug:           execute the simulation with debug
      -c      or --clean:           clean files and directories
      -resdir or --results_dir:     directory where results will be copied
      -subdir or --substitute_dir:  replace existing results without prompting

  Authors: Daniele Baccega, Irene Terrone, Simone Pernice'

bash drivers_check.sh
exec 9>"/tmp/FORGE4FLAME-build-${UID}.lock"
flock 9


# Default values for input parameters
EXPERIMENT_DIR="None"
RESULTS_DIR="results"
ONLY_BUILD="OFF"
DEBUG="OFF"
CLEAN="OFF"
SUBSTITUTE_DIR="OFF"
SENSITIVITY_DIR="None"


while [[ $# -gt 0 ]]; do
  case $1 in
    -expdir|--experiment_dir)
      EXPERIMENT_DIR="$2"
      shift
      shift
      ;;
    -resdir|--results_dir)
      RESULTS_DIR="$2"
      shift
      shift
      ;;
    -ob|--only_build)
      ONLY_BUILD="$2"
      shift
      shift
      ;;
    -g|--debug)
      DEBUG="$2"
      shift
      shift
      ;;
    -c|--clean)
      CLEAN="$2"
      shift
      shift
      ;;
    -subdir|--substitute_dir)
      SUBSTITUTE_DIR="$2"
      shift
      shift
      ;;
    -h|--help)
  	  printf "./run.sh - run the ABM\n\n"
  	  printf "Arguments:\n"
      printf "        -expdir or --experiment_dir:  directory with the scenario to simulate\n"
      printf "        -ob     or --only_build:      build the model without execute it (default: OFF; possible values: ON, OFF)\n"
      printf "        -g      or --debug:           execute the simulation with debug (default: OFF; possible values: ON, OFF)\n"
      printf "        -c      or --clean:           clean old files and directories (default: OFF; possible values: ON, OFF)\n"
      printf "        -resdir or --results_dir:     directory where results will be copied\n"
      printf "        -subdir or --substitute_dir:  replace existing results without prompting (ON or OFF)\n"
      exit 1
      ;;
    -*|--*)
      echo "Unknown option $1"
      exit 1
      ;;
    *)
      POSITIONAL_ARGS+=("$1")   # Save positional arg
      shift                     # Past argument
      ;;
  esac
done

set -- "${POSITIONAL_ARGS[@]}"  # Restore positional parameters

DIR="resources/f4f/$EXPERIMENT_DIR"

# Check if the directory exists
if [[ ! "$EXPERIMENT_DIR" =~ ^[A-Za-z0-9][A-Za-z0-9._/-]*$ ||
      "$EXPERIMENT_DIR" = */ || "/$EXPERIMENT_DIR/" = *"/../"* ||
      "/$EXPERIMENT_DIR/" = *"/./"* ]] || [ ! -d "$DIR" ]; then
    echo "❌ Error: Directory $DIR does not exist."
    exit 1
fi

if [ ! -f "$DIR/scenarios.csv" ]; then
  echo "❌ Error: $DIR/scenarios.csv does not exist."
  exit 1
fi

scenarios=()
declare -A seen_scenarios
while IFS=, read -r col1 _ || [[ -n "$col1" ]]; do
  file="${col1//\"/}"
  scenario="${file%.json}"
  if [[ "$file" != *.json || ! "$scenario" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
     [ ! -f "$DIR/$scenario/$file" ]; then
    echo "❌ Error: Invalid or missing sensitivity scenario: $file"
    exit 1
  fi
  if [ "${seen_scenarios[$scenario]+present}" ]; then
    echo "❌ Error: Duplicate sensitivity scenario: $file"
    exit 1
  fi
  seen_scenarios["$scenario"]=1
  scenarios+=("$scenario")
done < <(tail -n +2 "$DIR/scenarios.csv")

if [ "${#scenarios[@]}" -eq 0 ]; then
  echo "❌ Error: The sensitivity batch contains no scenarios."
  exit 1
fi

confirm_replace() {
  if [ "$SUBSTITUTE_DIR" = "ON" ]; then return 0; fi
  read -r -p "The directory '$1' already exists. Do you want to replace it? (y/n): " response </dev/tty
  [ "$response" = "y" ]
}

batch_results="results/$EXPERIMENT_DIR"
if [ -L "$batch_results" ] || { [ -e "$batch_results" ] && [ ! -d "$batch_results" ]; }; then
  echo "❌ Error: Cannot replace non-directory or symbolic link $batch_results."
  exit 1
fi
source_path=$(realpath -m "$DIR")
batch_path=$(realpath -m "$batch_results")
case "$source_path/" in
  "$batch_path/"*) echo "❌ Error: Results overlap the scenarios."; exit 1 ;;
esac
case "$batch_path/" in
  "$source_path/"*) echo "❌ Error: Results overlap the scenarios."; exit 1 ;;
esac
if [ -e "$batch_results" ]; then
  if ! confirm_replace "$batch_results"; then
    echo "Operation canceled. The existing directory was not replaced."
    exit 1
  fi
  rm -rf -- "$batch_results"
fi
mkdir -p "$batch_results"

if [ ! -d flamegpu2 ];
then
  python3 -m venv flamegpu2
  source flamegpu2/bin/activate
  pip install -r flamegpu2-python.txt
else
  source flamegpu2/bin/activate
fi

if [ $CLEAN == "ON" ];
then
  bash clean.sh
fi

for SENSITIVITY_DIR in "${scenarios[@]}"; do
    echo "Running sensitivity scenario: $EXPERIMENT_DIR/$SENSITIVITY_DIR"
    # Generate the configuration file to give in input to the ABM model
    if ! WHOLE_OUTPUT="$(bash -e generate_configuration.sh -e ON -expdir "$EXPERIMENT_DIR/$SENSITIVITY_DIR" 2>&1)"; then
        echo "Error generating configuration: $WHOLE_OUTPUT"
        exit 1
    fi
    if [[ ! "$WHOLE_OUTPUT" =~ ^[0-9]+[[:space:]]+[0-9]+[[:space:]]*$ ]]; then
        echo "Error: Expected seed and parallel-run count. Output: $WHOLE_OUTPUT"
        exit 1
    fi
    read -r SEED PARALLEL_RUN <<< "$WHOLE_OUTPUT"
    echo "$SEED" > "$batch_results/$SENSITIVITY_DIR/seed.txt"
    bash -e build.sh -cps OFF -g "$DEBUG" -v OFF

    if [ "$ONLY_BUILD" = "OFF" ];
      then
      # Run the model
      bash -e run.sh -expdir "$EXPERIMENT_DIR/$SENSITIVITY_DIR" -prun "$PARALLEL_RUN" -v OFF -e ON
    fi
done

if [ -f /.dockerenv ]; then
  destination="flamegpu2_results/results"
elif [ "$RESULTS_DIR" != "results" ]; then
  destination="$RESULTS_DIR/results"
else
  destination=""
fi

if [ -n "$destination" ]; then
  target="$destination/$EXPERIMENT_DIR"
  source_path=$(realpath -m "$DIR")
  target_path=$(realpath -m "$target")
  case "$source_path/" in
    "$target_path/"*) echo "❌ Error: Results destination overlaps the scenarios."; exit 1 ;;
  esac
  case "$target_path/" in
    "$source_path/"*) echo "❌ Error: Results destination overlaps the scenarios."; exit 1 ;;
  esac
  if [ "$target_path" != "$(realpath -m "$batch_results")" ]; then
    if [ -L "$target" ] || { [ -e "$target" ] && [ ! -d "$target" ]; }; then
      echo "❌ Error: Cannot replace non-directory or symbolic link $target."
      exit 1
    fi
    if [ -e "$target" ]; then
      if ! confirm_replace "$target"; then
        echo "Operation canceled. The existing directory was not replaced."
        exit 1
      fi
      rm -rf -- "$target"
    fi
    mkdir -p "$(dirname "$target")"
    cp -R "$batch_results" "$target"
    chmod -R 777 "$target"
  fi
fi

deactivate
