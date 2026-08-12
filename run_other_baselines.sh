#!/bin/bash

export WANDB_MODE=disabled

MODELS=(
  brainnetcnn
  transformer
  fbnetgen
  brainhgt
)

DATASETS=(
  ABIDE
  ADHD
  ADNI
)

SEEDS=(
  0
  1
  2
  3
  4
)

LOG_ROOT=logs_other_baselines
FAILED_LOG=${LOG_ROOT}/failed_runs.txt

mkdir -p ${LOG_ROOT}
> ${FAILED_LOG}

for model in "${MODELS[@]}"
do
  for dataset in "${DATASETS[@]}"
  do
    mkdir -p ${LOG_ROOT}/${model}/${dataset}

    for seed in "${SEEDS[@]}"
    do
      log_file=${LOG_ROOT}/${model}/${dataset}/${model}_${dataset}_seed${seed}.log

      echo "=================================================="
      echo "Running model=${model}, dataset=${dataset}, seed=${seed}"
      echo "Log file: ${log_file}"
      echo "=================================================="

      if grep -q "Best Epoch" "${log_file}" 2>/dev/null; then
        echo "Skip finished run: ${model} ${dataset} seed=${seed}"
        continue
      fi

      python -m alter model=${model} dataset=${dataset} seed=${seed} \
        2>&1 | tee "${log_file}"

      if ! grep -q "Best Epoch" "${log_file}" 2>/dev/null; then
        echo "${model} ${dataset} seed=${seed}" >> ${FAILED_LOG}
        echo "FAILED: ${model} ${dataset} seed=${seed}"
      fi
    done
  done
done

echo "All runs finished."
echo "Failed runs are listed in ${FAILED_LOG}"
