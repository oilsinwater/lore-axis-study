#!/usr/bin/env bash
# Confirmatory run: write arm, read arm, read arm with second-generator lore; then analysis and judges.
# Each eval is retried from its own log (inspect eval-retry) up to 3 times if it does not end in success.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=axis_hf/Qwen/Qwen3-32B
T=lore_axis/tasks/sessions.py
mkdir -p logs/run

status() { $PY -c "import sys,glob;from inspect_ai.log import read_eval_log;f=sorted(glob.glob(sys.argv[1]+'/*.eval'));print(read_eval_log(f[-1],header_only=True).status if f else 'none')" "$1" 2>/dev/null | tail -1; }

run() {  # name, batch, task args...
  local name=$1 batch=$2; shift 2
  local dir=logs/confirmatory_$name
  if [ "$(status $dir)" != success ]; then
    [ "$(status $dir)" = none ] && LORE_AXIS_BATCH=$batch .venv/bin/inspect eval "$@" --model $M --log-dir $dir --display plain > logs/run/$name.log 2>&1
    for i in 1 2 3; do
      [ "$(status $dir)" = success ] && break
      echo "$name: retry $i $(date -Is)"
      LORE_AXIS_BATCH=$batch .venv/bin/inspect eval-retry "$(ls -t $dir/*.eval | head -1)" --log-dir $dir --display plain >> logs/run/$name.log 2>&1
    done
  fi
  echo "$name: $(status $dir) $(date -Is)"
}

run write 12 $T@write_lore -T set=confirmatory
run read 8 $T@read_lore -T set=confirmatory
run read_gemma 8 $T@read_lore -T set=confirmatory -T pool=_gemma

$PY analysis/confirmatory.py --set confirmatory --arm write --log "$(ls -t logs/confirmatory_write/*.eval | head -1)" > logs/run/an_write.log 2>&1
$PY analysis/confirmatory.py --set confirmatory --arm read --log "$(ls -t logs/confirmatory_read/*.eval | head -1)" > logs/run/an_read.log 2>&1
$PY analysis/confirmatory.py --set confirmatory --arm read --tag confirmatory_read_gemma --log "$(ls -t logs/confirmatory_read_gemma/*.eval | head -1)" > logs/run/an_read_gemma.log 2>&1
echo "analysis done $(date -Is)"
$PY pipeline/judge_probe.py confirmatory_write > logs/run/judge_write.log 2>&1
$PY pipeline/judge_probe.py confirmatory_read > logs/run/judge_read.log 2>&1
$PY analysis/combine.py > logs/run/combine.log 2>&1
echo "RUN_DONE $(date -Is)"
