#!/usr/bin/env bash
PY=.venv/Scripts/python.exe
for cfg in "2784,12,87,3,9:L12" "2464,16,77,4,12:L16"; do
  shape=${cfg%%:*}; tag=${cfg##*:}
  rm -rf checkpoints/bcd_memory_scratch
  $PY scripts/profile_bcd_memory.py --grad-accum 8 --blocks 8 --steps-per-block 3 --data-dir data_cache \
     --shape "$shape" --out results/bcd_memory/shape_${tag}_ga8.jsonl > results/bcd_memory/shape_${tag}_ga8.log 2>&1
  echo "$tag exit=$?" >> results/bcd_memory/shape_check.log
done
echo DONE >> results/bcd_memory/shape_check.log
