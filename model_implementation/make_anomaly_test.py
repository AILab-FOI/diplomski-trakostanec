#!/usr/bin/env python3
"""
Builds mixed NDJSON test files to demonstrate Mahalanobis anomaly detection.

Scenarios:
  test_6v_imbalance_mix.ndjson -- clean 6V, then fan imbalance burst, then 6V recovery
  test_6v_movement_mix.ndjson  -- clean 6V, then movement burst, then 6V recovery
"""

import json
import pathlib

ROOT = pathlib.Path(__file__).parent.parent / 'training_data'
OUT  = pathlib.Path(__file__).parent

def load(fname):
    with open(ROOT / fname) as fh:
        return [json.loads(line) for line in fh]

def write(path, records):
    with open(path, 'w') as fh:
        for r in records:
            fh.write(json.dumps(r) + '\n')
    print(f'Wrote {len(records):>4} records -> {path}')

v6        = load('6v_home_data.json')
imbalance = load('imbalance_fan_data.json')
movement  = load('movement_data.json')

# 30 clean 6V (window fills + baseline stabilizes) -> 20 anomaly -> 30 6V recovery
write(OUT / 'test_6v_imbalance_mix.ndjson', v6[:30] + imbalance[:20] + v6[30:60])
write(OUT / 'test_6v_movement_mix.ndjson',  v6[:30] + movement[:20]  + v6[30:60])

print()
print('Test with:')
print('  .venv/bin/python model_implementation/interface.py \\')
print('    --replay model_implementation/test_6v_imbalance_mix.ndjson \\')
print('    --expected-voltage 6v --samples 999')
print('  .venv/bin/python model_implementation/interface.py \\')
print('    --replay model_implementation/test_6v_movement_mix.ndjson \\')
print('    --expected-voltage 6v --samples 999')
