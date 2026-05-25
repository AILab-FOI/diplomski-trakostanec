#!/usr/bin/env python3
"""
Builds an NDJSON test file that mixes 6V baseline with all three anomaly
types in distinct contiguous segments. The spike segment is extended so
that after the first SPIKE clears the buffer, enough records remain to
refill and trigger additional spike detections.

Segment layout (1-indexed record numbers):

  Records   1-18  : Clean 6V baseline      (18 records)
  Records  19-35  : Fan imbalance burst    (17 records)
  Records  36-53  : Clean 6V recovery      (18 records)
  Records  54-70  : Movement burst         (17 records)
  Records  71-83  : Clean 6V recovery      (13 records)
  Records  84-123 : Voltage spike burst    (40 records)
  Records 124-140 : Clean 6V final recovery (17 records)
                                           --------
                                   Total :  140 records
"""

import json
import pathlib

ROOT = pathlib.Path(__file__).parent.parent / 'training_data'
OUT  = pathlib.Path(__file__).parent / 'test_6v_all_anomalies.ndjson'

def load(fname):
    with open(ROOT / fname) as fh:
        return [json.loads(line) for line in fh]

v6        = load('6v_home_data.json')
imbalance = load('imbalance_fan_data.json')
movement  = load('movement_data.json')
spikes    = load('voltage_spikes_data.json')

segments = [
    ('6V baseline',        v6[0:18]),       # records 1-18
    ('imbalance burst',    imbalance[0:17]),# records 19-35
    ('6V recovery',        v6[18:36]),      # records 36-53
    ('movement burst',     movement[0:17]), # records 54-70
    ('6V recovery',        v6[36:49]),      # records 71-83
    ('spike burst',        spikes[0:40]),   # records 84-123
    ('6V final recovery',  v6[49:66]),      # records 124-140
]

all_records = []
running = 1
print(f'{"records":>9}  {"count":>5}  segment')
print('-' * 45)
for label, recs in segments:
    start = running
    end   = running + len(recs) - 1
    print(f'{start:>4}-{end:<4}  {len(recs):>5}  {label}')
    all_records.extend(recs)
    running = end + 1

with open(OUT, 'w') as fh:
    for r in all_records:
        fh.write(json.dumps(r) + '\n')

print(f'\nTotal: {len(all_records)} records -> {OUT}')
print('\nRun with:')
print('  .venv/bin/python model_implementation/interface.py \\')
print(f'    --replay {OUT} \\')
print('    --expected-voltage 6v --samples 999')
