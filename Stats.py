import csv, statistics as stats

path = r'C:\Users\Danial\AppData\LocalLow\DefaultCompany\Hand Tracking Receiver\log_20251024_133825.csv'

trials = {}
with open(path, newline='') as f:
    r = csv.DictReader(f)
    for row in r:
        tid = row['trial_id']
        evt = row['event']
        ts  = int(row['ts_unity_ms'])
        if evt == 'trial_start':
            trials[tid] = {'target': row['target_label'], 'start': ts, 'preds': [], 'action': None, 'latency_net': []}
        elif evt == 'pred' and tid in trials:
            trials[tid]['preds'].append((ts, row['pred_label'], float(row['conf'])))
        elif evt == 'action' and tid in trials:
            trials[tid]['action'] = {'ts': ts, 'label': row['pred_label'], 'conf': float(row['conf'])}

# metrics
ttas = []   # time-to-activate
accs = []   # correct action?
for tid, t in trials.items():
    if t['action']:
        tta = t['action']['ts'] - t['start']
        ttas.append(tta)
        accs.append(1 if t['action']['label'] == t['target'] else 0)

print("Trials:", len(trials))
print("Accuracy:", f"{sum(accs)}/{len(accs)} = {100*sum(accs)/max(1,len(accs)):.1f}%")
if ttas:
    print("Time-to-activate (ms):",
          f"median={int(stats.median(ttas))}")
