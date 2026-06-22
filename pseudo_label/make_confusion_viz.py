#!/usr/bin/env python3
"""Create confusion visualization: misclassified sample vs correct samples from true/predicted class."""
import numpy as np, os, csv, base64, io
from PIL import Image

# Load systematic errors
errors = []
with open('counterexamples/systematic_errors.csv', 'r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        errors.append(row)

# Load OOF data
r0_dir = 'oof_local/round0_base'
r1_dir = 'oof_local/round1'
raw_dir = 'F:/ML_2_final/datasets/raw'

r0_files = sorted([f for f in os.listdir(r0_dir) if f.endswith('.npz') and 'ensemble' not in f])
r1_files = sorted([f for f in os.listdir(r1_dir) if f.endswith('.npz')])

all_oof_preds = []
all_filenames = None
all_labels = None

for d_dir, d_files in [(r0_dir, r0_files), (r1_dir, r1_files)]:
    for f in d_files:
        d = np.load(os.path.join(d_dir, f), allow_pickle=True)
        all_oof_preds.append(d['oof_probs'].argmax(axis=1))
        if all_filenames is None:
            all_filenames = d['filenames']
            all_labels = d['labels']

all_oof_preds = np.array(all_oof_preds)  # (29, 250)
majority_preds = np.array([np.bincount(all_oof_preds[:, i], minlength=5).argmax() for i in range(250)])

# Correctly classified per class
correct_by_class = {}
for c in range(5):
    correct_by_class[c] = []
    for i in range(250):
        if all_labels[i] == c and majority_preds[i] == c:
            correct_by_class[c].append(i)

print(f"Correctly classified per class: {[len(v) for v in correct_by_class.values()]}")

# Group systematic errors by confusion type (agree >= 15 for more coverage)
confusion_groups = {}
for err in errors:
    if int(err['agree_count']) < 15:
        continue
    true_c = int(err['true_label'])
    pred_c = int(err['wrong_pred'])
    key = f"C{true_c}->C{pred_c}"
    if key not in confusion_groups:
        confusion_groups[key] = []
    confusion_groups[key].append(err)

print(f"Confusion groups (agree>=15):")
for k, v in sorted(confusion_groups.items(), key=lambda x: -len(x[1])):
    print(f"  {k}: {len(v)} samples")

THUMB = 128

def img_to_b64(path):
    img = Image.open(path).convert('RGB').resize((THUMB, THUMB), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode()

# Build HTML
html = []
html.append("""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Counterexample Visualization</title>
<style>
body{font-family:'Segoe UI',Arial,sans-serif;background:#f5f5f5;padding:20px}
h1{color:#333;border-bottom:2px solid #4CAF50;padding-bottom:10px}
h2{color:#555;margin-top:30px}
.card{background:#fff;border-radius:8px;padding:15px;margin:15px 0;box-shadow:0 2px 4px rgba(0,0,0,.1)}
.row{display:flex;align-items:center;margin:6px 0}
.row .lbl{min-width:130px;font-weight:700;font-size:14px}
.row img{width:128px;height:128px;margin:2px;border-radius:4px;object-fit:cover}
.true-row .lbl{color:#2196F3} .true-row img{border:2px solid #2196F3}
.pred-row .lbl{color:#f44336} .pred-row img{border:2px solid #f44336}
.err-img{border:3px solid #FF9800 !important}
.meta{color:#777;font-size:12px;margin:4px 0}
.legend{background:#e8f5e9;padding:10px;border-radius:5px;margin:10px 0;font-size:14px}
table{border-collapse:collapse;margin:10px 0;font-size:13px}
th,td{border:1px solid #ddd;padding:5px 8px;text-align:center}
th{background:#4CAF50;color:#fff}
.r0{background:#e3f2fd} .r1{background:#fff3e0}
</style></head><body>
<h1>Systematic Confusion: Counterexample Visualization</h1>
<div class="legend">
<p><b style="color:#FF9800">Orange border</b> = Misclassified sample (true=X, predicted=Y)</p>
<p><b style="color:#2196F3">Blue border</b> = Correctly classified samples from the TRUE class</p>
<p><b style="color:#f44336">Red border</b> = Typical samples from the CONFUSED (predicted) class</p>
</div>""")

# Summary table
html.append("<h2>Confusion Summary (agree&ge;15)</h2><table>")
html.append("<tr><th>Confusion</th><th>Count</th><th>Indices</th></tr>")
for k, v in sorted(confusion_groups.items(), key=lambda x: -len(x[1])):
    idxs = ', '.join([e['sample_idx'] for e in v])
    html.append(f"<tr><td><b>{k}</b></td><td>{len(v)}</td><td>{idxs}</td></tr>")
html.append("</table>")

# Visualization per confusion group
for conf_key, conf_errors in sorted(confusion_groups.items(), key=lambda x: -len(x[1])):
    true_c = int(conf_errors[0]['true_label'])
    pred_c = int(conf_errors[0]['wrong_pred'])
    tn = f"Class_{true_c}"
    pn = f"Class_{pred_c}"

    html.append(f'<h2>{tn} &rarr; {pn} ({len(conf_errors)} samples)</h2>')

    correct_true = correct_by_class.get(true_c, [])[:3]
    correct_pred = correct_by_class.get(pred_c, [])[:4]

    for err in conf_errors:
        idx = int(err['sample_idx'])
        fname = err['filename']
        agree = err['agree_count']
        conf_val = float(err['mean_wrong_conf'])

        html.append(f'<div class="card">')
        html.append(f'<div class="meta">idx={idx}, {fname}, agree={agree}/29, wrong_conf={conf_val:.3f}</div>')

        # Row 1: true class (error sample + 3 correct)
        html.append(f'<div class="row true-row"><div class="lbl">True={tn}</div>')
        img_path = os.path.join(raw_dir, tn, fname)
        if os.path.exists(img_path):
            b64 = img_to_b64(img_path)
            html.append(f'<img src="data:image/png;base64,{b64}" class="err-img" title="MISCLASSIFIED {fname}">')
        for ci in correct_true:
            cf = all_filenames[ci]
            cp = os.path.join(raw_dir, tn, cf)
            if os.path.exists(cp):
                b64 = img_to_b64(cp)
                html.append(f'<img src="data:image/png;base64,{b64}" title="Correct {tn}: {cf}">')
        html.append('</div>')

        # Row 2: predicted (confused) class
        html.append(f'<div class="row pred-row"><div class="lbl">As={pn}</div>')
        for ci in correct_pred:
            cf = all_filenames[ci]
            cp = os.path.join(raw_dir, pn, cf)
            if os.path.exists(cp):
                b64 = img_to_b64(cp)
                html.append(f'<img src="data:image/png;base64,{b64}" title="Typical {pn}: {cf}">')
        html.append('</div>')
        html.append('</div>')

# Class proportion tables
html.append('<h2>Test Set Predicted Class Distribution</h2>')
for d_dir, d_files, rn, cls in [(r0_dir, r0_files, 'R0', 'r0'), (r1_dir, r1_files, 'R1', 'r1')]:
    html.append(f'<h3>Round {rn[-1]}</h3><table class="{cls}">')
    html.append('<tr><th>Model</th><th>C0%</th><th>C1%</th><th>C2%</th><th>C3%</th><th>C4%</th></tr>')
    for f in sorted(d_files):
        d = np.load(os.path.join(d_dir, f), allow_pickle=True)
        tp = d['test_probs'].argmax(axis=1)
        cts = np.bincount(tp, minlength=5)
        pcts = cts / len(tp) * 100
        nm = f.replace('finetune_','').replace('.npz','')
        html.append(f'<tr><td>{nm}</td>{"".join(f"<td>{p:.1f}%</td>" for p in pcts)}</tr>')
    html.append('</table>')

html.append('<p><b>Train true dist:</b> C0=20% C1=20% C2=20% C3=20% C4=20% (50 each)</p>')
html.append('<p><b>Key finding:</b> All models overpredict C0 (40-52%) and underpredict C1 (4-9%) on test. This is the known class imbalance.</p>')
html.append('</body></html>')

out_path = 'counterexamples/confusion_visualization.html'
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(html))

print(f"\nSaved: {out_path}")
print(f"Groups: {len(confusion_groups)}, Samples: {sum(len(v) for v in confusion_groups.values())}")
