"""
R0-R4 Full Model Audit
- All models per architecture, per round, per seed
- OOF macro-F1, per-class F1/P/R
- Test prediction class distribution
- BBSE@π adjusted distribution
- 5×5 Confusion Matrix (OOF)
"""
import numpy as np
import os
import sys
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

oof_dir = "artifacts/outputs/oof"
pi = np.array([0.40, 0.09, 0.15, 0.19, 0.18])
CLASS_NAMES = ["C0", "C1", "C2", "C3", "C4"]
N_TEST = 61881  # expected

def bbse_adjust(oof_probs, labels, test_probs, pi_target, reg=1e-3):
    n_classes = oof_probs.shape[1]
    preds_oof = oof_probs.argmax(axis=1)
    C = np.zeros((n_classes, n_classes))
    for i in range(len(labels)):
        C[preds_oof[i], labels[i]] += 1
    C += reg
    for j in range(n_classes):
        C[:, j] /= C[:, j].sum()
    preds_test = test_probs.argmax(axis=1)
    p_hat = np.bincount(preds_test, minlength=n_classes).astype(float)
    p_hat /= p_hat.sum()
    try:
        pi_hat = np.linalg.lstsq(C, p_hat, rcond=None)[0]
        pi_hat = np.clip(pi_hat, 1e-6, None)
        pi_hat /= pi_hat.sum()
    except:
        pi_hat = p_hat
    ratio = pi_target / pi_hat
    adjusted = test_probs * ratio[np.newaxis, :]
    return adjusted, pi_hat

def analyze_model(fpath, name, model_type="single"):
    d = np.load(fpath, allow_pickle=True)
    
    if 'oof_probs' not in d or 'labels' not in d or 'test_probs' not in d:
        return None
    
    oof_probs = d['oof_probs']
    labels = d['labels']
    test_probs = d['test_probs']
    
    # Validate
    if oof_probs.shape[0] == 0 or test_probs.shape[0] == 0:
        return None
    
    # Check if OOF is degenerate (all one class)
    oof_preds = oof_probs.argmax(axis=1)
    unique_oof = np.unique(oof_preds)
    
    # OOF metrics
    macro_f1 = f1_score(labels, oof_preds, average='macro')
    pc_f1 = f1_score(labels, oof_preds, average=None, zero_division=0)
    pc_prec = precision_score(labels, oof_preds, average=None, zero_division=0)
    pc_recall = recall_score(labels, oof_preds, average=None, zero_division=0)
    
    # Confusion matrix (OOF)
    cm = confusion_matrix(labels, oof_preds, labels=[0,1,2,3,4])
    
    # Test distribution
    test_preds = test_probs.argmax(axis=1)
    test_counts = np.bincount(test_preds, minlength=5)
    test_marginal = test_counts / test_counts.sum()
    
    # BBSE@π
    oof_degenerate = len(unique_oof) <= 2
    if not oof_degenerate:
        adj_probs, pi_hat = bbse_adjust(oof_probs, labels, test_probs, pi)
        adj_preds = adj_probs.argmax(axis=1)
        adj_counts = np.bincount(adj_preds, minlength=5)
        adj_marginal = adj_counts / adj_counts.sum()
    else:
        adj_probs = test_probs
        adj_counts = test_counts
        adj_marginal = test_marginal
        pi_hat = np.array([np.nan]*5)
    
    # Confidence
    avg_conf = test_probs.max(axis=1).mean()
    
    return {
        'name': name,
        'type': model_type,
        'oof_valid': not oof_degenerate,
        'macro_f1': macro_f1,
        'pc_f1': pc_f1,
        'pc_prec': pc_prec,
        'pc_recall': pc_recall,
        'cm': cm,
        'test_counts': test_counts,
        'test_marginal': test_marginal,
        'adj_counts': adj_counts,
        'adj_marginal': adj_marginal,
        'pi_hat': pi_hat,
        'avg_conf': avg_conf,
        'n_test': len(test_preds),
        'n_oof': len(labels),
    }

# ===== Collect all valid model files =====
all_files = {}
for f in sorted(os.listdir(oof_dir)):
    if not f.endswith('.npz'):
        continue
    fpath = os.path.join(oof_dir, f)
    size_mb = os.path.getsize(fpath) / 1024 / 1024
    if size_mb < 0.1:  # skip empty/partial
        continue
    all_files[f] = fpath

# Parse model identity from filename
# Patterns:
#   finetune_{arch}_{seed}_r{round}.npz → single seed+round
#   finetune_FOLD_{arch}.npz → 5-fold CV
#   finetune_FINAL_{arch}.npz → train-all
#   frozen_{arch}.npz → frozen baseline
#   ensemble_round0.npz → ensemble

def parse_name(fname):
    base = fname.replace('.npz', '')
    if base.startswith('finetune_FOLD_'):
        arch = base.replace('finetune_FOLD_', '')
        return ('FOLD', arch, None, None)
    elif base.startswith('finetune_FINAL_'):
        arch = base.replace('finetune_FINAL_', '')
        return ('FINAL', arch, None, None)
    elif base.startswith('frozen_'):
        arch = base.replace('frozen_', '')
        return ('frozen', arch, None, None)
    elif base == 'ensemble_round0':
        return ('ensemble', 'all', None, 'r0')
    elif base.startswith('finetune_'):
        rest = base.replace('finetune_', '')
        # Parse: {arch}_{seed}_r{round}
        parts = rest.rsplit('_r', 1)
        if len(parts) == 2:
            arch_seed = parts[0]
            round_num = 'r' + parts[1]
            # Split arch and seed
            # seed is s0, s1, s2
            seed_idx = arch_seed.rfind('_s')
            if seed_idx > 0:
                arch = arch_seed[:seed_idx]
                seed = arch_seed[seed_idx+1:]
                return ('single', arch, seed, round_num)
            else:
                return ('single', arch_seed, None, round_num)
    return ('unknown', base, None, None)

# ===== Run analysis =====
results = {}
for fname, fpath in all_files.items():
    parsed = parse_name(fname)
    model_type, arch, seed, round_str = parsed
    res = analyze_model(fpath, fname, model_type)
    if res is not None:
        res['arch'] = arch
        res['seed'] = seed
        res['round'] = round_str
        results[fname] = res

# ===== Group by architecture =====
arch_groups = {}
for fname, res in results.items():
    arch = res['arch']
    if arch not in arch_groups:
        arch_groups[arch] = []
    arch_groups[arch].append(res)

# ===== Print Results =====

# --- Part 1: Per-architecture detailed tables ---
for arch in ['vitb_f2l4', 'vitb_f4l6', 'vits_f2l4', 'biomedclip', 'musk', 'uni', 'qwen3vl']:
    if arch not in arch_groups:
        continue
    
    models = sorted(arch_groups[arch], key=lambda x: (
        {'frozen': -1, 'single': 0, 'FOLD': 1, 'FINAL': 2, 'ensemble': 3}.get(x['type'], 0),
        x['round'] or '',
        x['seed'] or ''
    ))
    
    print("\n" + "=" * 120)
    print(f"架构: {arch} ({len(models)} 个模型)")
    print("=" * 120)
    
    # 1a. Summary table
    print(f"\n{'模型':<35} {'类型':<7} {'Round':<6} {'Seed':<4} {'macro-F1':>9} {'C0_F1':>6} {'C1_F1':>6} {'C2_F1':>6} {'C3_F1':>6} {'C4_F1':>6} {'C2_P':>5} {'C2_R':>5} {'avg_conf':>8} {'OOF有效':>7}")
    print("-" * 150)
    
    for m in models:
        oof_tag = "✓" if m['oof_valid'] else "✗"
        round_str = m['round'] or '-'
        seed_str = m['seed'] or '-'
        print(f"{m['name']:<35} {m['type']:<7} {round_str:<6} {seed_str:<4} {m['macro_f1']:>9.4f} {m['pc_f1'][0]:>6.3f} {m['pc_f1'][1]:>6.3f} {m['pc_f1'][2]:>6.3f} {m['pc_f1'][3]:>6.3f} {m['pc_f1'][4]:>6.3f} {m['pc_prec'][2]:>5.3f} {m['pc_recall'][2]:>5.3f} {m['avg_conf']:>8.4f} {oof_tag:>7}")
    
    # 1b. Test prediction distribution
    print(f"\n{'模型':<35} {'类型':<7} {'Round':<6} | {'C0_cnt':>7} {'C1_cnt':>7} {'C2_cnt':>7} {'C3_cnt':>7} {'C4_cnt':>7} | {'C0%':>6} {'C1%':>6} {'C2%':>6} {'C3%':>6} {'C4%':>6}")
    print("-" * 150)
    print(f"{'TARGET π':<35} {'':<7} {'':<6} | {'':>7} {'':>7} {'':>7} {'':>7} {'':>7} | {0.40:>6.3f} {0.09:>6.3f} {0.15:>6.3f} {0.19:>6.3f} {0.18:>6.3f}")
    
    for m in models:
        round_str = m['round'] or '-'
        tc = m['test_counts']
        tm = m['test_marginal']
        print(f"{m['name']:<35} {m['type']:<7} {round_str:<6} | {tc[0]:>7} {tc[1]:>7} {tc[2]:>7} {tc[3]:>7} {tc[4]:>7} | {tm[0]:>6.3f} {tm[1]:>6.3f} {tm[2]:>6.3f} {tm[3]:>6.3f} {tm[4]:>6.3f}")
    
    # 1c. BBSE@π adjusted distribution
    print(f"\nBBSE@π 调整后:")
    print(f"{'模型':<35} {'类型':<7} {'Round':<6} | {'C0_cnt':>7} {'C1_cnt':>7} {'C2_cnt':>7} {'C3_cnt':>7} {'C4_cnt':>7} | {'C0%':>6} {'C1%':>6} {'C2%':>6} {'C3%':>6} {'C4%':>6}")
    print("-" * 150)
    print(f"{'TARGET π':<35} {'':<7} {'':<6} | {'':>7} {'':>7} {'':>7} {'':>7} {'':>7} | {0.40:>6.3f} {0.09:>6.3f} {0.15:>6.3f} {0.19:>6.3f} {0.18:>6.3f}")
    
    for m in models:
        round_str = m['round'] or '-'
        ac = m['adj_counts']
        am = m['adj_marginal']
        if not m['oof_valid']:
            tag = " (N/A)"
        else:
            tag = ""
        print(f"{m['name']:<35} {m['type']:<7} {round_str:<6} | {ac[0]:>7} {ac[1]:>7} {ac[2]:>7} {ac[3]:>7} {ac[4]:>7} | {am[0]:>6.3f} {am[1]:>6.3f} {am[2]:>6.3f} {am[3]:>6.3f} {am[4]:>6.3f}{tag}")
    
    # 1d. Confusion Matrices
    print(f"\n混淆矩阵 (OOF, 行=predicted, 列=true):")
    for m in models:
        if not m['oof_valid']:
            continue
        round_str = m['round'] or '-'
        seed_str = m['seed'] or '-'
        cm = m['cm']
        print(f"\n  {m['name']} (F1={m['macro_f1']:.4f}):")
        print(f"       C0_true  C1_true  C2_true  C3_true  C4_true")
        for i in range(5):
            row = f"  C{i}_pred"
            for j in range(5):
                row += f"  {cm[i,j]:>7}"
            print(row)
        
        # Row-normalized (precision perspective)
        cm_row = cm.astype(float)
        for i in range(5):
            if cm_row[i].sum() > 0:
                cm_row[i] /= cm_row[i].sum()
        print(f"  行归一化 (每预测类中,真实标签分布 = 精确率视角):")
        print(f"       C0_true  C1_true  C2_true  C3_true  C4_true")
        for i in range(5):
            row = f"  C{i}_pred"
            for j in range(5):
                row += f"  {cm_row[i,j]:>7.3f}"
            print(row)
        
        # Col-normalized (recall perspective)
        cm_col = cm.astype(float)
        for j in range(5):
            if cm_col[:,j].sum() > 0:
                cm_col[:,j] /= cm_col[:,j].sum()
        print(f"  列归一化 (每真实类中,预测分布 = 召回率视角):")
        print(f"       C0_true  C1_true  C2_true  C3_true  C4_true")
        for i in range(5):
            row = f"  C{i}_pred"
            for j in range(5):
                row += f"  {cm_col[i,j]:>7.3f}"
            print(row)

# --- Part 2: Cross-architecture summary by round ---
print("\n\n" + "=" * 120)
print("跨架构汇总: 每轮每架构最佳种子")
print("=" * 120)

for round_str in ['r0', 'r1', 'r2', 'r3']:
    print(f"\n--- Round {round_str} ---")
    print(f"{'架构':<15} {'最佳模型':<35} {'macro-F1':>9} {'C2_F1':>6} {'C2_P':>5} {'C2_R':>5} {'C2_raw%':>7} {'C2_adj%':>7} {'avg_conf':>8}")
    print("-" * 110)
    
    for arch in ['vitb_f2l4', 'vitb_f4l6', 'vits_f2l4', 'biomedclip', 'musk', 'uni', 'qwen3vl']:
        if arch not in arch_groups:
            continue
        # Find best model for this arch+round
        candidates = [m for m in arch_groups[arch] if m['round'] == round_str and m['oof_valid']]
        if not candidates:
            continue
        best = max(candidates, key=lambda x: x['macro_f1'])
        print(f"{arch:<15} {best['name']:<35} {best['macro_f1']:>9.4f} {best['pc_f1'][2]:>6.3f} {best['pc_prec'][2]:>5.3f} {best['pc_recall'][2]:>5.3f} {best['test_marginal'][2]:>7.3f} {best['adj_marginal'][2]:>7.3f} {best['avg_conf']:>8.4f}")

# --- Part 3: FOLD and FINAL comparison ---
print("\n\n" + "=" * 120)
print("FOLD (5-fold CV) vs FINAL (train-all) 对比")
print("=" * 120)

print(f"\n{'架构':<15} {'类型':<7} {'macro-F1':>9} {'C2_F1':>6} {'C2_P':>5} {'C2_R':>5} {'C2_raw%':>7} {'C2_adj%':>7} {'C0_cnt':>7} {'C2_cnt':>7} {'C4_cnt':>7}")
print("-" * 110)

for arch in ['vitb_f2l4', 'vitb_f4l6', 'vits_f2l4', 'biomedclip', 'uni', 'qwen3vl']:
    for mtype in ['FOLD', 'FINAL']:
        candidates = [m for m in arch_groups.get(arch, []) if m['type'] == mtype]
        if not candidates:
            continue
        m = candidates[0]
        print(f"{arch:<15} {mtype:<7} {m['macro_f1']:>9.4f} {m['pc_f1'][2]:>6.3f} {m['pc_prec'][2]:>5.3f} {m['pc_recall'][2]:>5.3f} {m['test_marginal'][2]:>7.3f} {m['adj_marginal'][2]:>7.3f} {m['test_counts'][0]:>7} {m['test_counts'][2]:>7} {m['test_counts'][4]:>7}")

# --- Part 4: Seed stability per architecture ---
print("\n\n" + "=" * 120)
print("种子稳定性: 同架构同轮不同种子的macro-F1/C2差异")
print("=" * 120)

for arch in ['vitb_f2l4', 'vitb_f4l6', 'vits_f2l4', 'biomedclip', 'musk', 'uni', 'qwen3vl']:
    if arch not in arch_groups:
        continue
    # Group by round
    round_groups = {}
    for m in arch_groups[arch]:
        if m['type'] != 'single' or not m['oof_valid']:
            continue
        r = m['round']
        if r not in round_groups:
            round_groups[r] = []
        round_groups[r].append(m)
    
    if not round_groups:
        continue
    
    print(f"\n  {arch}:")
    print(f"  {'Round':<6} {'种子数':>6} {'avg_F1':>8} {'std_F1':>8} {'min_F1':>8} {'max_F1':>8} {'ΔC2_F1':>8} {'avg_C2_raw%':>11} {'avg_C2_adj%':>11}")
    print("  " + "-" * 95)
    
    for r in sorted(round_groups.keys()):
        ms = round_groups[r]
        f1s = [m['macro_f1'] for m in ms]
        c2s = [m['pc_f1'][2] for m in ms]
        c2_raw = [m['test_marginal'][2] for m in ms]
        c2_adj = [m['adj_marginal'][2] for m in ms]
        print(f"  {r:<6} {len(ms):>6} {np.mean(f1s):>8.4f} {np.std(f1s):>8.4f} {np.min(f1s):>8.4f} {np.max(f1s):>8.4f} {np.max(c2s)-np.min(c2s):>8.4f} {np.mean(c2_raw):>11.3f} {np.mean(c2_adj):>11.3f}")

# --- Part 5: Round evolution per architecture (best seed) ---
print("\n\n" + "=" * 120)
print("轮次演化: 同架构跨轮F1/C2变化 (最佳种子)")
print("=" * 120)

print(f"\n{'架构':<15} {'R0_F1':>7} {'R1_F1':>7} {'R2_F1':>7} {'R3_F1':>7} {'FOLD_F1':>8} {'FINAL':>7} | {'R0_C2':>6} {'R1_C2':>6} {'R2_C2':>6} {'R3_C2':>6} {'FOLD_C2':>7} | {'R0_C2%':>7} {'R3_C2%':>7} {'FOLD_C2%':>8}")
print("-" * 160)

for arch in ['vitb_f2l4', 'vitb_f4l6', 'vits_f2l4', 'biomedclip', 'musk', 'uni', 'qwen3vl']:
    if arch not in arch_groups:
        continue
    row = f"{arch:<15}"
    f1_row = ""
    c2_row = ""
    c2pct_row = ""
    
    for r in ['r0', 'r1', 'r2', 'r3']:
        candidates = [m for m in arch_groups[arch] if m['round'] == r and m['type'] == 'single' and m['oof_valid']]
        if candidates:
            best = max(candidates, key=lambda x: x['macro_f1'])
            f1_row += f" {best['macro_f1']:>7.4f}"
            c2_row += f" {best['pc_f1'][2]:>6.3f}"
            c2pct_row += f" {best['test_marginal'][2]:>7.3f}"
        else:
            f1_row += f" {'N/A':>7}"
            c2_row += f" {'N/A':>6}"
            c2pct_row += f" {'N/A':>7}"
    
    # FOLD
    fold_candidates = [m for m in arch_groups[arch] if m['type'] == 'FOLD' and m['oof_valid']]
    if fold_candidates:
        m = fold_candidates[0]
        f1_row += f" {m['macro_f1']:>8.4f}"
        c2_row += f" {m['pc_f1'][2]:>7.3f}"
        c2pct_row += f" {m['test_marginal'][2]:>8.3f}"
    else:
        f1_row += f" {'N/A':>8}"
        c2_row += f" {'N/A':>7}"
        c2pct_row += f" {'N/A':>8}"
    
    # FINAL
    final_candidates = [m for m in arch_groups[arch] if m['type'] == 'FINAL']
    if final_candidates:
        m = final_candidates[0]
        f1_row += f" {m['avg_conf']:>7.4f}"  # use conf for FINAL (no valid F1)
    else:
        f1_row += f" {'N/A':>7}"
    
    print(row + f1_row + " |" + c2_row + " |" + c2pct_row)

# --- Part 6: C2 cross-architecture confusion patterns ---
print("\n\n" + "=" * 120)
print("C2 混淆模式汇总: 各架构FOLD模型的C2行/列混淆 (adj=BBSE@π调整)")
print("=" * 120)

for arch in ['vitb_f2l4', 'vitb_f4l6', 'vits_f2l4', 'biomedclip', 'uni']:
    fold_candidates = [m for m in arch_groups.get(arch, []) if m['type'] == 'FOLD' and m['oof_valid']]
    if not fold_candidates:
        continue
    m = fold_candidates[0]
    cm = m['cm']
    
    # C2 column (what happens to true C2)
    c2_col = cm[:, 2].astype(float)
    c2_col_pct = c2_col / c2_col.sum() * 100
    
    # C2 row (what gets predicted as C2)
    c2_row = cm[2, :].astype(float)
    c2_row_pct = c2_row / c2_row.sum() * 100 if c2_row.sum() > 0 else np.zeros(5)
    
    print(f"\n  {arch} FOLD (F1={m['macro_f1']:.4f}, C2_F1={m['pc_f1'][2]:.3f}):")
    print(f"    真实C2被误判为:  " + "  ".join([f"C{i}={c2_col_pct[i]:.1f}%" for i in range(5)]))
    print(f"    预测C2实际是:    " + "  ".join([f"C{i}={c2_row_pct[i]:.1f}%" for i in range(5)]))
    print(f"    C2→其他TOP2:    " + ", ".join([f"C{i}({c2_col_pct[i]:.1f}%)" for i in np.argsort(-c2_col_pct)[1:3]]))
    print(f"    其他→C2 TOP2:   " + ", ".join([f"C{i}({c2_row_pct[i]:.1f}%)" for i in np.argsort(-c2_row_pct)[np.arange(5)!=2][:2]]))

print("\n\n完成!")
