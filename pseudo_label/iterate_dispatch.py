#!/usr/bin/env python3
"""iterate_dispatch.py — Dispatch round-N teacher training to 5 servers via paramiko.

Usage:
    python iterate_dispatch.py --round 1
    python iterate_dispatch.py --round 2 --pseudo pseudo_round1.csv

This script:
1. Builds job scripts per server (1 backbone per server, 3 seeds serial)
2. Ships job scripts + pseudo-csv to each server via SFTP
3. Launches each server's job in a screen session via SSH
4. Monitors completion (checks OOF file count)
5. When all 15 OOFs are done, runs post-processing:
   a. Collect all OOFs to local
   b. Run mllm_05 ensemble locally (numpy)
   c. Run estimate_grade BBSE@π locally
   d. Run select_pseudo --auto locally
   e. Report results and decision

Layout (7 servers, Round 2+):
  s1: vitb_f2l4 (3 seeds)     | s2: vitb_f4l6 (3 seeds)
  s3: vits_f2l4 (3 seeds)     | s4: biomedclip (3 seeds)
  s5: musk (3 seeds, 384px)   | s6: uni (3 seeds, ViT-L/16 pathology)
  s7: qwen3vl (3 seeds, VLM visual tower fine-tune)
  Each architecture on its own server, 3 seeds serial. MUSK is slowest (384px).
  UNI is the KEY de-correlated teacher: pathology ViT-L from MahmoodLab,
  breaks C2/C3/C4 shared blind spot of DINOv2/CLIP family models.
  Qwen3-VL is the SECOND de-correlated teacher: VLM visual tower, completely
  different architecture from DINOv2/CLIP/UNI, breaks C2/C3/C4 shared blind spot.

Experiences baked in:
  - MUSK MUST use --image-size 384 (not default 224)
  - MUSK tokenizer: clip.py uses sentencepiece directly (XLMRobertaTokenizer bug in transformers>=5.9)
  - No --tta by default (5x faster; TTA on val OOF still works)
  - No --early-stop (run full 30 epochs; user explicitly demanded this)
  - pseudo-csv only goes into TRAIN folds, never val/OOF (mllm_07 enforces this)
  - BBSE@π with GIVEN prior [0.40,0.09,0.15,0.19,0.18] is the KEY metric
  - If BBSE estimated π₂≈0, use given π instead (BBSE unreliable for class 2)
  - select_pseudo --auto: measures OOF purity at each gate, skips unverifiable classes
  - Class 3 and 4 can't reach purity≥0.97 on 250 OOF → SKIPPED in round 1 (correct)
  - C2/C3/C4 are SHARED BLIND SPOT of DINOv2/CLIP family (14/14 agree ≠ correct!)
  - UNI (pathology ViT-L) is the ONLY way to break this correlated error
  - R2 pseudo-labels: C0/C1 ONLY (safe), skip C2/C3/C4 until UNI joins
"""
from __future__ import annotations
import argparse, os, sys, time, csv
import numpy as np
import paramiko

# ===== Server Config =====
SERVERS = {
    's1': ('connect.westd.seetacloud.com', 31226),
    's2': ('connect.westd.seetacloud.com', 17868),
    's3': ('connect.westd.seetacloud.com', 47038),
    's4': ('connect.westd.seetacloud.com', 49300),
    's5': ('connect.weste.seetacloud.com', 34726),
    's6': ('connect.westb.seetacloud.com', 28298),
    's7': ('connect.westd.seetacloud.com', 23377),
}
PW = 'WShFbn4HNS7E'
REMOTE_DIR = '/root/autodl-tmp/ML_2_final/fake_label'
DATA_ROOT = '/root/autodl-tmp/ML_2_final'
TST = f'{DATA_ROOT}/datasets/test_shuffled'
OOF_REMOTE = f'{DATA_ROOT}/artifacts/outputs/oof'
PY = '/root/miniconda3/bin/python'

LOCAL_OOF_DIR = os.path.join(os.path.dirname(__file__), 'oof_local')

# ===== Job Definitions per Server =====
def build_jobs(round_num: int, pseudo_csv: str | None, fast: bool = False) -> dict:
    """Build job list per server. If fast=True, skip MUSK+UNI (s5/s6 idle)."""
    pf = f'--pseudo-csv {pseudo_csv}' if pseudo_csv else ''
    r = round_num
    # Efficiency: larger training batch (32 vs default 16) + large inference batch
    BS = '--batch-size 32 --infer-batch-size 256'
    BS_LARGE = '--batch-size 16 --infer-batch-size 128'  # ViT-L models (MUSK 384px, UNI)
    BS_VLM = '--vlm-micro-bs 8 --batch-size 8 --infer-batch-size 128 --enc-lr 3e-5 --head-lr 1e-3 --vlm-chunk-size 32'  # VLM (Qwen3-VL) — optimized R3+

    jobs = {
        's1': [
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name vitb_f2l4_s0_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name vitb_f2l4_s1_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name vitb_f2l4_s2_r{r} {BS} {pf}',
        ],
        's2': [
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name vitb_f4l6_s0_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name vitb_f4l6_s1_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vitb14_reg --first-blocks 4 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name vitb_f4l6_s2_r{r} {BS} {pf}',
        ],
        's3': [
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name vits_f2l4_s0_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name vits_f2l4_s1_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder dinov2_vits14_reg --first-blocks 2 --last-blocks 4 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name vits_f2l4_s2_r{r} {BS} {pf}',
        ],
        's4': [
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name biomedclip_s0_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name biomedclip_s1_r{r} {BS} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder biomedclip --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name biomedclip_s2_r{r} {BS} {pf}',
        ],
        's5': [
            # MUSK: MUST use --image-size 384; ViT-L 1024-dim, slowest backbone
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name musk_s0_r{r} {BS_LARGE} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name musk_s1_r{r} {BS_LARGE} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder musk --first-blocks 2 --last-blocks 6 --unfreeze-embed --image-size 384 --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name musk_s2_r{r} {BS_LARGE} {pf}',
        ],
        's6': [
            # UNI: ViT-L/16 pathology foundation model (MahmoodLab) - KEY de-correlated teacher
            # Breaks C2/C3/C4 shared blind spot of DINOv2/CLIP family
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder uni --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name uni_s0_r{r} {BS_LARGE} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder uni --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name uni_s1_r{r} {BS_LARGE} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder uni --first-blocks 2 --last-blocks 6 --unfreeze-embed --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name uni_s2_r{r} {BS_LARGE} {pf}',
        ],
        's7': [
            # Qwen3-VL-8B: VLM visual tower fine-tune - SECOND de-correlated teacher
            # Completely different architecture from DINOv2/CLIP/UNI, breaks C2/C3/C4 blind spot
            # Needs VLM-specific settings: --vlm-micro-bs 2, lower LR (3e-5), smaller batch
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder qwen3_vl_8b --first-blocks 2 --last-blocks 4 --unfreeze-embed {BS_VLM} --epochs 30 --folds all --write-oof --test-dir {TST} --seed 0 --run-name qwen3vl_s0_r{r} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder qwen3_vl_8b --first-blocks 2 --last-blocks 4 --unfreeze-embed {BS_VLM} --epochs 30 --folds all --write-oof --test-dir {TST} --seed 1 --run-name qwen3vl_s1_r{r} {pf}',
            f'{PY} experiments/mllm_07_encoder_finetune.py --encoder qwen3_vl_8b --first-blocks 2 --last-blocks 4 --unfreeze-embed {BS_VLM} --epochs 30 --folds all --write-oof --test-dir {TST} --seed 2 --run-name qwen3vl_s2_r{r} {pf}',
        ],
    }

    if fast:
        # FAST mode: skip MUSK+UNI+Qwen (ViT-L/VLM slow), s5/s6/s7 idle. ~40min/round.
        jobs['s5'] = []
        jobs['s6'] = []
        jobs['s7'] = []

    return jobs


def ssh_connect(name: str):
    host, port = SERVERS[name]
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, port=port, username='root', password=PW, timeout=15)
    return ssh


def build_job_script(jobs: list[str], round_num: int, server: str) -> str:
    """Build the bash script for a server."""
    lines = [
        '#!/bin/bash',
        f'cd {REMOTE_DIR} && source ENV.sh',
        'set -e',
        f'echo "[{server}] Starting round {round_num} at $(date)"',
    ]
    for i, cmd in enumerate(jobs):
        lines.append(f'echo "[{server}] Job {i+1}/{len(jobs)} starting..."')
        lines.append(cmd)
    lines.append(f'echo "[{server}] All round {round_num} jobs done at $(date)"')
    return '\n'.join(lines) + '\n'


def dispatch(round_num: int, pseudo_csv: str | None, fast: bool = False):
    """Main dispatch function."""
    jobs = build_jobs(round_num, pseudo_csv, fast=fast)
    # Filter out servers with no jobs
    jobs = {k: v for k, v in jobs.items() if v}
    total = sum(len(v) for v in jobs.values())
    mode = 'FAST' if fast else 'FULL'
    print(f'[iterate] Round {round_num} ({mode}): {total} jobs on {len(jobs)} servers, pseudo={pseudo_csv or "none"}')

    for srv, srv_jobs in jobs.items():
        script = build_job_script(srv_jobs, round_num, srv)
        script_path = f'/tmp/iterate_r{round_num}_{srv}.sh'

        try:
            ssh = ssh_connect(srv)
            sftp = ssh.open_sftp()

            # Upload job script
            with sftp.open(script_path, 'w') as f:
                f.write(script)
            sftp.chmod(script_path, 0o755)

            # Upload pseudo csv if specified
            if pseudo_csv:
                local_csv = os.path.join(os.path.dirname(__file__), pseudo_csv)
                if os.path.exists(local_csv):
                    sftp.put(local_csv, f'{REMOTE_DIR}/{pseudo_csv}')
                    print(f'  {srv}: uploaded {pseudo_csv}')
                else:
                    print(f'  {srv}: WARNING {local_csv} not found locally!')

            sftp.close()

            # Launch in screen
            screen_name = f'r{round_num}_{srv}'
            cmd = f'screen -dmS {screen_name} bash {script_path}'
            stdin, stdout, stderr = ssh.exec_command(cmd, timeout=15)
            err = stderr.read().decode().strip()
            if err:
                print(f'  {srv}: screen error: {err}')
            else:
                print(f'  {srv}: launched {len(srv_jobs)} jobs in screen {screen_name}')

            ssh.close()
        except Exception as e:
            print(f'  {srv}: FAILED - {e}')


def check_status() -> dict:
    """Check OOF file count and running processes on each server."""
    result = {}
    for srv in SERVERS:
        try:
            ssh = ssh_connect(srv)
            # OOF count
            cmd = f'ls {OOF_REMOTE}/finetune_*.npz 2>/dev/null | wc -l'
            stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
            oof_count = int(stdout.read().decode().strip())
            # Running processes
            cmd2 = 'ps aux | grep mllm_07 | grep -v grep | wc -l'
            stdin2, stdout2, stderr2 = ssh.exec_command(cmd2, timeout=10)
            proc_count = int(stdout2.read().decode().strip())
            ssh.close()
            result[srv] = {'oof': oof_count, 'procs': proc_count, 'ok': True}
        except Exception as e:
            result[srv] = {'oof': 0, 'procs': 0, 'ok': False, 'error': str(e)}
    return result


def collect_oofs(round_num: int) -> list[str]:
    """Download all OOFs from s1 (which should have all 15) to local."""
    round_dir = os.path.join(LOCAL_OOF_DIR, f'round{round_num}')
    os.makedirs(round_dir, exist_ok=True)

    ssh = ssh_connect('s1')
    sftp = ssh.open_sftp()
    files = [f for f in sftp.listdir(OOF_REMOTE) if f.startswith('finetune_') and f.endswith('.npz')]

    downloaded = []
    for f in sorted(files):
        remote_path = f'{OOF_REMOTE}/{f}'
        local_path = os.path.join(round_dir, f)
        try:
            remote_stat = sftp.stat(remote_path)
            if os.path.exists(local_path) and os.path.getsize(local_path) == remote_stat.st_size:
                continue  # skip if already downloaded with same size
        except:
            pass
        sftp.get(remote_path, local_path)
        size_kb = os.path.getsize(local_path) / 1024
        downloaded.append(f)
        print(f'  {f}: {size_kb:.0f} KB')

    sftp.close()
    ssh.close()

    # Also sync to oof_results
    oof_results = os.path.join(os.path.dirname(__file__), '..', 'oof_results')
    os.makedirs(oof_results, exist_ok=True)
    for f in os.listdir(round_dir):
        if f.endswith('.npz'):
            import shutil
            shutil.copy2(os.path.join(round_dir, f), os.path.join(oof_results, f))

    return downloaded


def macro_f1(y, yh, C=5):
    fs = []
    for c in range(C):
        tp = np.sum((yh == c) & (y == c))
        fp = np.sum((yh == c) & (y != c))
        fn = np.sum((yh != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        fs.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(fs))


def evaluate_ensemble(round_num: int, expected_files: int = 0) -> dict:
    """Run ensemble + BBSE evaluation locally."""
    round_dir = os.path.join(LOCAL_OOF_DIR, f'round{round_num}')
    files = sorted([f for f in os.listdir(round_dir) if f.startswith('finetune_') and f.endswith('.npz')])

    min_expected = expected_files if expected_files > 0 else 12  # FAST=12, FULL=15
    if len(files) < min_expected:
        print(f'[eval] Only {len(files)}/{min_expected} OOF files found in {round_dir}')
        return {}

    all_oof = []; all_f1 = []; all_test = []; all_tfn = []
    for f in files:
        d = np.load(os.path.join(round_dir, f), allow_pickle=True)
        oof = d['oof_probs']; labels = d['labels']
        tp = d['test_probs']; tfn = d['test_filenames']
        f1 = macro_f1(labels, oof.argmax(1))
        all_oof.append(oof); all_f1.append(f1)
        all_test.append(tp); all_tfn.append(tfn)

    all_labels = np.load(os.path.join(round_dir, files[0]), allow_pickle=True)['labels']
    C = 5
    weights = np.array(all_f1); weights /= weights.sum()

    # F1-weighted ensemble OOF
    ens_oof = sum(w * o for w, o in zip(weights, all_oof))
    ens_f1 = macro_f1(all_labels, ens_oof.argmax(1))

    # Greedy ensemble
    sorted_idx = sorted(range(len(all_oof)), key=lambda i: all_f1[i], reverse=True)
    best_f1 = 0.0; best_k = 0
    cum_oof = np.zeros_like(all_oof[0])
    cum_w = 0.0
    for k, i in enumerate(sorted_idx):
        cum_oof += all_f1[i] * all_oof[i]
        cum_w += all_f1[i]
        cur_f1 = macro_f1(all_labels, (cum_oof / cum_w).argmax(1))
        if cur_f1 > best_f1:
            best_f1 = cur_f1; best_k = k + 1

    # BBSE with given prior
    sys.path.insert(0, os.path.dirname(__file__))
    from estimate_grade import hard_confusion, macro_f1_at_prior

    Pcond = hard_confusion(ens_oof, all_labels, C)
    pi_given = np.array([0.40, 0.09, 0.15, 0.19, 0.18])
    pi_given /= pi_given.sum()
    est_given, R, prec, f1c = macro_f1_at_prior(Pcond, pi_given)

    # Per-backbone averages
    groups = {}
    for f, f1_val in zip(files, all_f1):
        bb = f.replace('finetune_', '').replace('.npz', '').rsplit('_s', 1)[0]
        groups.setdefault(bb, []).append(f1_val)

    result = {
        'round': round_num,
        'n_files': len(files),
        'weighted_oof_f1': ens_f1,
        'greedy_top_k': best_k,
        'greedy_oof_f1': best_f1,
        'bbse_given_pi': est_given,
        'per_class_f1': f1c.tolist(),
        'per_class_recall': R.tolist(),
        'per_class_prec': prec.tolist(),
        'backbone_avg': {bb: np.mean(fs) for bb, fs in groups.items()},
    }

    print(f'\n{"="*70}')
    print(f'Round {round_num} Evaluation Results')
    print(f'{"="*70}')
    print(f'Weighted Ensemble OOF F1 = {ens_f1:.4f}')
    print(f'Greedy (top {best_k}) OOF F1 = {best_f1:.4f}')
    print(f'BBSE@given π = {est_given:.4f}  *** KEY METRIC ***')
    print(f'Per-class F1: {[f"{x:.3f}" for x in f1c]}')
    print(f'Per-class recall: {[f"{x:.3f}" for x in R]}')
    for bb, avg in sorted(groups.items(), key=lambda x: -np.mean(x[1])):
        print(f'  {bb}: avg F1={np.mean(avg):.4f}')

    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', type=int, required=True)
    ap.add_argument('--pseudo', default=None)
    ap.add_argument('--action', default='dispatch', choices=['dispatch', 'status', 'collect', 'evaluate', 'full'])
    ap.add_argument('--fast', action='store_true', help='FAST mode: skip MUSK, only 4 fast backbones (~40min/round)')
    args = ap.parse_args()

    if args.action == 'dispatch':
        dispatch(args.round, args.pseudo, fast=args.fast)
    elif args.action == 'status':
        st = check_status()
        for srv, info in st.items():
            print(f'{srv}: OOF={info["oof"]}, procs={info["procs"]}, ok={info.get("ok", False)}')
    elif args.action == 'collect':
        files = collect_oofs(args.round)
        print(f'Collected {len(files)} OOF files')
    elif args.action == 'evaluate':
        evaluate_ensemble(args.round)
    elif args.action == 'full':
        dispatch(args.round, args.pseudo, fast=args.fast)
        print('\n[iterate] Training dispatched. Monitor with: --action status')
        print('[iterate] When done, run: --action collect && --action evaluate')
