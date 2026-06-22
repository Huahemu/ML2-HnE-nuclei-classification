#!/usr/bin/env python3
"""
Monitor training progress on all 5 servers.
Checks: GPU usage, log tail, OOF files produced.
Reports summary for iteration decision.
"""
import paramiko
import json
import time
import os

SERVERS = [
    ('connect.westd.seetacloud.com', 31226, 's1', 'T1_vitb_f2l4'),
    ('connect.westd.seetacloud.com', 17868, 's2', 'T2_vitb_f4l6'),
    ('connect.westd.seetacloud.com', 47038, 's3', 'T3_vits_f2l4'),
    ('connect.westd.seetacloud.com', 49300, 's4', 'T4_biomedclip'),
    ('connect.weste.seetacloud.com', 34726, 's5', 'T5_musk'),
]

PASSWORD = 'WShFbn4HNS7E'
OOF_DIR = '/root/autodl-tmp/ML_2_final/artifacts/outputs/oof'
LOG_DIR = '/root/autodl-tmp/ML_2_final/fake_label/logs'

def check_server(host, port, name, tid):
    result = {'name': name, 'tid': tid, 'status': 'unknown'}
    try:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(host, port=port, username='root', password=PASSWORD, timeout=15)

        # GPU status
        cmd_gpu = 'nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null'
        stdin, stdout, stderr = ssh.exec_command(cmd_gpu, timeout=15)
        gpu_info = stdout.read().decode().strip()
        result['gpu'] = gpu_info

        # Screen session
        cmd_screen = f'screen -ls 2>/dev/null | grep {tid}'
        stdin, stdout, stderr = ssh.exec_command(cmd_screen, timeout=15)
        screen_info = stdout.read().decode().strip()
        result['screen'] = bool(screen_info)

        # Latest log tail
        cmd_log = f'tail -8 {LOG_DIR}/{tid}_s*.log 2>/dev/null'
        stdin, stdout, stderr = ssh.exec_command(cmd_log, timeout=15)
        log_tail = stdout.read().decode().strip()
        result['log_tail'] = log_tail[-500:]

        # OOF files
        cmd_oof = f'ls -la {OOF_DIR}/finetune_*.npz 2>/dev/null'
        stdin, stdout, stderr = ssh.exec_command(cmd_oof, timeout=15)
        oof_files = stdout.read().decode().strip()
        result['oof_count'] = len([l for l in oof_files.split('\n') if l.strip() and 'No such' not in l])
        result['oof_files'] = oof_files[-500:]

        # Check if process is running
        cmd_ps = f'ps aux | grep mllm_07 | grep -v grep | wc -l'
        stdin, stdout, stderr = ssh.exec_command(cmd_ps, timeout=15)
        proc_count = stdout.read().decode().strip()
        result['training_running'] = int(proc_count) > 0

        # Determine status
        if result['oof_count'] >= 3:  # 3 seeds = all done
            result['status'] = 'DONE'
        elif result['training_running']:
            result['status'] = 'TRAINING'
        elif result['screen']:
            result['status'] = 'SCREEN_BUT_NO_TRAINING'
        else:
            result['status'] = 'STOPPED'

        ssh.close()
    except Exception as e:
        result['error'] = str(e)
        result['status'] = 'CONNECTION_FAILED'

    return result

def main():
    print(f"=== Training Monitor {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    all_done = True
    total_oof = 0

    for host, port, name, tid in SERVERS:
        r = check_server(host, port, name, tid)
        status_icon = {'DONE': '✅', 'TRAINING': '🔄', 'STOPPED': '❌', 'CONNECTION_FAILED': '🔌'}.get(r['status'], '❓')
        print(f"{status_icon} {name} ({tid}): {r['status']}")
        print(f"   GPU: {r.get('gpu', 'N/A')}")
        print(f"   OOF files: {r.get('oof_count', 0)}")
        if r.get('log_tail'):
            # Extract current fold/epoch from log
            for line in r['log_tail'].split('\n')[-3:]:
                if 'fold' in line or 'DONE' in line or 'START' in line:
                    print(f"   {line.strip()}")
        if r['status'] != 'DONE':
            all_done = False
        total_oof += r.get('oof_count', 0)
        print()

    print(f"Total OOF files: {total_oof}/15 (5 backbones × 3 seeds)")
    if all_done:
        print("\n🎉 ALL TRAINING COMPLETE! Ready for ensemble + pseudo-label iteration.")
    else:
        print("\n⏳ Training still in progress...")

    # Save status to JSON for automation
    status_file = os.path.join(os.path.dirname(__file__), 'training_status.json')
    status = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'all_done': all_done,
        'total_oof': total_oof,
    }
    with open(status_file, 'w') as f:
        json.dump(status, f, indent=2)

    return all_done

if __name__ == '__main__':
    main()
