#!/usr/bin/env python3
"""Launch training on all 5 servers via paramiko."""
import paramiko
import time

SERVERS = [
    # host, port, name, tid, encoder, first_blocks, last_blocks, extra_flags
    ('connect.westd.seetacloud.com', 31226, 's1', 'T1_vitb_f2l4', 'dinov2_vitb14_reg', 2, 4, ''),
    ('connect.westd.seetacloud.com', 17868, 's2', 'T2_vitb_f4l6', 'dinov2_vitb14_reg', 4, 6, ''),
    ('connect.westd.seetacloud.com', 47038, 's3', 'T3_vits_f2l4', 'dinov2_vits14_reg', 2, 4, ''),
    ('connect.westd.seetacloud.com', 49300, 's4', 'T4_biomedclip', 'biomedclip', 2, 6, ''),
    ('connect.weste.seetacloud.com', 34726, 's5', 'T5_musk', 'musk', 2, 6, '--image-size 384'),
]

PASSWORD = 'WShFbn4HNS7E'

for host, port, name, tid, encoder, fb, lb, extra in SERVERS:
    try:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(host, port=port, username='root', password=PASSWORD, timeout=15)

        # Build the training script
        extra_str = f' {extra}' if extra else ''
        script = f"""#!/bin/bash
export PYTHONUNBUFFERED=1
cd /root/autodl-tmp/ML_2_final/fake_label
source ENV.sh
PY=/root/miniconda3/bin/python
M07=experiments/mllm_07_encoder_finetune.py
TEST=/root/autodl-tmp/ML_2_final/datasets/test_shuffled

for S in 0 1 2; do
    echo "=== {tid} seed=$S START $(date) ==="
    $PY $M07 --encoder {encoder} --first-blocks {fb} --last-blocks {lb} --unfreeze-embed{extra_str} --epochs 30 --folds all --tta --write-oof --test-dir $TEST --seed $S 2>&1 | tee -a logs/{tid}_s${{S}}.log
    echo "=== {tid} seed=$S DONE $(date) ==="
done
echo "=== ALL {tid} DONE $(date) ==="
"""

        # Write script to /tmp on the server
        sftp = ssh.open_sftp()
        with sftp.open(f'/tmp/train_{tid}.sh', 'w') as f:
            f.write(script)
        sftp.close()

        # Launch in screen
        cmd = f'mkdir -p /root/autodl-tmp/ML_2_final/fake_label/logs && ' \
              f'rm -f /root/autodl-tmp/ML_2_final/fake_label/logs/{tid}_*.log && ' \
              f'chmod +x /tmp/train_{tid}.sh && ' \
              f'screen -dmS {tid} bash /tmp/train_{tid}.sh && ' \
              f'screen -ls | grep {tid} && echo LAUNCHED'
        stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
        out = stdout.read().decode().strip()
        err = stderr.read().decode().strip()
        print(f'{name} ({tid}): {out[-150:]}')
        if err:
            print(f'  ERR: {err[:100]}')
        ssh.close()
    except Exception as e:
        print(f'{name} ({tid}): FAILED - {e}')
    time.sleep(2)

print("\nAll launches attempted!")
