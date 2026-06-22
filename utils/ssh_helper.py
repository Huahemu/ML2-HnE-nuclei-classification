"""Helper to run commands on the remote server via paramiko SSH."""
import paramiko
import sys
import time

HOST = 'connect.westd.seetacloud.com'
PORT = 41117
USER = 'root'
PASS = 'WShFbn4HNS7E'

def run_remote(cmd, timeout=600, verbose=True):
    """Run a command on the remote server, return stdout."""
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PASS, timeout=15)

    # Source conda + set env vars
    init = (
        'source /root/miniconda3/etc/profile.d/conda.sh && '
        'conda activate base && '
        'export PATH="/root/miniconda3/bin:$PATH" && '
        'cd /root/autodl-tmp/ML_2_final && '
        'export HF_ENDPOINT=https://hf-mirror.com && '
        'export HF_HOME="$(pwd)/models" && '
        'export HUGGINGFACE_HUB_CACHE="$(pwd)/models/hub" && '
    )
    full_cmd = init + cmd

    if verbose:
        print(f"[REMOTE] {cmd}", flush=True)

    stdin, stdout, stderr = ssh.exec_command(full_cmd, timeout=timeout)
    out = stdout.read().decode()
    err = stderr.read().decode()
    rc = stdout.channel.recv_exit_status()

    if verbose and out.strip():
        print(out, end='', flush=True)
    if err.strip():
        # Filter out common noise
        for line in err.splitlines():
            if any(kw in line for kw in ['DeprecationWarning', 'WARNING:', 'FutureWarning']):
                continue
            print(f"[STDERR] {line}", flush=True)

    ssh.close()
    return out, err, rc

if __name__ == '__main__':
    cmd = ' '.join(sys.argv[1:]) if len(sys.argv) > 1 else 'echo hello'
    out, err, rc = run_remote(cmd, timeout=600)
    print(f"\n[RC={rc}]")
