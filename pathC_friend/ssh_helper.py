"""SSH helper for remote GPU server operations."""
import paramiko
import os
import sys
import time
from pathlib import Path

HOST = 'connect.westd.seetacloud.com'
PORT = 41117
USER = 'root'
PWD = 'WShFbn4HNS7E'
REMOTE_BASE = '/root/autodl-tmp/ML_2_final'

def get_client(timeout=15, retries=5, retry_wait=30):
    """Connect to remote server with retries."""
    for attempt in range(retries):
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(HOST, port=PORT, username=USER, password=PWD, timeout=timeout)
            return client
        except Exception as e:
            if attempt < retries - 1:
                print(f"SSH connection failed (attempt {attempt+1}/{retries}): {e}")
                print(f"Waiting {retry_wait}s before retry...")
                time.sleep(retry_wait)
            else:
                raise

def run_cmd(cmd, timeout=600, retries=3):
    """Run command on remote server, return stdout."""
    client = get_client()
    try:
        stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode('utf-8', errors='replace')
        err = stderr.read().decode('utf-8', errors='replace')
        exit_code = stdout.channel.recv_exit_status()
        if exit_code != 0 and err:
            print(f"STDERR: {err[:500]}", file=sys.stderr)
        return out, err, exit_code
    finally:
        client.close()

def upload_file(local_path, remote_path):
    """Upload a single file via SFTP."""
    client = get_client()
    try:
        sftp = client.open_sftp()
        # Ensure remote directory exists
        remote_dir = str(Path(remote_path).parent)
        try:
            sftp.stat(remote_dir)
        except FileNotFoundError:
            # mkdir -p equivalent
            parts = remote_dir.split('/')
            for i in range(2, len(parts)+1):
                try:
                    sftp.stat('/'.join(parts[:i]))
                except FileNotFoundError:
                    sftp.mkdir('/'.join(parts[:i]))
        sftp.put(str(local_path), str(remote_path))
        sftp.close()
    finally:
        client.close()

def upload_directory(local_dir, remote_dir, pattern="*.py"):
    """Upload all matching files from a local directory to remote."""
    from glob import glob
    files = glob(os.path.join(local_dir, pattern))
    for f in files:
        fname = os.path.basename(f)
        upload_file(f, f"{remote_dir}/{fname}")
        print(f"  uploaded: {fname}")

if __name__ == "__main__":
    # Quick test
    out, _, _ = run_cmd("echo 'SSH works!'; pwd; ls /root/autodl-tmp/ML_2_final/ | head -20")
    print(out)
