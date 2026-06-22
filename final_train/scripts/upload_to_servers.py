"""Upload all files from final_train/ to all 6 servers.
Uses paramiko SFTP. Run from Windows.
"""
import paramiko, os, stat, sys

SERVERS = [
    ('connect.westd.seetacloud.com', 31226),
    ('connect.westd.seetacloud.com', 17868),
    ('connect.westd.seetacloud.com', 47038),
    ('connect.westd.seetacloud.com', 49300),
    ('connect.weste.seetacloud.com', 34726),
    ('connect.westb.seetacloud.com', 28298),
]
SSH_USER = 'root'
SSH_PASS = 'WShFbn4HNS7E'
REMOTE_DIR = '/root/autodl-tmp/ML_2_final/friend_script_v3'
LOCAL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

# Files to upload (py + sh only, no __pycache__ etc)
UPLOAD_EXTS = {'.py', '.sh'}

def upload_to_server(host, port, local_dir, remote_dir):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, port=port, username=SSH_USER, password=SSH_PASS, timeout=15)
    sftp = ssh.open_sftp()

    # Ensure remote dir exists
    try:
        sftp.stat(remote_dir)
    except FileNotFoundError:
        sftp.mkdir(remote_dir)

    uploaded = 0
    for fname in os.listdir(local_dir):
        ext = os.path.splitext(fname)[1]
        if ext not in UPLOAD_EXTS:
            continue
        local_path = os.path.join(local_dir, fname)
        remote_path = f'{remote_dir}/{fname}'
        try:
            sftp.put(local_path, remote_path)
            # Make .sh files executable
            if ext == '.sh':
                sftp.chmod(remote_path, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP)
            uploaded += 1
        except Exception as e:
            print(f'  ERROR uploading {fname}: {e}')

    sftp.close()
    ssh.close()
    return uploaded

def main():
    print(f'Uploading from {LOCAL_DIR} to {REMOTE_DIR}')
    for host, port in SERVERS:
        label = f'{host}:{port}'
        try:
            n = upload_to_server(host, port, LOCAL_DIR, REMOTE_DIR)
            print(f'  {label}: uploaded {n} files OK')
        except Exception as e:
            print(f'  {label}: FAILED - {e}')

    print('\nDone. Now SSH to ml_s1 and run: cd /root/autodl-tmp/ML_2_final/friend_script_v3 && bash GO.sh')

if __name__ == '__main__':
    main()
