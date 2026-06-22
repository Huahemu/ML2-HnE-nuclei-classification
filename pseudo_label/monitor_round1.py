"""Monitor Round 1 training: check every 10 min, download OOFs when all 15 are ready."""
import paramiko, os, time, sys

SERVERS = {
    's1': ('connect.westd.seetacloud.com', 31226),
    's2': ('connect.westd.seetacloud.com', 17868),
    's3': ('connect.westd.seetacloud.com', 47038),
    's4': ('connect.westd.seetacloud.com', 49300),
    's5': ('connect.weste.seetacloud.com', 34726),
    's6': ('connect.westb.seetacloud.com', 28298),
}
PW = 'WShFbn4HNS7E'
OOF_REMOTE = '/root/autodl-tmp/ML_2_final/artifacts/outputs/oof'
LOCAL_ROUND1 = 'F:/ML_2_final/fake_label/oof_local/round1'
LOCAL_OOF = 'F:/ML_2_final/oof_results'

def ssh_connect(name):
    host, port = SERVERS[name]
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, port=port, username='root', password=PW, timeout=15)
    return ssh

def check_status():
    """Check R1 OOF count on all servers."""
    result = {}
    total_r1 = 0
    for srv in SERVERS:
        try:
            ssh = ssh_connect(srv)
            # R1 OOF count
            cmd1 = f'ls {OOF_REMOTE}/finetune_*r1*.npz 2>/dev/null | wc -l'
            stdin, stdout, stderr = ssh.exec_command(cmd1, timeout=10)
            r1_count = int(stdout.read().decode().strip())
            
            # List R1 OOF files
            cmd2 = f'ls {OOF_REMOTE}/finetune_*r1*.npz 2>/dev/null'
            stdin2, stdout2, stderr2 = ssh.exec_command(cmd2, timeout=10)
            r1_files = stdout2.read().decode().strip()
            
            # Process count
            cmd3 = 'ps aux | grep mllm_07 | grep -v grep | wc -l'
            stdin3, stdout3, stderr3 = ssh.exec_command(cmd3, timeout=10)
            proc_count = int(stdout3.read().decode().strip())
            
            # Current run-name
            cmd4 = 'ps aux | grep mllm_07 | grep -v grep'
            stdin4, stdout4, stderr4 = ssh.exec_command(cmd4, timeout=10)
            procs = stdout4.read().decode().strip()
            run_name = ''
            for line in procs.split('\n'):
                if '--run-name' in line:
                    run_name = line.split('--run-name')[1].split()[0]
                    break
            
            result[srv] = {
                'r1_count': r1_count, 
                'r1_files': r1_files, 
                'procs': proc_count,
                'run_name': run_name,
                'ok': True
            }
            total_r1 += r1_count
            ssh.close()
        except Exception as e:
            result[srv] = {'r1_count': 0, 'r1_files': '', 'procs': 0, 'run_name': '', 'ok': False, 'error': str(e)}
    return result, total_r1

def download_oofs():
    """Download R1 OOFs from servers."""
    os.makedirs(LOCAL_ROUND1, exist_ok=True)
    os.makedirs(LOCAL_OOF, exist_ok=True)
    
    # Find which server has which files
    all_r1_files = set()
    file_sources = {}  # filename -> server
    
    for srv in SERVERS:
        try:
            ssh = ssh_connect(srv)
            cmd = f'ls {OOF_REMOTE}/finetune_*r1*.npz 2>/dev/null'
            stdin, stdout, stderr = ssh.exec_command(cmd, timeout=10)
            files = stdout.read().decode().strip().split('\n')
            for f in files:
                fname = os.path.basename(f.strip())
                if fname and fname.startswith('finetune_') and fname.endswith('.npz'):
                    all_r1_files.add(fname)
                    if fname not in file_sources:
                        file_sources[fname] = srv
            ssh.close()
        except:
            pass
    
    print(f'Found {len(all_r1_files)} R1 OOF files across servers')
    
    # Download from source servers
    downloaded = []
    server_connections = {}
    
    for fname in sorted(all_r1_files):
        srv = file_sources[fname]
        if srv not in server_connections:
            try:
                server_connections[srv] = ssh_connect(srv)
            except:
                continue
        
        ssh = server_connections[srv]
        sftp = ssh.open_sftp()
        remote_path = f'{OOF_REMOTE}/{fname}'
        local_path = os.path.join(LOCAL_ROUND1, fname)
        
        try:
            sftp.get(remote_path, local_path)
            size_kb = os.path.getsize(local_path) / 1024
            
            # Copy to oof_results too
            import shutil
            shutil.copy2(local_path, os.path.join(LOCAL_OOF, fname))
            
            downloaded.append((fname, size_kb))
            print(f'  Downloaded: {fname} ({size_kb:.0f} KB)')
        except Exception as e:
            print(f'  FAILED: {fname} from {srv}: {e}')
        
        sftp.close()
    
    # Close connections
    for ssh in server_connections.values():
        ssh.close()
    
    return downloaded

# ===== MAIN LOOP =====
print(f'[{time.strftime("%H:%M:%S")}] Starting Round 1 monitor. Will check every 10 minutes.')
print(f'Need 15 R1 OOF files (5 backbones × 3 seeds)')
sys.stdout.flush()

while True:
    status, total_r1 = check_status()
    
    print(f'\n[{time.strftime("%H:%M:%S")}] Status check:')
    for srv, info in status.items():
        if info.get('ok'):
            running = f" (running: {info['run_name']})" if info['procs'] > 0 else " (idle)"
            print(f'  {srv}: R1 OOFs={info["r1_count"]}, procs={info["procs"]}{running}')
        else:
            print(f'  {srv}: UNREACHABLE - {info.get("error", "?")}')
    print(f'  Total R1 OOFs: {total_r1}/15')
    sys.stdout.flush()
    
    if total_r1 >= 15:
        print(f'\n[{time.strftime("%H:%M:%S")}] All 15 R1 OOF files ready! Downloading...')
        sys.stdout.flush()
        downloaded = download_oofs()
        print(f'\nDownloaded {len(downloaded)} files:')
        for fname, size in downloaded:
            print(f'  {fname}: {size:.0f} KB')
        
        # Verify
        if len(downloaded) >= 15:
            print('\n=== ROUND 1 OOF DOWNLOAD COMPLETE ===')
            print(f'Total: {len(downloaded)} files in {LOCAL_ROUND1}')
        else:
            print(f'\nWARNING: Only {len(downloaded)}/15 files downloaded!')
        sys.stdout.flush()
        break
    
    print(f'[{time.strftime("%H:%M:%S")}] Sleeping 600 seconds (10 minutes)...')
    sys.stdout.flush()
    time.sleep(600)

