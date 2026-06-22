"""Read biomedclip experiment results"""
import paramiko

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=41117, username='root', password='WShFbn4HNS7E', timeout=30)

ROOT = '/root/autodl-tmp/ML_2_final'

# Read log without warnings
stdin, stdout, stderr = ssh.exec_command(f'grep -v "RuntimeWarning\|_methods\|fromnumeric\|Warning" {ROOT}/llm_trans_biomedclip.log 2>/dev/null')
print("=== Log (filtered) ===")
print(stdout.read().decode())

# Read JSON result if it exists
stdin, stdout, stderr = ssh.exec_command(f'cat {ROOT}/artifacts/outputs/mllm_14_llm_transductive/biomedclip_r224.json 2>/dev/null')
result = stdout.read().decode()
if result:
    print("=== JSON Result ===")
    print(result)
else:
    print("No JSON result yet")

# Check if screen is still running
stdin, stdout, stderr = ssh.exec_command('screen -ls 2>/dev/null')
print("=== Screens ===")
print(stdout.read().decode())

ssh.close()
