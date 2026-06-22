"""Run biomedclip transductive experiment and read results"""
import paramiko, json, time

ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('connect.westd.seetacloud.com', port=41117, username='root', password='WShFbn4HNS7E', timeout=30)

ROOT = '/root/autodl-tmp/ML_2_final'
PYTHON = '/root/miniconda3/bin/python3'

# Upload latest script
sftp = ssh.open_sftp()
sftp.put(r'F:\ML_2_final\experiments\mllm_14_llm_transductive.py',
         f'{ROOT}/experiments/mllm_14_llm_transductive.py')
sftp.close()

# Run biomedclip in screen
print("Starting biomedclip experiment in screen...")
stdin, stdout, stderr = ssh.exec_command(
    f'screen -dmS llm_trans bash -c "cd {ROOT} && {PYTHON} experiments/mllm_14_llm_transductive.py --encoder biomedclip > /root/autodl-tmp/ML_2_final/llm_trans_biomedclip.log 2>&1"'
)
print("Screen started. Waiting 30s for first results...")

# Wait a bit then check
time.sleep(30)

stdin, stdout, stderr = ssh.exec_command(f'tail -50 {ROOT}/llm_trans_biomedclip.log 2>/dev/null')
print(stdout.read().decode())

ssh.close()
