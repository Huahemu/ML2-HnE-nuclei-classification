"""Patch mllm_07_encoder_finetune.py to add SDPA attention and chunk_size support."""
import paramiko
import re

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
REMOTE_PATH = '/root/autodl-tmp/ML_2_final/fake_label/experiments/mllm_07_encoder_finetune.py'

for name, (host, port) in SERVERS.items():
    try:
        ssh = paramiko.SSHClient()
        ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        ssh.connect(host, port=port, username='root', password=PW, timeout=15)

        sftp = ssh.open_sftp()
        with sftp.open(REMOTE_PATH, 'r') as f:
            content = f.read().decode()

        changed = False

        # 1. Add SDPA to load_vlm call
        old_load = 'model, processor, _ = load_vlm(vlm_id, device=device, four_bit=False)'
        new_load = 'model, processor, _ = load_vlm(vlm_id, device=device, four_bit=False,\n                                                       attn_impl="sdpa")'
        if old_load in content and 'attn_impl="sdpa"' not in content:
            content = content.replace(old_load, new_load)
            changed = True
            print(f'{name}: added SDPA to load_vlm')

        # 2. Add chunk_size attribute to VLMEncoder
        old_micro = 'self.micro_bs = max(1, int(micro_bs))      # per-image accum -> no OOM'
        new_micro = old_micro + '\n        self.chunk_size = 16  # batched VLM forward chunk size'
        if 'self.chunk_size' not in content and old_micro in content:
            content = content.replace(old_micro, new_micro)
            changed = True
            print(f'{name}: added self.chunk_size')

        # 3. Modify VLMEncoder.pooled() to pass chunk_size
        pooled_pattern = r'return self\._pool\(self\.tower, self\.processor, pil_list, self\.device,\s*self\.image_size, requires_grad=train\)'
        match = re.search(pooled_pattern, content)
        if match and 'chunk_size' not in match.group(0):
            replacement = 'return self._pool(self.tower, self.processor, pil_list, self.device,\n                          self.image_size, requires_grad=train,\n                          chunk_size=self.chunk_size)'
            content = content[:match.start()] + replacement + content[match.end():]
            changed = True
            print(f'{name}: modified pooled() to pass chunk_size')

        # 4. Add --vlm-chunk-size argument
        if '--vlm-chunk-size' not in content:
            old_arg = 'ap.add_argument("--vlm-micro-bs", type=int, default=2,'
            new_arg = '''ap.add_argument("--vlm-micro-bs", type=int, default=2,
                    help="Micro-batch for VLM gradient accumulation. Increase to 8-16 with batched forward.")
    ap.add_argument("--vlm-chunk-size", type=int, default=16,
                    help="Chunk size for batched VLM forward pass. Larger=faster, more memory.")'''
            if old_arg in content:
                content = content.replace(old_arg, new_arg)
                changed = True
                print(f'{name}: added --vlm-chunk-size argument')

        if changed:
            with sftp.open(REMOTE_PATH, 'w') as f:
                f.write(content)
            print(f'{name}: mllm_07 PATCHED')
        else:
            print(f'{name}: no changes needed (already patched or patterns not found)')

        sftp.close()
        ssh.close()
    except Exception as e:
        print(f'{name}: FAILED - {e}')
