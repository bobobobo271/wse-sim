"""Fetch pinned public reference inputs; never fetch model weights."""
from pathlib import Path
import hashlib,json,platform,urllib.request
ROOT=Path(__file__).resolve().parents[3]
PIN='700814822b63fd04b73146b7deb346380cd90351'

def fetch(url,path,sha=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and (not sha or hashlib.sha256(path.read_bytes()).hexdigest()==sha):return
    data=urllib.request.urlopen(url,timeout=60).read()
    if sha and hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Reference hash mismatch: '+url)
    path.write_bytes(data)

def main():
    from perfetto.prebuilts.manifests.trace_processor_shell import TRACE_PROCESSOR_SHELL_MANIFEST
    for row in TRACE_PROCESSOR_SHELL_MANIFEST:
        if row.get('platform')==platform.system().lower() and platform.machine() in row.get('machine',[]):
            p=ROOT/'.references/perfetto/trace_processor_shell'
            fetch(row['url'].replace('commondatastorage.googleapis.com','storage.googleapis.com'),p,row['sha256']);p.chmod(0o755);break
    else:raise RuntimeError('No pinned Trace Processor for this platform')
    spec=json.loads((ROOT/'designs/wse_parallel/configs/comparison/sources.json').read_text())
    for path,sha in spec['files_sha256'].items():fetch(f'https://raw.githubusercontent.com/deepseek-ai/DeepInfer/{PIN}/{path}',ROOT/'.references/DeepInfer'/path,sha)
    print('Pinned references and Trace Processor fetched and verified.')
if __name__=='__main__':main()
