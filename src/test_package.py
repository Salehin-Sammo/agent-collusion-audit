"""Fresh-copy positive and negative checks using the calling existing interpreter."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    source=Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory(prefix='collusion-offline-test-') as temp:
        root=Path(temp)/'package'; root.mkdir()
        for name in ('src','data'):
            shutil.copytree(source/name,root/name)
        for name in ('requirements.txt','REPRODUCE.md','THIRD_PARTY_NOTICES.md'):
            shutil.copyfile(source/name,root/name)
        def run(out, optimise=False):
            command=[sys.executable,'-B']+(['-O'] if optimise else [])+[str(root/'src/reproduce.py'),'--out',str(out)]
            return subprocess.run(command,cwd=temp,capture_output=True,text=True)
        out=root/'results'; good=run(out)
        assert good.returncode==0,good.stderr
        summary=json.loads((out/'summary.json').read_text()); assert summary['status']=='passed'
        before=hashlib.sha256((out/'summary.json').read_bytes()).hexdigest()
        refused=run(out); assert refused.returncode!=0 and 'already exists' in refused.stderr
        assert hashlib.sha256((out/'summary.json').read_bytes()).hexdigest()==before
        modified=root/'data/narc/metadata.json'; old=modified.read_bytes(); modified.write_bytes(old+b' ')
        bad=run(root/'tampered'); assert bad.returncode!=0 and 'Hash mismatch' in bad.stderr and not (root/'tampered').exists()
        modified.write_bytes(old)
        unexpected=root/'data/unexpected.txt'; unexpected.write_text('Unlisted input')
        extra=run(root/'extra'); assert extra.returncode!=0 and 'Unexpected package' in extra.stderr
        unexpected.unlink()
        optimised=run(root/'optimised',True); assert optimised.returncode!=0 and 'without -O' in optimised.stderr
        # The runtime audit hook must reject actual attempted connections and subprocesses.
        probe=subprocess.run([sys.executable,'-B','-c',"import sys;sys.path.insert(0,sys.argv[1]);import reproduce,socket,subprocess\nfor action in (lambda:socket.create_connection(('127.0.0.1',9)),lambda:subprocess.run(['true'])):\n try: action()\n except RuntimeError: pass\n else: raise AssertionError('offline guard failed')",str(root/'src')],capture_output=True,text=True)
        assert probe.returncode==0,probe.stderr
        print(json.dumps({'fresh_copy':summary,'negative_checks':['existing output preserved','tampered input refused before output creation','unlisted file refused','optimisation refused','network denied','subprocess denied']},indent=2))


if __name__=='__main__':
    main()
