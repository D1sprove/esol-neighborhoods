"""Run the two optional post-preprocessing searches in separate processes."""
from pathlib import Path
import json
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
EXPECTED = '4e9cc130e3470147582bd0a5051bdee9812a99aef367428e5518f48e81085f5a'


def main():
    for limit,tile in [(48,1024),(96,4096)]:
        cap=limit if sys.platform=='win32' else 0
        if not cap:
            print('Running without a Windows process cap on this platform.',flush=True)
        subprocess.run([sys.executable,str(ROOT/'limited_scan.py'),
                        '--cap-mib',str(cap),'--block',str(tile)],check=True,cwd=ROOT)
        path=OUT/'limited_scan.json'
        result=json.loads(path.read_text('utf8'))
        if (result['signature']!=EXPECTED or result['verified']!=32
                or result['pairs_per_scan']!=32000000 or result['cap_mib']!=cap):
            raise ValueError('Unexpected search or verification result')
        if tile==1024:
            shutil.copyfile(path,OUT/'limited_scan_small.json')
    print('PASS: identical ordered results at both block sizes.')


if __name__=='__main__':
    main()
