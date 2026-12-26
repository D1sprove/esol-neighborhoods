"""Check two block sizes at each Windows cap, in separate worker processes."""
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
EXPECTED = '4e9cc130e3470147582bd0a5051bdee9812a99aef367428e5518f48e81085f5a'


def main():
    windows = sys.platform == 'win32'
    plans = [(48, 1024), (96, 1024), (48, 4096), (96, 4096)] if windows else [(0, 1024), (0, 4096)]
    if not windows:
        print('Process commit caps require Windows. Checking both block sizes uncapped.')
    rows = []
    for cap, tile in plans:
        subprocess.run([sys.executable, str(ROOT/'limited_scan.py'),
                        '--cap-mib', str(cap), '--block', str(tile)], check=True, cwd=ROOT)
        path = OUT/'limited_scan.json'
        result = json.loads(path.read_text('utf8'))
        expected = dict(verifier='separate-lanes', block=tile, k=5, n=1000000,
                        signature=EXPECTED, verified=32, pairs_per_scan=32000000, cap_mib=cap)
        if any(result.get(field) != value for field, value in expected.items()):
            raise ValueError('Unexpected search or verification result')
        if cap and not 0 < result['peak_commit_search_mib'] <= result['peak_commit_through_check_mib'] <= cap:
            raise ValueError('Inconsistent process accounting')
        if tile == 1024 and cap in (0, 48):
            (OUT/'limited_scan_small.json').write_bytes(path.read_bytes())
        rows.append(result)
    with (OUT/'memory_grid.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('PASS: exact ordered results in every configuration.')


if __name__ == '__main__':
    main()
