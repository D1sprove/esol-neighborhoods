"""Optional: build a dense, fixed-width file from public GuacaMol structures."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os, urllib.request, hashlib, json, time, struct
ROOT = Path(__file__).resolve().parent
OUT,DATA = ROOT/'results',ROOT/'data'
RAW=DATA/'guacamol-train.smi'
CACHE=DATA/'guacamol-dense.bin'
URL='https://huggingface.co/datasets/katielink/GuacaMol/resolve/271ba4118831eabdf9b95a435ec4af40672f8e0d/guacamol_v1_train.smiles'
SHA='3c67ee945f351dbbdc02d9016da22efaffc32a39d882021b6f213d5cd60b6a80'
N=1000000
Q=32
TOTAL=61841218
CHUNK=1000000


def checksum(path,algo='sha256'):
    with path.open('rb') as f:
        return hashlib.file_digest(f,algo).hexdigest()


def piece(start):
    end=min(TOTAL,start+CHUNK)-1
    for n in range(4):
        try:
            req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
            with urllib.request.urlopen(req,timeout=55) as f:
                if f.status!=206 or f.headers.get('Content-Range')!=f'bytes {start}-{end}/{TOTAL}':
                    raise ValueError('Unexpected range')
                buf=f.read()
                if len(buf)==end-start+1:
                    return buf
        except (OSError,ValueError):
            if n==3:
                raise
        time.sleep(1+n)
    raise ValueError('Short range')


def download():
    DATA.mkdir(exist_ok=True)
    if not RAW.exists():
        tmp=RAW.with_suffix('.part')
        try:
            with ThreadPoolExecutor(max_workers=6) as pool,tmp.open('wb') as f:
                for i,data in enumerate(pool.map(piece,range(0,TOTAL,CHUNK))):
                    f.write(data)
                    if i%10==0:
                        print('part',i,flush=True)
        except (ValueError,OSError):
            import shutil
            with urllib.request.urlopen(URL,timeout=180) as src,tmp.open('wb') as f:
                shutil.copyfileobj(src,f)
        if checksum(tmp)!=SHA:
            raise ValueError('GuacaMol download failed validation')
        tmp.replace(RAW)
    if checksum(RAW)!=SHA:
        raise ValueError('Wrong GuacaMol file')
    print('Input',RAW.stat().st_size,checksum(RAW),flush=True)


def initialize():
    global Chem,MurckoScaffold,DataStructs,GEN
    from rdkit import Chem,DataStructs,RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.warning')
    GEN=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)


def convert(batch):
    values=[]
    for s in batch:
        m=Chem.MolFromSmiles(s)
        if m is None:
            values.append('invalid')
            continue
        if m.GetRingInfo().NumRings()==0:
            values.append('acyclic')
            continue
        group=MurckoScaffold.MurckoScaffoldSmiles(mol=m,includeChirality=False)
        key=Chem.MolToSmiles(m,isomericSmiles=True)
        fp=DataStructs.BitVectToBinaryText(GEN.GetFingerprint(m))
        if len(fp)!=256 or not group:
            raise ValueError('Bad structure record')
        values.append((key,group,fp))
    return values


def prepare(jobs):
    import random, multiprocessing
    from collections import Counter
    download()
    OUT.mkdir(exist_ok=True)
    lines=RAW.read_text(encoding='ascii').splitlines()
    random.Random(2026).shuffle(lines)
    tmp=CACHE.with_suffix('.tmp')
    keys,groups=set(),{}
    counts=Counter()
    key_hash=hashlib.sha256()
    batches=(lines[i:i+1000] for i in range(0,len(lines),1000))
    with multiprocessing.Pool(jobs,initializer=initialize) as pool,tmp.open('wb') as dst:
        for batch in pool.imap(convert,batches):
            for item in batch:
                counts['examined']+=1
                if isinstance(item,str):
                    counts[item]+=1
                    continue
                key,group,fp=item
                if key in keys:
                    counts['duplicate']+=1
                    continue
                keys.add(key)
                key_hash.update(key.encode('ascii')+b'\n')
                gid=groups.setdefault(group,len(groups))
                dst.write(struct.pack('<I',gid)+fp)
                if len(keys)%100000==0:
                    print('Prepared',len(keys),flush=True)
                if len(keys)==N+Q:
                    break
            if len(keys)==N+Q:
                break
    if len(keys)!=N+Q or tmp.stat().st_size!=(N+Q)*260:
        raise ValueError('Incomplete library')
    tmp.replace(CACHE)
    data=dict(source_rows=len(lines),examined=counts['examined'],invalid=counts['invalid'],
              acyclic=counts['acyclic'],duplicate=counts['duplicate'],distinct=len(keys),
              groups_including_queries=len(groups),n=N,queries=Q,shuffle=2026,
              bytes=CACHE.stat().st_size,sha256=checksum(CACHE),source_sha256=checksum(RAW),
              selection_sha256=key_hash.hexdigest())
    print(data,flush=True)
    (OUT/'large_setup.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=min(os.cpu_count() or 1,6))
    jobs=p.parse_args().jobs
    if jobs<1: p.error('jobs must be positive')
    prepare(jobs)

