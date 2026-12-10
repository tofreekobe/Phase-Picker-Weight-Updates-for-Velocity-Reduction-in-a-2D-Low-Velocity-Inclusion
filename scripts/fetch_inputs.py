"""Download the specific external inputs in sources/files.json and verify their SHA-256 hashes."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import tempfile
from urllib.request import Request, urlopen
from urllib.error import URLError
from concurrent.futures import ThreadPoolExecutor
import time

ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def ranged_download(path, row):
    # The Hub redirects to storage that supports byte ranges. Limit parallel requests
    # and verify the entire object after assembly, even when all ranges succeeded.
    length=row['bytes']
    chunk=8<<20
    def get(start):
        end=min(start+chunk,length)-1
        for attempt in range(4):
            try:
                url=row['url']+f'&range_start={start}&attempt={attempt}'
                req=Request(url,headers={'User-Agent':'seismology-repro/1','Range':f'bytes={start}-{end}'})
                with urlopen(req,timeout=90) as res:
                    if res.status!=206 or res.headers.get('Content-Range')!=f'bytes {start}-{end}/{length}':
                        raise OSError('Unexpected Content-Range from provider')
                    body=res.read()
                if len(body)!=end-start+1:raise OSError('Incomplete range from provider')
                with path.open('r+b') as out:
                    out.seek(start)
                    out.write(body)
                return
            except (OSError,URLError):
                if attempt==3:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(get,range(0,length,chunk)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group',choices=['parents','ceed','ceed-current','instance'],nargs='+')
    p.add_argument('--root',type=Path,default=ROOT,help='Destination project root')
    p.add_argument('--check-only',action='store_true',help='Verify already-downloaded files offline')
    args = p.parse_args()
    for row in json.loads((ROOT/'sources/files.json').read_text(encoding='utf-8')):
        if row['group'] not in args.group:continue
        out=args.root/row['path']
        if out.exists() or args.check_only:
            if digest(out)!=row['sha256']:raise ValueError(f'Incorrect SHA-256: {out}')
        else:
            out.parent.mkdir(parents=True,exist_ok=True)
            tmp=None
            try:
                with tempfile.NamedTemporaryFile(dir=out.parent,delete=False) as sink:
                    tmp=Path(sink.name)
                    if row['group']!='ceed-current':
                        with urlopen(Request(row['url'],headers={'User-Agent':'seismology-repro/1'}),timeout=90) as source:
                            while chunk:=source.read(1<<20):sink.write(chunk)
                if row['group']=='ceed-current':ranged_download(tmp,row)
                if digest(tmp)!=row['sha256']:raise ValueError(f'Download hash mismatch: {out}')
                os.replace(tmp,out)
            finally:
                if tmp is not None:tmp.unlink(missing_ok=True)
        print(f'{row["path"]}  {row["sha256"]}')

if __name__=='__main__':main()

