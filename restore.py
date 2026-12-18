"""Restore v1.0.0 assets downloaded from GitHub Releases. Python >=3.11."""
import argparse,hashlib,shutil,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--group',choices=['all','state','streams','baseline','speech','events'],default='all')
    cli.add_argument('--check',action='store_true',help='validate without extracting')
    a=cli.parse_args()
    files=[]
    for line in (root/'SHA256SUMS').read_text().splitlines():
        key,name=line.split()
        group='state' if name.startswith('glottis-state') else 'events' if name=='glottis-events.zip' else 'streams' if name.startswith('glottis-') else name.split('.')[0]
        if a.group in ('all',group):
            p=a.folder/name
            if not p.is_file() or digest(p)!=key:raise SystemExit('Missing or invalid: '+name)
            print('OK',name);files.append(p)
    if a.check:return
    parts=[p for p in files if p.suffix!='.zip']
    if parts:
        dst=root/'Glottis/fresh/state.pt'
        dst.parent.mkdir(parents=True,exist_ok=True)
        key=(root/'STATE.sha256').read_text().split()[0]
        if dst.exists():
            if digest(dst)!=key:raise SystemExit('Refusing to overwrite '+str(dst))
        else:
            tmp=dst.with_suffix('.assembling')
            with tmp.open('xb') as f:
                for p in sorted(parts):
                    with p.open('rb') as src:shutil.copyfileobj(src,f,8*1024**2)
            if digest(tmp)!=key:raise SystemExit('Invalid reconstructed state')
            tmp.rename(dst)
        print('Verified',dst)
    for p in files:
        if p.suffix!='.zip':continue
        with zipfile.ZipFile(p) as archive:
            for item in archive.infolist():
                dst=(root/item.filename).resolve()
                if not dst.is_relative_to(root):raise ValueError(item.filename)
                if dst.exists():
                    if dst.suffix in ('.json','.jsonl') and dst.read_bytes().replace(b'\r\n',b'\n')==archive.read(item).replace(b'\r\n',b'\n'):continue
                    with archive.open(item) as src:
                        if digest(dst)==hashlib.file_digest(src,'sha256').hexdigest():continue
                    raise SystemExit('Refusing to overwrite '+str(dst))
                dst.parent.mkdir(parents=True,exist_ok=True)
                with archive.open(item) as src,dst.open('xb') as f:shutil.copyfileobj(src,f)
        print('Extracted',p.name)
if __name__=='__main__':main()
