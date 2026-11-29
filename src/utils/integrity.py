import hashlib, json, zipfile, os
from pathlib import Path

def sha(path):
    """Return SHA256 without loading the whole file in memory."""
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=True),encoding='utf-8');tmp.replace(path)

def extract(path, destination):
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            if not (destination/item.filename).resolve().is_relative_to(destination):
                raise ValueError('Unsafe ZIP member')
        z.extractall(destination)

def pack(path, root, files):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');root=Path(root)
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in sorted(set(map(Path,files))):
            if f.is_file():z.write(f,f.relative_to(root).as_posix())
    tmp.replace(path)

def verify(root, hashes):
    for name, digest in hashes.items():
        p=Path(root)/name
        if not p.resolve().is_relative_to(Path(root).resolve()):raise ValueError(f'Unsafe manifest path: {name}')
        if not p.is_file() or sha(p)!=digest:raise ValueError(f'Integrity check failed: {name}')
