"""Install the versioned model integration into this Python environment."""
import hashlib
import importlib.metadata
from pathlib import Path
import shutil

def main():
    dist=importlib.metadata.distribution('transformers')
    if dist.version!='4.53.2':
        raise RuntimeError('This integration requires transformers==4.53.2')
    root=Path(__file__).resolve().parents[1]/'src/openpi/models_pytorch/transformers_replace'
    for source in sorted(root.rglob('*.py')):
        target=Path(dist.locate_file('transformers'))/source.relative_to(root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        print(source.relative_to(root),hashlib.sha256(target.read_bytes()).hexdigest())

if __name__=='__main__':main()
