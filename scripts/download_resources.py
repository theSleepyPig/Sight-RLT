"""Download a pinned Hugging Face resource snapshot to a user-selected directory."""
import argparse
from huggingface_hub import snapshot_download

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',required=True)
    p.add_argument('--revision',required=True,help='Pinned Hugging Face commit')
    p.add_argument('--destination',required=True)
    p.add_argument('--repo-type','--type',dest='repo_type',choices=['model','dataset'],default='model')
    p.add_argument('--include',nargs='+')
    a=p.parse_args()
    snapshot_download(repo_id=a.repo,revision=a.revision,repo_type=a.repo_type,local_dir=a.destination,allow_patterns=a.include)

if __name__=='__main__':main()
