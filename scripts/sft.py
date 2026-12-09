"""Produce ManiSkill-Fine demonstrations and fine-tune the corresponding Base."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['collect','train-sft'])
    p.add_argument('--task',choices=['peg','kit','lift','charger'],required=True)
    p.add_argument('--gpus',type=int,default=1)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    task=json.loads((ROOT/f'configs/tasks/{a.task}.json').read_text())
    dataset=Path(os.environ['SIGHT_RLT_DATASET_DIR']).expanduser().resolve()
    if dataset.name!=task['dataset']:
        raise ValueError('Dataset directory basename must match configs/tasks/'+a.task+'.json')
    env=os.environ.copy();env['HF_LEROBOT_HOME']=str(dataset.parent)
    env['RLT_ROOT']=str(ROOT);env['RLINF_ROOT']=str(ROOT/'third_party/rlinf_collection')
    env['PYTHONPATH']=os.pathsep.join(str(ROOT/x) for x in ['src','packages/openpi-client/src','third_party/ManiSkill','scripts/rlt','.'])
    env['PYTHONDONTWRITEBYTECODE']='1';env.setdefault('JAX_PLATFORMS','cpu')
    python=[sys.executable,'-B']
    if a.stage=='collect':
        env['OPENPI_MANISKILL_CAMERA_SIZE']='384'
        if a.task=='peg':
            command=python+['-m','scripts.rlt.collect_centeredpeg_recovery_lerobot_joint','--repo-id',task['dataset'],'--env-seeds','7-106','--variant-ids','0,10,11,12','--max-traj-attempts-per-variant','500','--video-variant-ids','0,10,12']
        elif a.task=='kit':
            command=python+['-m','scripts.rlt.collect_ravens_kitting_noise02_v16','--repo-id',task['dataset'],'--env-seeds','7-106','--asset-root',str(ROOT/'assets/ravens_kitting'),'--max-route-attempts','28','--object-yaw-deg','30','--fixture-yaw-deg','20','--robot-init-noise','0.02']
        elif a.task=='lift':
            command=python+['-m','scripts.rlt.collect_lift_stable_v8_slow_once_lerobot_joint','--env-seeds','7-106','--image-size','384','--video-seed-limit','3']
        else:
            command=python+['-m','scripts.rlt.prepare_charger_kitmatched_v1','--output',str(dataset)]
    else:
        if not os.environ.get('SIGHT_RLT_INIT_DIR'):
            raise ValueError('Set SIGHT_RLT_INIT_DIR to the initial pi0.5 PyTorch model directory')
        out=Path(os.environ['SIGHT_RLT_OUTPUT_DIR']).expanduser().resolve()
        norm_command=python+['-m','scripts.compute_norm_stats','--config-name',task['base_config'],'--assets-base-dir',str(out/'assets')]
        command=python+['-m','torch.distributed.run','--standalone','--nproc_per_node',str(a.gpus),'--module','scripts.train_pytorch',task['base_config'],'--exp-name',out.name,'--checkpoint-dir-override',str(out),'--assets-base-dir',str(out/'assets'),'--pytorch-weight-path',os.environ['SIGHT_RLT_INIT_DIR']]
    if a.dry_run:
        print(json.dumps({'command':command,'normalization_command':norm_command if a.stage=='train-sft' else None,'HF_LEROBOT_HOME':env['HF_LEROBOT_HOME']},indent=2));return
    if a.stage=='train-sft':
        subprocess.run(norm_command,cwd=ROOT,env=env,check=True)
    subprocess.run(command,cwd=ROOT,env=env,check=True)

if __name__=='__main__':main()
