"""Check configuration schemas, selected architectures and import isolation on CPU."""
import ast
import dataclasses
import importlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
for directory in reversed(['src','packages/openpi-client/src','third_party/ManiSkill','scripts/rlt','.']):
    sys.path.insert(0,str(ROOT/directory))

def main():
    parsed=0
    for directory in ['src','scripts','baselines']:
        for path in (ROOT/directory).rglob('*.py'):
            ast.parse(path.read_text(),filename=str(path));parsed+=1
    from openpi.training import config
    from scripts.run import read_recipe
    from scripts.rlt import train_online_td3_maniskill as train
    from scripts.rlt import eval_td3_maniskill as evaluation
    from scripts.rlt import train_rlt_token_distributed as ae
    from baselines.policy_decorator.task import load_task_config
    from baselines.policy_decorator.experiment import resolve_plan as resolve_pd
    from baselines.pld.experiment import resolve_plan as resolve_pld
    configs=0
    for task in ['peg','kit','lift','charger']:
        task_config=json.loads((ROOT/f'configs/tasks/{task}.json').read_text())
        cfg=config.get_config(task_config['base_config'])
        assert cfg.model.pi05 and cfg.model.action_horizon==10
        assert cfg.data.repo_id==task_config['dataset']
        for method in ['rlt','sight']:
            for group,cls in [('rl',train.Args),('eval',evaluation.Args),('readout',ae.Args)]:
                values=read_recipe(group,task,method)
                cls(**values);configs+=1
            tr=read_recipe('rl',task,method)
            ev=read_recipe('eval',task,method)
            for key in ['base_policy_config','env_id','control_mode','state_mode','chunk_size','charger_socket_yaw_half_range_deg']:
                assert tr.get(key)==ev.get(key),(task,method,key)
            assert tr['updates_per_chunk']==5 and tr['updates_per_episode']==0
        for method,resolve in [('pd',resolve_pd),('pld',resolve_pld)]:
            scope='global' if task=='peg' or (task=='lift' and method=='pld') else 'common_gate'
            spec=load_task_config(ROOT/f'configs/baselines/{task}_{method}_task.json',base_policy_dir=ROOT/'resources/base',rollout_scope=scope)
            recipe=json.loads((ROOT/f'configs/baselines/{task}_{method}.json').read_text())
            resolve(spec,recipe,state_dim=1);configs+=1
    origins={}
    for name,module in list(sys.modules.items()):
        if name.split('.')[0] not in ['openpi','openpi_client','mani_skill','baselines','scripts']:
            continue
        path=getattr(module,'__file__',None)
        if path:
            actual=Path(path).resolve()
            if not actual.is_relative_to(ROOT):
                raise RuntimeError(f'Project import escaped this checkout: {name}: {actual}')
            origins[name]=str(actual.relative_to(ROOT))
    print(json.dumps({'python_files_parsed':parsed,'configurations_checked':configs,'project_modules':origins},indent=2))

if __name__=='__main__':main()
