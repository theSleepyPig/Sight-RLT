"""Evaluate PD or PLD with the shared episode and flow-seed protocol."""
import argparse
import json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['pd','pld'],required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--base',required=True)
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--flow',type=int,default=0)
    a=p.parse_args()
    if a.method=='pd':
        from baselines.policy_decorator.evaluation import evaluate_checkpoint
    else:
        from baselines.pld.evaluation import evaluate_checkpoint
    print(json.dumps(evaluate_checkpoint(a.checkpoint,output_dir=a.output,episodes=a.episodes,seed=a.seed,flow_seed=a.flow,flow_seed_mode='benchmark_v1',base_policy_dir=a.base,evaluate_base=False),indent=2))

if __name__=='__main__':main()
