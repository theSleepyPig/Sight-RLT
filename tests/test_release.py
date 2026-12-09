import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,ROOT/path)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result

runner=module('release_run','scripts/run.py')
identity=module('identity','src/openpi/rlt/resource_identity.py')
checkpoints=module('checkpoints','src/openpi/rlt/checkpoint_schedule.py')

class ReleaseTests(unittest.TestCase):
    def test_online_recipes_save_exactly_evaluation_checkpoints(self):
        expected=json.loads((ROOT/'configs/evaluation.json').read_text())['checkpoints']
        for task in ['peg','kit','lift','charger']:
            for method in ['rlt','sight','pd','pld']:
                group='rl' if method in ['rlt','sight'] else 'baselines'
                recipe=json.loads((ROOT/f'configs/{group}/{task}_{method}.json').read_text())
                cfg=recipe if group=='rl' else recipe['pipeline']
                interval=cfg['checkpoint_every_n_episodes' if group=='rl' else 'checkpoint_every_episodes']
                checkpoints.validate_schedule(cfg['checkpoint_mode'],cfg['checkpoint_episodes'],interval)
                actual=[ep for ep in range(1,cfg['num_episodes']+1) if checkpoints.should_save_episode(
                    ep,cfg['checkpoint_mode'],cfg['checkpoint_episodes'],interval)]
                self.assertEqual(actual,expected,(task,method))

    def test_checkpoint_schedule_overrides(self):
        select=lambda mode,episodes,interval: [ep for ep in range(1,51) if checkpoints.should_save_episode(ep,mode,episodes,interval)]
        self.assertEqual(select('evaluation',[7,13],20),[7,13])
        self.assertEqual(select('all',[7,13],20),[20,40])
        for mode in ['all','final','best_final']:
            self.assertEqual(select(mode,[7,13],0),[])
        self.assertFalse(checkpoints.should_save_episode(0,'all',[],20))
        for mode,episodes,interval in [('unknown',[1],20),('evaluation',[],20),('evaluation',[True],20),('all',[1],-1)]:
            with self.assertRaises(ValueError):
                checkpoints.validate_schedule(mode,episodes,interval)

    def test_extraction_uses_task_manifest_and_preserves_groups(self):
        for task in ['peg', 'kit', 'lift', 'charger']:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as directory:
                data = Path(directory) / 'dataset'
                meta = data / 'meta'
                meta.mkdir(parents=True)
                output = Path(directory) / 'features'
                episodes = [{'episode_index': i} for i in range(100 if task == 'lift' else 4)]
                (meta / 'episodes.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in episodes))
                if task == 'lift':
                    expected = output / 'extraction_groups.jsonl'
                    groups = [{'episode_index': i, 'env_seed': 7 + i} for i in range(100)]
                else:
                    name = 'ravens_collection_manifest.jsonl' if task == 'kit' else 'recovery_manifest.jsonl'
                    expected = meta / name
                    groups = [{'episode_index': i, 'env_seed': 7 + i // 2} for i in range(4)]
                    expected.write_text(''.join(json.dumps(r) + '\n' for r in groups))
                    if task == 'kit':
                        # Prefer Kit's authoritative grouping even if another manifest exists.
                        (meta / 'recovery_manifest.jsonl').write_text('{"episode_index": 0, "env_seed": 999}\n')
                original = {p: p.read_bytes() for p in meta.iterdir()}
                env = {'SIGHT_RLT_DATASET_DIR': str(data), 'SIGHT_RLT_BASE_DIR': str(Path(directory) / 'base'),
                       'SIGHT_RLT_OUTPUT_DIR': str(output)}
                with patch.dict(os.environ, env), patch.object(runner.sys, 'argv', ['run.py', 'extract', '--task', task]), \
                     patch.object(runner, 'execute') as execute:
                    runner.main()
                self.assertEqual(execute.call_count, 2)
                module_name, values, dry_run = execute.call_args_list[0].args
                self.assertEqual(module_name, 'scripts.rlt.extract_fullprefix_dataset_maniskill')
                self.assertFalse(dry_run)
                self.assertEqual(values['demo_group_manifest'], str(expected))
                self.assertEqual([json.loads(line) for line in expected.read_text().splitlines()], groups)
                self.assertEqual(execute.call_args_list[1].args[0], 'scripts.rlt.build_action_chunk_sidecar')
                for path, content in original.items():
                    self.assertEqual(path.read_bytes(), content)

    def test_missing_kit_manifest_fails_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'dataset'
            (data / 'meta').mkdir(parents=True)
            (data / 'meta/episodes.jsonl').write_text('{"episode_index": 0}\n')
            output = Path(directory) / 'features'
            env = {'SIGHT_RLT_DATASET_DIR': str(data), 'SIGHT_RLT_OUTPUT_DIR': str(output)}
            with patch.dict(os.environ, env), patch.object(runner.sys, 'argv', ['run.py', 'extract', '--task', 'kit']), \
                 patch.object(runner, 'execute') as execute:
                with self.assertRaisesRegex(ValueError, 'ravens_collection_manifest.jsonl'):
                    runner.main()
                execute.assert_not_called()
            self.assertFalse(output.exists())

    def test_missing_resource_fails(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(ValueError,'SIGHT_RLT_BASE_DIR'):
                runner.resolve({'path':'${SIGHT_RLT_BASE_DIR}'})

    def test_paths_with_spaces_are_one_argument(self):
        with patch.dict(os.environ,{'SIGHT_RLT_BASE_DIR':'/tmp/model with spaces'}):
            result=runner.typed_arguments(runner.resolve({'base_policy_dir':'${SIGHT_RLT_BASE_DIR}','skip_norm_stats':False}))
            self.assertEqual(result,['--args.base-policy-dir','/tmp/model with spaces','--args.no-skip-norm-stats'])

    def test_relocated_checkpoint_requires_matching_content(self):
        with tempfile.TemporaryDirectory() as directory:
            a=Path(directory)/'readout.pt';a.write_bytes(b'correct readout')
            expected=identity.sha256(a)
            self.assertTrue(identity.same_readout('/missing/original.pt',a,expected))
            a.write_bytes(b'wrong weights')
            self.assertFalse(identity.same_readout('/missing/original.pt',a,expected))

    def test_unknown_relocation_rejected(self):
        with self.assertRaisesRegex(ValueError,'recorded SHA256'):
            identity.same_readout('/unrecorded/original.pt','/relocated/file.pt')

    def test_no_inherited_project_path(self):
        with patch.dict(os.environ,{'PYTHONPATH':'/another/research/repo'}):
            env=runner.runtime_env()
        self.assertNotIn('/another/research/repo',env['PYTHONPATH'])
        self.assertTrue(all(Path(x).is_relative_to(ROOT) for x in env['PYTHONPATH'].split(os.pathsep)))

    def test_shared_task_and_eval_configuration(self):
        for task in ['peg','kit','lift','charger']:
            for method in ['rlt','sight']:
                train=runner.read_recipe('rl',task,method)
                evaluate=runner.read_recipe('eval',task,method)
                for key in ['base_policy_config','env_id','chunk_size','state_mode','control_mode','charger_socket_yaw_half_range_deg']:
                    self.assertEqual(train.get(key),evaluate.get(key),(task,method,key))
                self.assertEqual(evaluate['td3_activation_mode'],train['handoff_mode'])

    def test_task_defaults_and_recipe_overrides(self):
        key='charger_socket_yaw_half_range_deg'
        for group in ['rl','eval']:
            for method in ['rlt','sight']:
                self.assertEqual(runner.read_recipe(group,'charger',method)[key],10.0)
                for task in ['peg','kit','lift']:
                    self.assertIsNone(runner.read_recipe(group,task,method).get(key))
        with patch.object(runner,'read',side_effect=[{key:20.0},{'online_defaults':{key:10.0}}]):
            self.assertEqual(runner.read_recipe('rl','charger','rlt')[key],20.0)

if __name__=='__main__':unittest.main()
