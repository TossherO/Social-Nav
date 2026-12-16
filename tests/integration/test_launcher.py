"""Exercise launcher decisions with fake Python and taskset; never start hardware."""

import os
import shlex
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.fixtures import ROOT


class WheelchairLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        for name in ('scripts/interactive.sh','scripts/t2_bag_replay.sh','navigation/commissioning/performance.env'):
            dest=self.root/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,dest)
        ros=self.root/'perception/scripts/ros1_env.sh';ros.parent.mkdir(parents=True)
        ros.write_text('# fake ROS setup\n')
        fake=self.root/'fake-python'
        fake.write_text('''#!/usr/bin/env python3
import os, pathlib, sys
log=pathlib.Path(os.environ['TEST_LAUNCH_LOG'])
source=sys.stdin.read() if '-' in sys.argv else ''
with log.open('a') as out:
    if 'load_vehicle_profile' in source: out.write('profile\\n')
    elif 'rosgraph' in source: out.write('clock\\n')
    else: out.write('python '+repr(sys.argv[1:])+'\\n')
if 'load_vehicle_profile' in source and os.environ.get('TEST_PROFILE_FAIL'): sys.exit(1)
if 'rosgraph' in source and os.environ.get('TEST_CLOCK_FAIL'): sys.exit(1)
if 'follow_settings' in source: sys.exit('fixture stopped at T2 asset validation')
if 's.bind(' in source and not os.environ.get('TEST_REPLAY_CONFIG'): sys.exit('fixture stopped before ROS starts')
if 'yaml.safe_load' in source and 'catalog' in source:
    if os.environ.get('TEST_REPLAY_CONFIG') != 'command': sys.exit('fixture stopped after selecting the floor preset')
    print('fixture_catalog.json')
''')
        fake.chmod(0o755)
        taskset=self.root/'taskset'
        taskset.write_text('''#!/usr/bin/env python3
import os, pathlib, sys
with pathlib.Path(os.environ['TEST_LAUNCH_LOG']).open('a') as out: out.write('taskset '+repr(sys.argv[1:])+'\\n')
''')
        taskset.chmod(0o755)
        self.log=self.root/'calls'
        self.env=dict(os.environ,SOCIAL_NAV_PYTHON=str(fake),TEST_LAUNCH_LOG=str(self.log),
                      PATH=str(self.root)+os.pathsep+os.environ['PATH'])
        for key in ('TEST_PROFILE_FAIL','TEST_CLOCK_FAIL','TEST_REPLAY_CONFIG'):
            self.env.pop(key,None)

    def run_script(self,script,*args,**env):
        return subprocess.run(['bash',str(self.root/script),*args],cwd=self.root,
            env=dict(self.env,**env),capture_output=True,text=True,timeout=10)

    def calls(self):
        return self.log.read_text() if self.log.exists() else ''

    def test_dry_runs_select_distinct_modes_without_starting_processes(self):
        observe=self.run_script('scripts/interactive.sh','observe','--dry-run')
        execute=self.run_script('scripts/interactive.sh','execute')
        self.assertEqual(observe.returncode,0,observe.stderr)
        self.assertEqual(execute.returncode,0,execute.stderr)
        obs=shlex.split(observe.stdout);exe=shlex.split(execute.stdout)
        self.assertNotIn('--execute',obs);self.assertNotIn('--chassis-port',obs)
        self.assertIn('--execute',exe);self.assertIn('--chassis-port',exe)
        for command in (obs,exe):
            self.assertEqual(command[command.index('--config')+1],'navigation/commissioning/interactive.yaml')
            self.assertNotIn('--motion-profile',command)
        for flag in ('--environment-window-m','--vehicle-profile'):
            self.assertEqual(obs[obs.index(flag)+1],exe[exe.index(flag)+1])
        for command in (obs,exe):
            self.assertNotIn('--environment-update-hz',command)
        self.assertEqual(self.calls(),'')

    def test_task_presets_add_only_required_observations(self):
        for args, expected in (
            ((), []),
            (('--agent-seating',), ['--agent-observations', '--agent-seating']),
            (('--t2-backend','dspark'), ['--agent-observations', '--agent-follow-candidates']),
            (('--agent-follow-candidates','--agent-seating'),
             ['--agent-observations', '--agent-follow-candidates', '--agent-seating']),
        ):
            with self.subTest(args=args):
                result = self.run_script('scripts/interactive.sh','observe','--dry-run',*args)
                self.assertEqual(result.returncode,0,result.stderr)
                command = shlex.split(result.stdout)
                self.assertEqual([flag for flag in command if flag.startswith('--agent-')], expected)
                self.assertNotIn('--execute', command)
                self.assertNotIn('--chassis-port', command)
                if '--agent-follow-candidates' in expected:
                    self.assertEqual(command[command.index('--t2-jpeg-quality')+1], '80')
        self.assertEqual(self.calls(), '')

    def test_agent_execution_stays_explicit_and_presets_reject_extra_modes(self):
        for kind, args in (('observe', ('--agent-execution',)), ('preflight', ('--agent-seating',)),
                           ('observe', ('--t2-raw-rgb',)), ('execute', ('--t2-image-format', 'png')),
                           ('execute', ('--t2-backend', 'hosted', '--t2-reid-weights', 'wrong.onnx'))):
            result = self.run_script('scripts/interactive.sh',kind,*args)
            self.assertNotEqual(result.returncode,0)
        for options in ((), ('--agent-execution',)):
            result = self.run_script('scripts/interactive.sh','execute','--agent-seating',*options)
            self.assertEqual(result.returncode,0,result.stderr)
            command = shlex.split(result.stdout)
            self.assertIn('--agent-observations', command)
            self.assertEqual('--agent-execution' in command, bool(options))
        self.assertEqual(self.calls(), '')

    def test_profile_failure_and_simulated_clock_do_not_start_execution(self):
        result=self.run_script('scripts/interactive.sh','execute','--execute',TEST_PROFILE_FAIL='1')
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(self.calls(),'profile\n')
        self.log.unlink()
        result=self.run_script('scripts/interactive.sh','execute','--execute',TEST_CLOCK_FAIL='1')
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(self.calls(),'profile\nclock\n')

    def test_execution_starts_only_after_checks(self):
        result=self.run_script('scripts/interactive.sh','execute','--execute')
        self.assertEqual(result.returncode,0,result.stderr)
        calls=self.calls()
        self.assertTrue(calls.startswith('profile\nclock\ntaskset '),calls)
        self.assertIn("'--execute'",calls)
        self.assertIn(repr(self.env['SOCIAL_NAV_PYTHON']),calls)

    def test_replay_selects_the_matching_floor_preset(self):
        bag=self.root/'fixture.bag';bag.touch()
        for floor,preset in (('floor1','interactive_floor1.yaml'),('floor2','interactive.yaml')):
            with self.subTest(floor=floor):
                result=self.run_script('scripts/t2_bag_replay.sh','--bag',str(bag),'--t2-backend','dspark',
                                       '--floor',floor,TEST_REPLAY_CONFIG='1')
                self.assertEqual(result.returncode,1,result.stderr)
                self.assertIn('fixture stopped after selecting the floor preset',result.stderr)
                self.assertIn(repr(f'navigation/commissioning/{preset}'),self.calls())
                self.log.unlink()

    def test_follow_replay_uses_the_vehicle_limits_without_enabling_the_chassis(self):
        bag = self.root / 'fixture.bag'
        bag.touch()
        core = self.root / 'roscore'
        core.write_text('#!/bin/sh\nexit 0\n')
        core.chmod(0o755)
        result = self.run_script('scripts/t2_bag_replay.sh', '--bag', str(bag), '--t2-backend', 'dspark',
                                 '--trace-timing', '--replay-live-scheduling', TEST_REPLAY_CONFIG='command')
        self.assertEqual(result.returncode, 0, result.stderr)
        command = next(line for line in self.calls().splitlines() if 'runtime.interactive' in line)
        self.assertIn("'--vehicle-profile', 'configs/wheelchair_vehicle.yaml'", command)
        self.assertIn("'--trace-timing'", command)
        self.assertIn("'--replay-live-scheduling'", command)
        for option in ('--execute', '--live', '--chassis-port'):
            self.assertNotIn(repr(option), command)

    def test_invalid_mode_never_starts(self):
        for kind,argument in [('observe','--execute'),('execute','--start')]:
            result=self.run_script('scripts/interactive.sh',kind,argument)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual(self.calls(),'')
