"""Repository structure, documentation links and dataset aliases."""

import contextlib
import io
import json
import re
import tempfile
import unittest
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch


from decision.vlm.project_config import ROOT, load_config
from decision.vlm.t1.schema import groups_schema
from interfaces import contracts
from scripts import dataset_links, system_status


class ProjectLayoutTests(unittest.TestCase):
    def test_current_document_links_resolve(self):
        for doc in [ROOT / 'AGENTS.md', ROOT / 'README.md', *(ROOT / 'docs').rglob('*.md')]:
            if 'archive' in doc.parts:
                continue
            for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)', doc.read_text()):
                if target.startswith(('https:', 'http:', 'mailto:', '#')):
                    continue
                path = (doc.parent / target.split('#', 1)[0]).resolve()
                if path == ROOT / 'ENVIRONMENT.local.md' or any(path.is_relative_to(ROOT / p) for p in ('outputs', 'data')):
                    continue
                with self.subTest(document=doc.name, target=target):
                    self.assertTrue(path.exists())

    def test_registered_vlm_prompts_exist(self):
        config = load_config()
        self.assertEqual(set(config['tasks']), {'groups', 'follow', 'seating'})
        for task in config['tasks'].values():
            if 'prompt' in task:
                self.assertTrue((ROOT / task['prompt']).is_file())

    def test_require_online_fails_without_starting_any_process(self):
        with patch('subprocess.Popen') as process, contextlib.redirect_stdout(io.StringIO()) as output:
            result = system_status.main(['--require-online'])
        process.assert_not_called()
        self.assertEqual(result, 1)
        self.assertFalse(json.loads(output.getvalue())['online_system_ready'])

    def layout_fixture(self, root):
        root = Path(root)
        config = json.loads(system_status.CONFIG_PATH.read_text())
        (root / 'configs').mkdir()
        for entries in config['modules'].values():
            for entry in entries.values():
                path = root / entry['path']
                path.mkdir(parents=True)
                (path / '__init__.py').write_text('')
        (root / 'interfaces').mkdir()
        (root / 'interfaces/contracts.py').write_text('')
        path = root / 'configs/system.json'
        path.write_text(json.dumps(config))
        return config, path

    def test_registry_rejects_paths_outside_repository(self):
        with tempfile.TemporaryDirectory() as folder:
            config, path = self.layout_fixture(folder)
            config['modules']['decision']['agent']['path'] = '../outside'
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'path/status'):
                system_status.inspect_layout(folder)

    def test_draft_contracts_do_not_define_motor_actions_or_change_wire_format(self):
        self.assertIn('lifecycle_generation', {f.name for f in fields(contracts.TrackIdentity)})
        self.assertIn('clock_domain', {f.name for f in fields(contracts.Header)})
        self.assertIn('track_mapping_revision', {f.name for f in fields(contracts.VLMResultEnvelope)})
        self.assertFalse({'velocity', 'cmd_vel', 'steering'} &
                         {f.name for f in fields(contracts.AgentIntent)})
        self.assertEqual(set(groups_schema([0, 1])['properties']), {'walking','talking','photographing','other'})


class DatasetLinkTests(unittest.TestCase):
    def fixture(self, root):
        root = Path(root)
        entries = root / 'data/datasets'
        entries.mkdir(parents=True)
        target = root / 'raw_target'
        target.mkdir()
        for name in dataset_links.NAMES:
            (entries / name).symlink_to(target, target_is_directory=True)
        detector = root / dataset_links.DETECTOR_DATA
        detector.parent.mkdir(parents=True)
        detector.symlink_to(entries, target_is_directory=True)
        return entries, target, detector

    def test_missing_broken_and_non_symlink_aliases_are_reported(self):
        for mode in ('missing', 'broken', 'directory', 'loop'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                entries, _, _ = self.fixture(folder)
                alias = entries / 'wheelchair_weak'
                alias.unlink()
                if mode == 'broken':
                    alias.symlink_to(Path(folder) / 'missing_target')
                elif mode == 'directory':
                    alias.mkdir()
                elif mode == 'loop':
                    alias.symlink_to(alias.name)
                self.assertEqual(dataset_links.inspect_links(folder)['status'], 'missing_or_invalid_links')

    def test_detector_data_cannot_point_to_a_different_registry(self):
        with tempfile.TemporaryDirectory() as folder:
            _, target, detector = self.fixture(folder)
            detector.unlink()
            detector.symlink_to(target, target_is_directory=True)
            self.assertFalse(dataset_links.inspect_links(folder)['detector_data_alias_valid'])
