import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import colab_setup as setup
import krea_setup
import ltx_setup
import waypoint_setup


class PillowRuntimeChecks(unittest.TestCase):
    def test_windows_wheels_are_pinned_for_both_supported_interpreters(self):
        requirements = Path(setup.__file__).with_name('requirements-test.txt').read_text()
        for minor in (11, 13):
            with self.subTest(minor=minor), patch.object(sys, 'platform', 'win32'), \
                    patch.object(sys, 'version_info', SimpleNamespace(major=3, minor=minor)):
                url, digest = setup.pillow_artifact()
                filename = f'pillow-{setup.PILLOW_SNAPSHOT}-cp3{minor}-cp3{minor}-win_amd64.whl'
                wheel = Path(setup.__file__).parent / 'vendor' / 'pillow' / filename
                self.assertEqual(url, wheel.resolve().as_uri())
                self.assertEqual(hashlib.sha256(wheel.read_bytes()).hexdigest(), digest)
                self.assertIn(f'file:./vendor/pillow/{filename}#sha256={digest}', requirements)
                for origin in (url, 'file:///./vendor/pillow/' + filename):
                    record = {'url': origin, 'archive_info': {'hashes': {'sha256': digest}}}
                    setup.verify_pillow_source(setup.PILLOW_SNAPSHOT, json.dumps(record))
                record['url'] = 'https://example.org/' + filename
                with self.assertRaises(ValueError):
                    setup.verify_pillow_source(setup.PILLOW_SNAPSHOT, json.dumps(record))

    def test_all_backends_constrain_the_prepared_version(self):
        for deps in (setup.CORE_DEPENDENCIES, waypoint_setup.DEPENDENCIES,
                     krea_setup.DEPENDENCIES, ltx_setup.DEPENDENCIES):
            self.assertEqual([x for x in deps if x.lower().startswith('pillow')], [setup.PILLOW_PIN])

    def test_drift_is_repaired_before_reuse_in_target_python(self):
        url, digest = setup.pillow_artifact()

        def result(version, sha256):
            record = json.dumps({'url': url, 'archive_info': {'hashes': {'sha256': sha256}}})
            return subprocess.CompletedProcess([], 0, stdout=json.dumps([version, record]))

        good = result(setup.PILLOW_SNAPSHOT, digest)
        for bad in (result('13.0.0', digest), result(setup.PILLOW_SNAPSHOT, '0' * 64),
                    subprocess.CompletedProcess([], 1)):
            with self.subTest(bad=bad), patch.object(setup.subprocess, 'run',
                    side_effect=[bad, None, good, good]) as run:
                setup.prepare_pillow('target-python')
                setup.prepare_pillow('target-python')
                commands = [c.args[0] for c in run.call_args_list]
                self.assertTrue(all(c[0] == 'target-python' for c in commands))
                installs = [c for c in commands if 'install' in c]
                self.assertEqual(len(installs), 1)
                self.assertIn(setup.pillow_requirement(), installs[0])
                self.assertIn('--force-reinstall', installs[0])

    def test_ltx_rebuilds_without_stale_wheel_if_color_management_is_missing(self):
        record = {'url': setup.PILLOW_URL, 'archive_info': {'hashes': {'sha256': setup.PILLOW_SHA256}}}
        good = subprocess.CompletedProcess([], 0, stdout=json.dumps([setup.PILLOW_SNAPSHOT, json.dumps(record)]))
        missing = subprocess.CompletedProcess([], 1, stderr="ImportError: _imagingcms")
        with patch.object(sys, 'platform', 'linux'), patch.dict(sys.modules, {'google.colab': object()}), \
                patch.object(Path, 'is_file', lambda path: path.name != 'lcms2.h'), \
                patch.object(setup.shutil, 'which', return_value='/usr/bin/gcc'), \
                patch.object(setup.subprocess, 'run', side_effect=[missing, None, None, None, good, good]) as run:
            setup.prepare_pillow('target-python', require_cms=True)
            setup.prepare_pillow('target-python', require_cms=True)
        probe, update, headers, install, recheck, reuse = [c.args[0] for c in run.call_args_list]
        self.assertIn('ImageCms.createProfile("sRGB")', probe[-1])
        self.assertEqual(probe, recheck)
        self.assertEqual(probe, reuse)
        self.assertEqual(update[:2], ['apt-get', 'update'])
        self.assertIn('liblcms2-dev', headers)
        self.assertIn('--no-cache-dir', install)
        self.assertIn('--config-settings=lcms=enable', install)

    def test_bad_installation_cannot_pass_setup_or_startup(self):
        with patch.object(setup.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1)):
            with self.assertRaisesRegex(RuntimeError, 'verification failed after installation'):
                setup.prepare_pillow('target-python')
        stale = SimpleNamespace(version='13.0.0', read_text=lambda name: None)
        with patch.object(setup.importlib.metadata, 'distribution', return_value=stale):
            with self.assertRaisesRegex(RuntimeError, 'Rerun Colab Step 2'):
                setup.check_pillow()
