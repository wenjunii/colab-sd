import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import audit_dependencies as audit
import colab_setup
from audit_dependencies import installed_requirements, validate_report


class DependencyAuditChecks(unittest.TestCase):
    def test_verified_pillow_source_uses_osv_and_published_packages_use_pypi(self):
        pin = f'Pillow @ {colab_setup.PILLOW_URL}#sha256={colab_setup.PILLOW_SHA256}'
        requirements = Path(audit.__file__).with_name('requirements-test.txt').read_text(encoding='utf-8')
        self.assertIn(pin + ' ; sys_platform == "linux"', requirements.splitlines())
        url, digest = colab_setup.pillow_artifact()
        source = {'url': url, 'archive_info': {'hashes': {'sha256': digest}}}
        snapshot = SimpleNamespace(metadata={'Name': 'Pillow'}, version=audit.PILLOW_SNAPSHOT,
                                   read_text=lambda name: json.dumps(source) if name == 'direct_url.json' else None)
        torch = SimpleNamespace(metadata={'Name': 'torch'}, version='2.13.0+cpu')
        with patch.object(audit, 'distributions', return_value=[snapshot, torch]), \
                patch.object(audit, 'audit_group') as group, patch('builtins.print'):
            self.assertEqual(audit.main(), 0)
        self.assertEqual(group.call_args_list, [call({'pillow': audit.PILLOW_SNAPSHOT}, 'osv'),
                                                call({'torch': '2.13.0'}, 'pypi')])

    def test_pillow_snapshot_must_have_the_exact_source_and_digest(self):
        expected, sha256 = colab_setup.pillow_artifact()
        for url, digest in [(None, None), ('https://example.org/other', sha256), (expected, '0' * 64)]:
            metadata = {'url': url, 'archive_info': {'hashes': {'sha256': digest}}}
            snapshot = SimpleNamespace(metadata={'Name': 'Pillow'}, version=audit.PILLOW_SNAPSHOT,
                                       read_text=lambda name: json.dumps(metadata) if url else None)
            with self.subTest(url=url, digest=digest), self.assertRaisesRegex(ValueError, 'Pillow snapshot'):
                installed_requirements([snapshot])

    def test_pillow_advisories_fail_for_both_release_and_snapshot(self):
        for version, service in [('13.0.0', 'pypi'), (audit.PILLOW_SNAPSHOT, 'osv')]:
            report = {'dependencies': [{'name': 'pillow', 'version': version,
                                        'vulns': [{'id': 'CVE-2026-137940'}]}]}
            result = SimpleNamespace(stdout=json.dumps(report), stderr='', returncode=1)
            with self.subTest(version=version), patch.object(audit.subprocess, 'run', return_value=result) as run, \
                    patch.object(audit, 'installed_requirements', return_value={'pillow': version}), \
                    patch('builtins.print') as output:
                self.assertEqual(audit.main(), 1)
                self.assertIn(service, run.call_args.args[0])
                self.assertIn('CVE-2026-137940', output.call_args.args[0])

    def test_official_cpu_build_and_all_transitive_packages_are_audited(self):
        installed = [SimpleNamespace(metadata={'Name': 'torch'}, version='2.13.0+cpu'),
                     SimpleNamespace(metadata={'Name': 'HuggingFace_Hub'}, version='1.33.0')]
        expected = installed_requirements(installed)
        self.assertEqual(expected, {'torch': '2.13.0', 'huggingface-hub': '1.33.0'})
        report = {'dependencies': [{'name': name, 'version': version, 'vulns': []}
                                   for name, version in expected.items()]}
        validate_report(report, expected)

    def test_other_local_builds_and_empty_inventories_do_not_pass(self):
        for name, version in [('torch', '2.13.0+cu130'), ('example', '1.0+custom')]:
            with self.assertRaisesRegex(ValueError, 'unsupported local build'):
                installed_requirements([SimpleNamespace(metadata={'Name': name}, version=version)])
        with self.assertRaisesRegex(ValueError, 'No installed packages'):
            installed_requirements([])

    def test_skipped_missing_or_wrong_version_results_do_not_pass(self):
        for dependencies in [[], [{'name': 'torch', 'skip_reason': 'not found'}],
                             [{'name': 'torch', 'version': '2.5.1', 'vulns': []}]]:
            with self.subTest(dependencies=dependencies), self.assertRaises(ValueError):
                validate_report({'dependencies': dependencies}, {'torch': '2.13.0'})

    def test_a_vulnerability_never_passes_even_with_a_complete_inventory(self):
        report = {'dependencies': [{'name': 'torch', 'version': '2.5.1',
                                    'vulns': [{'id': 'GHSA-53q9-r3pm-6pq6'}]}]}
        with self.assertRaisesRegex(ValueError, 'GHSA-53q9-r3pm-6pq6'):
            validate_report(report, {'torch': '2.5.1'})
