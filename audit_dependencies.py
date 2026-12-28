"""Audit the installed CPU environment, including official Torch +cpu wheels."""
from importlib.metadata import distributions
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from packaging.utils import canonicalize_name
from packaging.version import Version


# PyPI cannot look up unreleased builds. Only route this verified snapshot
# to OSV, which accepts an exact package version without a PyPI release.
PILLOW_SNAPSHOT = '13.1.0.dev0'
PILLOW_URL = 'https://codeload.github.com/python-pillow/Pillow/tar.gz/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08'
PILLOW_SHA256 = 'df52016021bf423b62e56a09d5feb303d3ff429c320df4b2dbe7dff6bff25e05'


def verify_pillow_source(dist):
    source = json.loads(dist.read_text('direct_url.json') or '{}')
    try:
        url = source['url']
        digest = source['archive_info']['hashes']['sha256']
    except (KeyError, TypeError) as exc:
        raise ValueError('Missing Pillow snapshot provenance') from exc
    if url != PILLOW_URL or digest != PILLOW_SHA256:
        raise ValueError('Pillow snapshot does not match the pinned upstream fix')


def installed_requirements(installed=None):
    requirements = {}
    for dist in distributions() if installed is None else installed:
        name = canonicalize_name(dist.metadata['Name'])
        version = Version(dist.version)
        if name == 'pillow' and str(version) == PILLOW_SNAPSHOT:
            verify_pillow_source(dist)
        if name == 'torch' and version.local == 'cpu':
            version = Version(version.public)
        elif version.local:
            raise ValueError(f'Cannot audit unsupported local build: {name}=={version}')
        requirements[name] = str(version)
    if not requirements:
        raise ValueError('No installed packages found to audit')
    return requirements


def validate_report(report, expected):
    dependencies = report['dependencies']
    actual = {canonicalize_name(dep['name']) for dep in dependencies}
    if actual != set(expected):
        raise ValueError('Audit results do not cover the installed package inventory')
    for dep in dependencies:
        name = canonicalize_name(dep['name'])
        if 'skip_reason' in dep:
            raise ValueError(f"Audit skipped {name}: {dep['skip_reason']}")
        if Version(dep['version']) != Version(expected[name]):
            raise ValueError(f'Audit returned a different version for {name}')
        if dep['vulns']:
            identifiers = ', '.join(vuln['id'] for vuln in dep['vulns'])
            raise ValueError(f"{name}=={dep['version']}: {identifiers}")


def audit_group(requirements, service):
    with tempfile.TemporaryDirectory(prefix='colab-sd-audit-') as directory:
        inventory = Path(directory) / 'requirements.txt'
        inventory.write_text(''.join(f'{name}=={version}\n' for name, version in sorted(requirements.items())),
                             encoding='utf-8')
        result = subprocess.run(
            [sys.executable, '-m', 'pip_audit', '--requirement', str(inventory),
             '--vulnerability-service', service, '--no-deps', '--disable-pip', '--format', 'json'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300)
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    validate_report(json.loads(result.stdout), requirements)
    if result.returncode:
        raise ValueError(f'pip-audit ({service}) failed with exit code {result.returncode}')


def main():
    try:
        requirements = installed_requirements()
        published = requirements.copy()
        if published.get('pillow') == PILLOW_SNAPSHOT:
            print(f'Auditing verified Pillow {PILLOW_SNAPSHOT} with OSV.')
            audit_group({'pillow': published.pop('pillow')}, 'osv')
        if published:
            audit_group(published, 'pypi')
        print(f'Audited all {len(requirements)} installed packages, including the Torch CPU base release.')
        return 0
    except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as error:
        print(f'Dependency audit failed: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
