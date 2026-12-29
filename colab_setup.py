"""Colab setup source embedded into the generated notebook."""
from contextlib import contextmanager
import os
import json
import importlib.metadata
import importlib.util
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from urllib.parse import urlsplit

PILLOW_SNAPSHOT = '13.1.0.dev0'
PILLOW_PIN = 'pillow==' + PILLOW_SNAPSHOT
PILLOW_URL = 'https://codeload.github.com/python-pillow/Pillow/tar.gz/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08'
PILLOW_SHA256 = 'df52016021bf423b62e56a09d5feb303d3ff429c320df4b2dbe7dff6bff25e05'
PILLOW_WINDOWS = {
    '311': '0e732efc4b56c66539d3de6bea705b417ebacad75e8da0a52e1506ebe0652b0a',
    '313': '658a078c8b91c2576b6f35bc3130923de318cfe492522f04995ce1975841e2ba',
}
UPSTREAM_REVISION = 'b623251dc055e1fd858d53509aa43e09dfc5cdc0'
CORE_DEPENDENCIES = (
    'diffusers==0.24.0', 'transformers==4.39.3',
    'huggingface-hub==0.25.2', 'accelerate==0.30.1',
    'fastapi', 'uvicorn', 'websockets', 'python-multipart',
    'opencv-python-headless', PILLOW_PIN,
    'aiortc==1.17.2', 'av==17.1.0',
)
DEFAULT_DRIVE_MODEL_FOLDER = 'StreamDiffusion/models'
MODEL_CACHE_VARIABLES = ('HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE')
SD_TURBO = ('stabilityai/sd-turbo', 'b261bac6fd2cf515557d5d0707481eafa0485ec2')
SDXL_TURBO = ('stabilityai/sdxl-turbo', '71153311d3dbb46851df1931d3ca6e939de83304')
TAESD = ('madebyollin/taesd', '614f76814bbe30edbe2e627ace1c2234c81a2c0e')
TAESDXL = ('madebyollin/taesdxl', 'b20258aaef75ef61e659c1e0f14f251cf0ad153e')
TINY_VAE_FILES = ('config.json', 'diffusion_pytorch_model.safetensors')


def pip_cache_arguments(default_no_cache=True):
    """Reuse package downloads only when this project selected a persistent cache."""
    cache = os.environ.get('BRIDGE_PIP_CACHE_DIR')
    if cache:
        return ['--cache-dir', str(Path(cache).expanduser().resolve())]
    return ['--no-cache-dir'] if default_no_cache else []


def pillow_artifact():
    """Resolve the build for the interpreter performing setup."""
    if sys.platform == 'linux':
        return PILLOW_URL, PILLOW_SHA256
    abi = f'{sys.version_info.major}{sys.version_info.minor}'
    if sys.platform != 'win32' or abi not in PILLOW_WINDOWS:
        raise RuntimeError('Use Linux or 64-bit Windows CPython 3.11 or 3.13 for this Pillow build.')
    wheel = f'pillow-{PILLOW_SNAPSHOT}-cp{abi}-cp{abi}-win_amd64.whl'
    return (Path(__file__).resolve().parent / 'vendor' / 'pillow' / wheel).as_uri(), PILLOW_WINDOWS[abi]


def pillow_requirement():
    url, digest = pillow_artifact()
    return f'Pillow @ {url}#sha256={digest}'


def verify_pillow_source(version, record):
    """Check the pip installation record. Older builds can share the same dev version."""
    if version != PILLOW_SNAPSHOT:
        raise ValueError(f'Expected patched Pillow {PILLOW_SNAPSHOT}, found {version}')
    source = json.loads(record or '{}')
    try:
        url = source['url']
        digest = source['archive_info']['hashes']['sha256']
    except (KeyError, TypeError) as exc:
        raise ValueError('Missing Pillow snapshot provenance') from exc
    expected, sha256 = pillow_artifact()
    # Pip records relative requirements and absolute wheel paths differently.
    # The digest fixes the complete file, including the native extension.
    if sys.platform == 'win32' and isinstance(url, str):
        parsed = urlsplit(url)
        matches = (parsed.scheme == 'file' and not parsed.netloc
                   and parsed.path.rsplit('/', 1)[-1] == expected.rsplit('/', 1)[-1])
    else:
        matches = url == expected
    if not matches or digest != sha256:
        raise ValueError('Pillow snapshot does not match the pinned upstream fix')


def check_pillow():
    """Validate the actual server interpreter before loading models."""
    try:
        dist = importlib.metadata.distribution('Pillow')
        verify_pillow_source(dist.version, dist.read_text('direct_url.json'))
    except (importlib.metadata.PackageNotFoundError, ValueError) as exc:
        raise RuntimeError('Pillow verification failed. Rerun Colab Step 2 or workstation setup '
                           'for the selected backend before starting the server.') from exc


def prepare_pillow(python, environment=None, *, require_cms=False):
    """Check the target environment independently of the notebook kernel and setup marker."""
    executable = str(python)
    # LTX creates an sRGB profile when importing its media decoder. Pillow can
    # otherwise install successfully without building the Little CMS extension.
    cms_probe = 'from PIL import ImageCms; ImageCms.createProfile("sRGB"); ' if require_cms else ''
    probe = [executable, '-I', '-B', '-c',
             'import importlib.metadata as m, json; '
             'd = m.distribution("Pillow"); '
             f'{cms_probe}print(json.dumps([d.version, d.read_text("direct_url.json")]))']

    def ready():
        result = subprocess.run(probe, capture_output=True, text=True, env=environment)
        if result.returncode:
            return False
        try:
            version, record = json.loads(result.stdout)
            verify_pillow_source(version, record)
            return True
        except (ValueError, TypeError):
            return False

    if ready():
        return
    if sys.platform == 'linux' and 'google.colab' in sys.modules:
        # Colab VMs vary. Never install OS packages on a workstation.
        headers = {'jpeglib.h': 'libjpeg-dev', 'zlib.h': 'zlib1g-dev', 'webp/encode.h': 'libwebp-dev'}
        if require_cms:
            headers['lcms2.h'] = 'liblcms2-dev'
        if not all((Path('/usr/include') / name).is_file() for name in headers) or not shutil.which('gcc'):
            subprocess.run(['apt-get', 'update', '-qq'], check=True)
            subprocess.run(['apt-get', 'install', '-y', '--no-install-recommends', 'build-essential',
                            *headers.values()], check=True)
    build_args = pip_cache_arguments()
    if require_cms and sys.platform == 'linux':
        # A cached wheel built before the headers were installed may lack CMS.
        build_args = ['--no-cache-dir', '--config-settings=lcms=enable']
    print('Installing verified Pillow build for the selected Python environment.', flush=True)
    subprocess.run([executable, '-m', 'pip', 'install', *build_args, '--no-deps',
                    '--force-reinstall', '--index-url', 'https://pypi.org/simple', pillow_requirement()],
                   env=environment, check=True)
    if not ready():
        raise RuntimeError('Pillow verification failed after installation. Check the active Python environment.')


def model_cache_arguments():
    cache = os.environ.get('HF_HUB_CACHE')
    return {'cache_dir': cache} if cache else {}


def _resolve_snapshot_files(snapshot, repo, revision, files):
    from krea_weights import InvalidCheckpoint, resolve_cached_file
    resolved = {}
    total = 0
    missing = []
    entries = files.items() if isinstance(files, dict) else ((name, None) for name in files)
    for name, expected in entries:
        candidate = snapshot / name
        if not candidate.absolute().is_relative_to(snapshot) or '..' in Path(name).parts or Path(name).is_absolute():
            raise ValueError('Model filename escaped its snapshot')
        try:
            candidate = resolve_cached_file(candidate, snapshot, repo, revision)
            size = candidate.stat().st_size
            if (not candidate.is_file() or (expected is None and size == 0)
                    or (expected is not None and size != expected[0])):
                raise InvalidCheckpoint('missing or wrong-sized cached file')
            resolved[name] = candidate
            total += size
        except (OSError, InvalidCheckpoint):
            missing.append(name)
    return resolved, missing, total


def _cached_model_files(repo, revision, files):
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo) or not re.fullmatch(r'[a-f0-9]{40}', revision):
        raise ValueError('Local model reuse requires a pinned repository/revision')
    cache = os.environ.get('HF_HUB_CACHE') or os.environ.get('HUGGINGFACE_HUB_CACHE')
    if not cache:
        default_home = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache') / 'huggingface'
        cache = Path(os.environ.get('HF_HOME') or default_home) / 'hub'
    snapshot = Path(cache).expanduser().resolve() / ('models--' + repo.replace('/', '--')) / 'snapshots' / revision
    if not snapshot.is_dir():
        print(f'[models] {repo}: pinned snapshot not cached at {snapshot}; using the normal download path.', flush=True)
        return None
    resolved, missing, total = _resolve_snapshot_files(snapshot, repo, revision, files)
    if missing:
        print(f'[models] {repo}: {len(missing)} required file(s) missing/incomplete; existing cached files are kept.', flush=True)
        return None
    print(f'[models] Reusing {repo} from {snapshot} ({total / 1024**3:.2f} GiB); no Hub download requested.', flush=True)
    return snapshot, resolved


def cached_model_snapshot(repo, revision, files):
    """Find a complete pinned snapshot for loaders that stage and validate its files."""
    found = _cached_model_files(repo, revision, files)
    return str(found[0]) if found is not None else None


@contextmanager
def model_load_source(repo, revision, files, *, download=False):
    """Give eager loaders a readable directory or let them fetch absent snapshots."""
    cached = _cached_model_files(repo, revision, files)
    if cached is not None:
        snapshot, resolved = cached
    elif download:
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(repo, revision=revision, allow_patterns=list(files),
                                          **model_cache_arguments())).resolve()
        resolved, missing, _ = _resolve_snapshot_files(snapshot, repo, revision, files)
        if missing:
            raise RuntimeError(f'{repo} snapshot is incomplete or unreadable: {", ".join(missing)}. '
                               'Check the configured model cache and Drive mount.')
    else:
        yield repo
        return

    # Native symlinks already point to the payload. An older Drive text link
    # is a regular file with a blob path as its contents, so eager loaders
    # need a readable directory with the same filenames.
    if all((snapshot / name).resolve() == source for name, source in resolved.items()):
        yield str(snapshot)
        return
    temp_root = Path(tempfile.gettempdir()).resolve()
    with tempfile.TemporaryDirectory(prefix='bridge-model-view-', dir=temp_root) as directory:
        view = Path(directory).resolve()
        if view.parent != temp_root:
            raise RuntimeError('Model view resolved outside its temporary directory')
        for name, source in resolved.items():
            link = view / name
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(source)
            except OSError as exc:
                raise RuntimeError(f'Unable to link the older Drive cache for {repo}. '
                                   'Load it on Colab or use a workstation cache with regular model files.') from exc
        print(f'[models] Opened readable links for {repo}; loading from the existing cache.', flush=True)
        yield str(view)


def turbo_model_files(*, xl=False, fp16=False):
    """Files used by the pinned Turbo pipelines and their text encoders."""
    variant = '.fp16' if fp16 else ''
    files = ['model_index.json', 'scheduler/scheduler_config.json']
    for component in ('unet', 'vae'):
        files.extend((f'{component}/config.json', f'{component}/diffusion_pytorch_model{variant}.safetensors'))
    encoder_suffixes = ('', '_2') if xl else ('',)
    for suffix in encoder_suffixes:
        encoder, tokenizer = 'text_encoder' + suffix, 'tokenizer' + suffix
        files.extend((f'{encoder}/config.json', f'{encoder}/model{variant}.safetensors'))
        files.extend(f'{tokenizer}/{name}' for name in ('special_tokens_map.json', 'tokenizer_config.json',
                                                       'vocab.json', 'merges.txt'))
    return files


def core_packages_ready(root):
    """Verify installed versions and the editable source before skipping pip."""
    try:
        for requirement in CORE_DEPENDENCIES:
            name, _, expected = requirement.partition('==')
            if expected and importlib.metadata.version(name) != expected:
                return False
            if not expected:
                importlib.metadata.version(name)
            modules = {'huggingface-hub': ('huggingface_hub',), 'opencv-python-headless': ('cv2',),
                       'pillow': ('PIL',), 'python-multipart': ('python_multipart', 'multipart')}.get(
                           name, (name.replace('-', '_'),))
            if not any((spec := importlib.util.find_spec(module)) is not None
                       and spec.origin and Path(spec.origin).is_file() for module in modules):
                return False
        direct = json.loads(importlib.metadata.distribution('streamdiffusion').read_text('direct_url.json') or '{}')
        if direct.get('url') != Path(root).as_uri() or direct.get('dir_info', {}).get('editable') is not True:
            return False
        try:
            importlib.metadata.version('peft')
            return False  # Legacy Diffusers is incompatible with this extra.
        except importlib.metadata.PackageNotFoundError:
            return True
    except (importlib.metadata.PackageNotFoundError, ValueError, TypeError):
        return False


def configure_model_cache(use_google_drive=False, drive_folder=DEFAULT_DRIVE_MODEL_FOLDER,
                          mount_point='/content/drive', local_cache=None):
    """Select model storage before launching the server's fresh Python process."""
    if use_google_drive:
        folder = Path(drive_folder)
        if not str(drive_folder).strip() or not folder.parts or folder.is_absolute() or '..' in folder.parts:
            raise ValueError('Drive model folder must be a relative folder inside MyDrive, without ..')
        from google.colab import drive
        drive.mount(str(mount_point))
        my_drive = (Path(mount_point) / 'MyDrive').resolve()
        if not my_drive.is_dir():
            raise RuntimeError('Google Drive is not mounted. Authorize Drive access and rerun setup.')
        cache = (my_drive / folder).resolve()
        if not cache.is_relative_to(my_drive) or cache == my_drive:
            raise ValueError('Choose a dedicated model cache folder inside MyDrive.')
    else:
        cache = Path(local_cache or Path.home() / '.cache' / 'huggingface' / 'hub').expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    # Fail visibly on a disconnected/read-only/full Drive instead of claiming
    # persistence while downloading models into the temporary VM filesystem.
    with tempfile.NamedTemporaryFile(prefix='.bridge-cache-check-', dir=cache) as probe:
        probe.write(b'model-cache-write-check')
        probe.flush()
    package_cache = None
    if use_google_drive:
        package_cache = (cache.parent / '.bridge-packages' / 'pip-cache').resolve()
        if not package_cache.is_relative_to(my_drive):
            raise ValueError('Package cache must remain inside MyDrive.')
        package_cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(prefix='.bridge-cache-check-', dir=package_cache) as probe:
            probe.write(b'package-cache-write-check')
            probe.flush()
    for variable in MODEL_CACHE_VARIABLES:
        os.environ[variable] = str(cache)
    if package_cache:
        os.environ['BRIDGE_PIP_CACHE_DIR'] = str(package_cache)
    else:
        os.environ.pop('BRIDGE_PIP_CACHE_DIR', None)
    # Leave HF_HOME and HF_TOKEN_PATH alone: model persistence does not require
    # moving authentication tokens into the user's Drive model folder.
    location = 'Google Drive (persistent)' if use_google_drive else 'runtime disk (temporary)'
    print(f'Model cache: {cache} [{location}]', flush=True)
    repositories = sum(path.is_dir() for path in cache.glob('models--*'))
    print(f'Saved model repositories in this folder: {repositories} (required files are checked when loaded).', flush=True)
    if use_google_drive:
        print('Existing cached weights are reused. Missing or updated model files download here on first use.', flush=True)
        print(f'Package download cache: {package_cache} [Google Drive (persistent)]', flush=True)
        print('Fresh VMs still install packages locally, copy staged models from Drive, and load models into GPU memory.', flush=True)
        if not repositories:
            print('This cache folder has no saved Hub repositories yet. If you cached models before, keep that same DRIVE_MODEL_FOLDER.', flush=True)
    else:
        print('Drive persistence is OFF: model/package files on this VM are lost when the runtime is deleted.', flush=True)
    return cache


def checkout_streamdiffusion(root):
    root = Path(root).resolve()
    if not root.exists():
        subprocess.run(['git', 'clone', 'https://github.com/cumulo-autumn/StreamDiffusion.git', str(root)], check=True)
    git = ['git', '-C', str(root)]
    worktree = subprocess.run([*git, 'rev-parse', '--show-toplevel'], capture_output=True, encoding='utf-8')
    if worktree.returncode != 0 or Path(worktree.stdout.rstrip('\r\n')).resolve() != root:
        raise RuntimeError(f'StreamDiffusion source folder must be its own Git checkout: {root}')
    available = subprocess.run([*git, 'cat-file', '-e', f'{UPSTREAM_REVISION}^{{commit}}'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if available.returncode != 0:
        subprocess.run([*git, 'fetch', '--depth', '1', 'origin', UPSTREAM_REVISION], check=True)
    else:
        print('StreamDiffusion source: reusing the pinned revision on disk.', flush=True)
    subprocess.run([*git, 'checkout', '--detach', UPSTREAM_REVISION], check=True)


def setup_environment(root='/content/StreamDiffusion', use_google_drive=False,
                      drive_model_folder=DEFAULT_DRIVE_MODEL_FOLDER):
    if platform.system() != 'Linux':
        raise RuntimeError('This setup targets Google Colab Linux GPU runtimes.')
    configure_model_cache(use_google_drive, drive_model_folder)
    root = Path(root).resolve()
    checkout_streamdiffusion(root)
    os.chdir(root)
    prepare_pillow(sys.executable)
    # Resolve the editable package and compatibility pins together so a later
    # install cannot silently undo earlier transformer/hub constraints.
    marker = root / '.bridge-installed.json'
    signature = {'managed_by': 'colab-sd', 'revision': UPSTREAM_REVISION,
                 'python': list(sys.version_info[:2]), 'dependencies': list(CORE_DEPENDENCIES)}
    try:
        reusable = json.loads(marker.read_text(encoding='utf-8')) == signature and core_packages_ready(root)
    except (OSError, ValueError):
        reusable = False
    if reusable:
        print('StreamDiffusion setup: reusing the installed packages on this VM.', flush=True)
    else:
        print('StreamDiffusion setup: installing packages on this VM; compatible cached downloads are reused.', flush=True)
        subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', 'peft'], check=True)
        subprocess.run([sys.executable, '-m', 'pip', 'install', *pip_cache_arguments(False),
                        '-q', '-e', '.', *CORE_DEPENDENCIES], check=True)
        marker.write_text(json.dumps(signature, indent=2) + '\n', encoding='utf-8')
    target = root / 'cloudflared'
    if not target.exists():
        temporary = root / 'cloudflared.download'
        try:
            urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    target.chmod(0o755)
    print('Setup complete. StreamDiffusion revision:', UPSTREAM_REVISION)
    print('Run the next cell to write the bridge server and helpers.')
    return root


if __name__ == '__main__':
    # Colab's generated setup cell defines these form values above this source.
    # Importing this module for workstation setup never mounts Drive.
    setup_environment(use_google_drive=globals().get('USE_GOOGLE_DRIVE', False),
                      drive_model_folder=globals().get('DRIVE_MODEL_FOLDER', DEFAULT_DRIVE_MODEL_FOLDER))
