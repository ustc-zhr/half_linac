"""Portable ZIP packages containing exact run files and their external dependencies.

Unzip and open the run/ directory. Original manifests remain byte-for-byte intact;
run-package.json inventories every packaged file and locates external image objects.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile

from half_linac.src.shared.runtime_state import read_runtime_state, write_runtime_state
from half_linac.src.shared.digital_shadow.session import file_digest


def seal_run(directory, **metadata):
    """Seal a private VM directory after its computation has completed."""
    directory = Path(directory)
    artifacts = {p.relative_to(directory).as_posix(): file_digest(p)
                 for p in sorted(directory.rglob('*'))
                 if p.is_file() and p != directory / 'manifest.json' and not p.name.endswith('.lock')}
    write_runtime_state(directory / 'manifest.json',
                        dict(schema='vm_tracking_run_v1', artifacts=artifacts, **metadata))


def _inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Archive path escapes its directory: {name}')
    return path


def resolve_upstream(directory, dependency):
    """Locate a dependency in its original location or a relocated ZIP package."""
    root = Path(directory).resolve()
    source = Path(dependency['directory']).resolve()
    for ancestor in (root, *root.parents):
        marker = ancestor / 'run-package.json'
        if marker.is_file():
            origins = read_runtime_state(marker).get('origins', {})
            location = next((name for name, origin in origins.items() if origin == str(source)), None)
            if location:
                source = _inside(ancestor, location)
            break
    if file_digest(source / 'manifest.json') != dependency['manifest_sha256']:
        raise ValueError(f'Upstream archive changed: {source}')
    return source


def export_run(directory, destination):
    """Export a completed archive atomically, checking manifest hashes while copying.

No solver or PV access. Missing/corrupt dependencies fail the export, leaving an
existing destination intact. External software installations are not collected;
engine copies already present in a run remain part of that run.
"""
    root, destination = Path(directory).resolve(), Path(destination).resolve()
    manifest = read_runtime_state(root / 'manifest.json')
    if manifest.get('status') in (None, 'running', 'pending'):
        raise ValueError('Select a finished run before exporting')
    roots = {'run': root}
    declared_origins = {}
    for index, dependency in enumerate(manifest.get('upstream_runs', [])):
        source = Path(dependency['directory']).resolve()
        prefix = f'dependencies/{index + 1}'
        declared_origins[prefix] = str(source)
        source = resolve_upstream(root, dependency)
        roots[prefix] = source
    if any(destination.is_relative_to(source) for source in roots.values()):
        raise ValueError('Choose an export destination outside the source run')
    inventory, expected, images, origins = {}, {}, {}, {}
    for prefix, source in roots.items():
        origins[prefix] = declared_origins.get(prefix, str(source))
        for path in sorted(source.rglob('*')):
            if path.is_symlink():
                raise ValueError(f'Run contains an unresolved symbolic link: {path}')
            if not path.is_file() or path.name.endswith('.lock'):
                continue
            relative = f'{prefix}/{path.relative_to(source).as_posix()}'
            inventory[relative] = path
            if path.name == 'manifest.json':
                raw = path.read_bytes()
                record = json.loads(raw)
                sha = hashlib.sha256(raw).hexdigest()
                if path in expected and expected[path] != sha:
                    raise ValueError(f'Archive integrity check failed: {path}')
                expected[path] = sha
                if record.get('status') in ('running', 'pending'):
                    raise ValueError(f'Run is still being written: {path}')
                for name, sha in record.get('artifacts', {}).items():
                    artifact = _inside(path.parent, name)
                    if not artifact.is_file():
                        raise ValueError(f'Missing run artifact: {artifact}')
                    if artifact in expected and expected[artifact] != sha:
                        raise ValueError(f'Conflicting artifact checksums: {artifact}')
                    expected[artifact] = sha
            if path.name == 'image_index.json':
                bundle = relocated_images(path.parent, read_runtime_state(path))
                images[relative] = 'images'
                for frame in bundle['frames']:
                    for ref in (frame.get('object'), frame.get('background', {}).get('object')):
                        if not ref:
                            continue
                        key = ref['sha256']
                        if len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
                            raise ValueError('Invalid image object key')
                        obj = Path(bundle['store_root']) / f'{key}.npz'
                        target = f'images/{key}.npz'
                        if target in inventory and expected[inventory[target]] != ref['file_sha256']:
                            raise ValueError('Conflicting image checksums')
                        inventory[target] = obj
                        expected[obj] = ref['file_sha256']
    if not set(expected).issubset(set(inventory.values())):
        raise ValueError('Manifest references an artifact outside the exported inventory')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix='.zip', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        records = {}
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as package:
            for name, source in inventory.items():
                before = source.stat()
                digest, size = hashlib.sha256(), 0
                with source.open('rb') as reader, package.open(name, 'w', force_zip64=True) as writer:
                    for block in iter(lambda: reader.read(1024 * 1024), b''):
                        writer.write(block)
                        digest.update(block)
                        size += len(block)
                after = source.stat()
                sha = digest.hexdigest()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f'Run changed during export: {source}')
                if source in expected and sha != expected[source]:
                    raise ValueError(f'Archive integrity check failed: {source}')
                records[name] = {'sha256': sha, 'bytes': size}
            package.writestr('run-package.json', json.dumps(dict(
                schema='beam_run_package_v1', entry='run', files=records, images=images, origins=origins), indent=2))
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def relocated_images(directory, bundle):
    """Resolve bundled objects without rewriting the checksummed source image index."""
    directory = Path(directory).resolve()
    for root in (directory, *directory.parents):
        marker = root / 'run-package.json'
        if not marker.is_file():
            continue
        package = read_runtime_state(marker)
        relative = (directory / 'image_index.json').relative_to(root).as_posix()
        location = package.get('images', {}).get(relative)
        if location:
            return {**bundle, 'store_root': str(_inside(root, location))}
        break
    return bundle


def verify_package(directory):
    """Verify an extracted package without launching either engine."""
    root = Path(directory).resolve()
    package = read_runtime_state(root / 'run-package.json')
    if package.get('schema') != 'beam_run_package_v1':
        raise ValueError('Unsupported run package')
    for name, record in package['files'].items():
        path = _inside(root, name)
        if path.stat().st_size != record['bytes'] or file_digest(path) != record['sha256']:
            raise ValueError(f'Package integrity check failed: {name}')
    return _inside(root, package['entry'])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Export or verify an offline run package')
    commands = parser.add_subparsers(dest='command', required=True)
    export = commands.add_parser('export')
    export.add_argument('run')
    export.add_argument('destination')
    verify = commands.add_parser('verify')
    verify.add_argument('directory', help='Extracted package containing run-package.json')
    args = parser.parse_args()
    print(export_run(args.run, args.destination) if args.command == 'export' else verify_package(args.directory))
