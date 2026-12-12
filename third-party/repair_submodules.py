import os
import subprocess
import sys
from pathlib import Path


def git(directory, *args, data=None):
    return subprocess.run(
        ['git', '-C', str(directory), *args], input=data,
        stdout=subprocess.PIPE, check=True,
    ).stdout


def tree(directory):
    for entry in git(directory, 'ls-tree', '-r', '-z', 'HEAD').split(b'\0'):
        if entry:
            metadata, name = entry.split(b'\t', 1)
            mode, kind, oid = metadata.split()
            yield mode, oid, name


def repair(directory, expected):
    head = git(directory, 'rev-parse', 'HEAD').strip()
    if head != expected:
        raise RuntimeError(f'{directory}: expected {expected.decode()}, found {head.decode()}')

    missing = []
    for mode, _, name in tree(directory):
        # Never restore symlinks or nested gitlinks. On Windows a symlink
        # may already be represented by a real directory (HIPRT, etc.).
        if mode not in (b'100644', b'100755'):
            continue
        path = directory / os.fsdecode(name)
        if not os.path.lexists(path):
            missing.append(name)

    if missing:
        print(f'Restoring {len(missing)} missing files in {directory}', flush=True)
        git(directory, '--literal-pathspecs', 'restore', '--source=HEAD', '--worktree',
            '--ignore-skip-worktree-bits', '--pathspec-from-file=-', '--pathspec-file-nul',
            data=b'\0'.join(missing) + b'\0')
        for name in missing:
            if not (directory / os.fsdecode(name)).is_file():
                raise RuntimeError(f'File still missing: {directory / os.fsdecode(name)}')


def pinned_modules(directory):
    return {os.fsdecode(name): oid for mode, oid, name in tree(directory) if mode == b'160000'}


def main(root, modules):
    pins = pinned_modules(root)
    luisa = root / 'third-party/LuisaCompute'
    # Top-level source files are checked, but do not traverse disabled modules.
    repair(luisa, pins['third-party/LuisaCompute'])
    repair(root / 'third-party/OpenUSD', pins['third-party/OpenUSD'])
    pins = pinned_modules(luisa)
    for name in modules:
        repair(luisa / name, pins[name])


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), sys.argv[2:])
