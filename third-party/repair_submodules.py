import os
import subprocess
import sys
from pathlib import Path


def git(directory, *args, data=None):
    return subprocess.run(
        ['git', '-C', str(directory), *args], input=data,
        stdout=subprocess.PIPE, check=True,
    ).stdout


def repair(directory, expected=None):
    head = git(directory, 'rev-parse', 'HEAD').strip().decode('ascii')
    if expected is not None and head != expected:
        raise RuntimeError(f'{directory}: expected {expected}, found {head}')

    missing = []
    children = []
    for entry in git(directory, 'ls-tree', '-r', '-z', 'HEAD').split(b'\0'):
        if not entry:
            continue
        metadata, name = entry.split(b'\t', 1)
        mode, kind, oid = metadata.split()
        path = directory / os.fsdecode(name)
        if mode == b'160000':
            children.append((path, oid.decode('ascii')))
        elif expected is not None and not os.path.lexists(path):
            missing.append(name)

    if missing:
        print(f'Restoring {len(missing)} missing files in {directory}', flush=True)
        git(directory, '--literal-pathspecs', 'restore', '--source=HEAD', '--worktree',
            '--ignore-skip-worktree-bits', '--pathspec-from-file=-', '--pathspec-file-nul',
            data=b'\0'.join(missing) + b'\0')
        for name in missing:
            if not os.path.lexists(directory / os.fsdecode(name)):
                raise RuntimeError(f'File still missing: {directory / os.fsdecode(name)}')

    for path, oid in children:
        repair(path, oid)


if __name__ == '__main__':
    repair(Path(sys.argv[1]).resolve())
