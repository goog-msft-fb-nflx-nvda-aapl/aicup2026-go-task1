"""Copy completed files to and from a mounted persistent directory."""
from hashlib import sha256
from pathlib import Path
import shutil


def digest(path):
    result = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def copy_file(source, target):
    if target.is_file() and digest(source) == digest(target):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, temp)
    temp.replace(target)


def sync(work, backup, files):
    if backup is None:
        return
    for relative in files:
        local = work / relative
        remote = backup / relative
        if local.is_file():
            copy_file(local, remote)
        elif remote.is_file():
            copy_file(remote, local)
