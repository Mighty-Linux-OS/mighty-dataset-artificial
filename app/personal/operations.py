# SPDX-License-Identifier: GPL-3.0-or-later
"""Cooperative jobs, private process locks and durable file replacement."""
from contextlib import contextmanager
from contextvars import ContextVar
import ctypes
import errno
import fcntl
from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import stat
import tempfile

_JOB = ContextVar('personal_job', default=None)


class Cancelled(RuntimeError):
    pass


@contextmanager
def job(cancel=None, progress=None):
    token = _JOB.set([cancel, progress, None])
    try:
        yield
    finally:
        _JOB.reset(token)


def checkpoint(phase=None):
    current = _JOB.get()
    if current:
        cancel, progress, previous_phase = current
        if cancel is not None and cancel.is_set():
            raise Cancelled('Operation cancelled at a safe checkpoint')
        if phase and progress and phase != previous_phase:
            current[2] = phase
            progress(phase)


@contextmanager
def home_lock(home):
    directory = Path(tempfile.gettempdir()) / f'mighty-personal-locks-{os.getuid()}'
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('Unsafe operation-lock directory')
    name = hashlib.sha256(os.fsencode(Path(home).resolve())).hexdigest()
    fd = os.open(directory / name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another Personal Environment operation is using this home') from None
        yield
    finally:
        os.close(fd)


def locked_home(function):
    signature = inspect.signature(function)

    @wraps(function)
    def wrapped(*args, **kwargs):
        values = signature.bind(*args, **kwargs)
        values.apply_defaults()
        if 'apply' in values.arguments and not values.arguments['apply']:
            return function(*args, **kwargs)
        with home_lock(values.arguments['home']):
            return function(*args, **kwargs)
    return wrapped


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            os.fsync(fd)
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.ENOTSUP):
                raise
    finally:
        os.close(fd)


def atomic_write(destination, data, mode=0o600):
    destination = Path(destination)
    fd, temporary = tempfile.mkstemp(prefix='.mighty-write-', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            os.fchmod(stream.fileno(), mode)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def publish(source, destination):
    """Publish without overwrite. Fall back to exclusive copying on old filesystems."""
    source, destination = Path(source), Path(destination)
    with source.open('rb') as stream:
        os.fsync(stream.fileno())
    if any(b'\0' in os.fsencode(path) for path in (source, destination)):
        raise ValueError('Invalid publication path')
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, 'renameat2', None)
    if rename is not None:
        result = rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1)
        if result == 0:
            sync_directory(destination.parent)
            return
        code = ctypes.get_errno()
        if code not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.EXDEV):
            raise OSError(code, os.strerror(code), str(destination))
    # O_EXCL also protects against concurrent exporters and symbolic links.
    fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, 'wb') as output, source.open('rb') as input_file:
            while chunk := input_file.read(1024 * 1024):
                checkpoint()
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        sync_directory(destination.parent)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def write_record(path, record):
    atomic_write(path, json.dumps(record, ensure_ascii=False, indent=2).encode())
