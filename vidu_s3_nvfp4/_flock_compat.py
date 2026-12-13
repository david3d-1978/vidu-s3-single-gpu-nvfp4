"""Cross-platform advisory file locking: POSIX flock, no-op fallback elsewhere.

The quant-cache lock only matters when concurrent processes write the same cache.
On non-POSIX platforms the lock degrades to a no-op; single-process runs are safe.
"""
from __future__ import annotations

try:
    import fcntl

    def flock(fd: int, exclusive: bool) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)

    def funlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)

except ImportError:  # Windows and other non-POSIX platforms

    def flock(fd: int, exclusive: bool) -> None:
        return None

    def funlock(fd: int) -> None:
        return None
