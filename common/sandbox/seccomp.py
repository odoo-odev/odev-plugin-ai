"""The seccomp filter the bwrap sandbox runs under: no typing into the user's terminal.

``TIOCSTI`` pushes characters into a terminal's input as if the user had typed them: on the
terminal the agent shares with the user's shell, a command typed that way runs on the host
when the agent exits, outside the sandbox. Linux 6.2 refuses it unless set otherwise
(``dev.tty.legacy_tiocsti``), older kernels do not. ``TIOCLINUX`` can do the same on a Linux
console. Both fail with ``EPERM`` under this filter; every other call is allowed.

A classic BPF program, written out here rather than built by libseccomp: no new dependency,
and bwrap takes it as it is (``--seccomp FD``).
"""

import platform
import struct


_LD_ABS_W = 0x20  # BPF_LD | BPF_W | BPF_ABS
_JEQ_K = 0x15  # BPF_JMP | BPF_JEQ | BPF_K
_RET_K = 0x06  # BPF_RET | BPF_K

_RET_ALLOW = 0x7FFF0000
_RET_EPERM = 0x00050000 | 1  # SECCOMP_RET_ERRNO | EPERM

_ARCH_X86_64, _IOCTL_X86_64 = 0xC000003E, 16
_ARCH_AARCH64, _IOCTL_AARCH64 = 0xC00000B7, 29

TIOCSTI = 0x5412
TIOCLINUX = 0x541C

# struct seccomp_data: int nr; __u32 arch; __u64 instruction_pointer; __u64 args[6] (little endian).
_NR, _ARCH, _ARG1_LOW = 0, 4, 24


def _ins(code: int, k: int, jt: int = 0, jf: int = 0) -> bytes:
    return struct.pack("<HBBI", code, jt, jf, k)


def supported() -> bool:
    """Whether the filter knows this machine's system calls (x86-64 and arm64 Linux)."""
    return platform.machine() in ("x86_64", "AMD64", "aarch64", "arm64")


def tty_injection_filter() -> bytes:
    """Return the filter, as the ``struct sock_filter`` array bwrap and the kernel read."""
    program = [
        _ins(_LD_ABS_W, _ARCH),  # 0
        _ins(_JEQ_K, _ARCH_X86_64, 0, 2),  # 1: x86-64 -> 2, else -> 4
        _ins(_LD_ABS_W, _NR),  # 2
        _ins(_JEQ_K, _IOCTL_X86_64, 3, 6),  # 3: ioctl -> 7, else -> 10
        _ins(_JEQ_K, _ARCH_AARCH64, 0, 5),  # 4: arm64 -> 5, else -> 10
        _ins(_LD_ABS_W, _NR),  # 5
        _ins(_JEQ_K, _IOCTL_AARCH64, 0, 3),  # 6: ioctl -> 7, else -> 10
        _ins(_LD_ABS_W, _ARG1_LOW),  # 7: the request
        _ins(_JEQ_K, TIOCSTI, 2, 0),  # 8: -> 11
        _ins(_JEQ_K, TIOCLINUX, 1, 0),  # 9: -> 11, else -> 10
        _ins(_RET_K, _RET_ALLOW),  # 10
        _ins(_RET_K, _RET_EPERM),  # 11
    ]
    return b"".join(program)
