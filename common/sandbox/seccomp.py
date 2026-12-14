"""The seccomp filter the bwrap sandbox runs under: no typing into the user's terminal.

``TIOCSTI`` pushes characters into a terminal's input as if the user had typed them: on the
terminal the agent shares with the user's shell, a command typed that way runs on the host
when the agent exits, outside the sandbox. Linux 6.2 refuses it unless set otherwise
(``dev.tty.legacy_tiocsti``), older kernels do not. ``TIOCLINUX`` can do the same on a Linux
console. Both fail with ``EPERM`` under this filter, whichever set of system calls the program
uses (64-bit, 32-bit, x32); every other call is allowed.

A classic BPF program, written out here rather than built by libseccomp: no new dependency,
and bwrap takes it as it is (``--seccomp FD``).
"""

import platform
import struct


_LD_ABS_W = 0x20  # BPF_LD | BPF_W | BPF_ABS
_JEQ_K = 0x15  # BPF_JMP | BPF_JEQ | BPF_K
_JGE_K = 0x35  # BPF_JMP | BPF_JGE | BPF_K
_RET_K = 0x06  # BPF_RET | BPF_K

_RET_ALLOW = 0x7FFF0000
_RET_EPERM = 0x00050000 | 1  # SECCOMP_RET_ERRNO | EPERM

# A machine runs more than one set of system calls: a 64-bit program can make a 32-bit call
# (`int 0x80`), whose ioctl has another number. Each set the kernel may accept is listed.
_ARCH_X86_64, _IOCTL_X86_64 = 0xC000003E, 16
_ARCH_AARCH64, _IOCTL_AARCH64 = 0xC00000B7, 29
_ARCH_I386, _ARCH_ARM, _IOCTL_32 = 0x40000003, 0x40000028, 54
_X32_BIT = 0x40000000  # x32 calls come as x86-64 with this bit set: nothing here uses them

TIOCSTI = 0x5412
TIOCLINUX = 0x541C

# struct seccomp_data: int nr; __u32 arch; __u64 instruction_pointer; __u64 args[6] (little endian).
_NR, _ARCH, _ARG1_LOW = 0, 4, 24

_Step = tuple[int, int, str | None, str | None]
"""One instruction: its code, its value, and the labels it jumps to when true and when false."""


def _assemble(steps: list[tuple[str | None, _Step]]) -> bytes:
    """Turn labelled instructions into the program: a jump is the distance to its label."""
    at = {label: i for i, (label, _step) in enumerate(steps) if label}
    out = []
    for i, (_label, (code, k, jt, jf)) in enumerate(steps):
        out.append(struct.pack("<HBBI", code, at[jt] - i - 1 if jt else 0, at[jf] - i - 1 if jf else 0, k))
    return b"".join(out)


def supported() -> bool:
    """Whether the filter knows this machine's system calls (x86-64 and arm64 Linux)."""
    return platform.machine() in ("x86_64", "AMD64", "aarch64", "arm64")


def tty_injection_filter() -> bytes:
    """Return the filter, as the ``struct sock_filter`` array bwrap and the kernel read.

    A call made in a set of system calls not listed here is refused whole: allowing what the
    filter cannot read would let the ioctl through under another number.
    """
    steps: list[tuple[str | None, _Step]] = [
        (None, (_LD_ABS_W, _ARCH, None, None)),
        (None, (_JEQ_K, _ARCH_X86_64, "x86_64", None)),
        (None, (_JEQ_K, _ARCH_AARCH64, "aarch64", None)),
        (None, (_JEQ_K, _ARCH_I386, "32bit", None)),
        (None, (_JEQ_K, _ARCH_ARM, "32bit", "refuse")),
        ("x86_64", (_LD_ABS_W, _NR, None, None)),
        (None, (_JGE_K, _X32_BIT, "refuse", None)),
        (None, (_JEQ_K, _IOCTL_X86_64, "request", "allow")),
        ("aarch64", (_LD_ABS_W, _NR, None, None)),
        (None, (_JEQ_K, _IOCTL_AARCH64, "request", "allow")),
        ("32bit", (_LD_ABS_W, _NR, None, None)),
        (None, (_JEQ_K, _IOCTL_32, "request", "allow")),
        ("request", (_LD_ABS_W, _ARG1_LOW, None, None)),
        (None, (_JEQ_K, TIOCSTI, "refuse", None)),
        (None, (_JEQ_K, TIOCLINUX, "refuse", None)),
        ("allow", (_RET_K, _RET_ALLOW, None, None)),
        ("refuse", (_RET_K, _RET_EPERM, None, None)),
    ]
    return _assemble(steps)
