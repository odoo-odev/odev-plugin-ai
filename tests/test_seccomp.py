"""The sandbox's seccomp filter refuses typing into a terminal, and nothing else (audit H10)."""

import struct
import subprocess
import sys
import textwrap

import pytest

from odev.plugins.odev_plugin_ai.common.sandbox import seccomp


# Run in a child: a seccomp filter cannot be removed once installed.
_CHILD = textwrap.dedent(
    """
    import ctypes, fcntl, os, pty, struct, sys, termios

    program = sys.stdin.buffer.read()
    libc = ctypes.CDLL(None, use_errno=True)

    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_char_p)]

    buffer = ctypes.create_string_buffer(program, len(program))
    prog = Prog(len(program) // 8, ctypes.cast(buffer, ctypes.c_char_p))
    assert libc.prctl(38, 1, 0, 0, 0) == 0  # PR_SET_NO_NEW_PRIVS
    if libc.prctl(22, 2, ctypes.byref(prog), 0, 0) != 0:  # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
        print("unsupported", ctypes.get_errno()); sys.exit(0)

    leader, follower = pty.openpty()
    fcntl.ioctl(follower, termios.TIOCGWINSZ, struct.pack("HHHH", 0, 0, 0, 0))  # still allowed
    for name, request in (("TIOCSTI", termios.TIOCSTI), ("TIOCLINUX", 0x541C)):
        try:
            fcntl.ioctl(follower, request, b"x")
        except OSError as e:
            print(name, e.errno)
        else:
            print(name, "allowed")
    print("open", os.path.exists("/"))
    """
)


@pytest.mark.skipif(not sys.platform.startswith("linux") or not seccomp.supported(), reason="Linux x86-64 or arm64")
def test_the_filter_refuses_terminal_injection_only() -> None:
    result = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-I", "-c", _CHILD], input=seccomp.tty_injection_filter(), capture_output=True, check=True
    )
    out = result.stdout.decode()
    if out.startswith("unsupported"):
        pytest.skip("seccomp filters cannot be installed here")
    assert "TIOCSTI 1\n" in out  # EPERM, from the filter whatever the kernel's own setting
    assert "TIOCLINUX 1\n" in out
    assert "open True" in out


def _run(program: bytes, arch: int, nr: int, request: int) -> int:
    """What the filter answers to one call: a small reading of its instructions, jumps forward only."""
    data = struct.pack("<iIQ6Q", nr, arch, 0, 0, request, 0, 0, 0, 0)
    steps = [struct.unpack("<HBBI", program[i : i + 8]) for i in range(0, len(program), 8)]
    i = accumulator = 0
    while True:
        code, jt, jf, k = steps[i]
        i += 1
        if code == 0x20:  # noqa: PLR2004 - load
            accumulator = struct.unpack_from("<I", data, k)[0]
        elif code == 0x15:  # noqa: PLR2004 - equal
            i += jt if accumulator == k else jf
        elif code == 0x35:  # noqa: PLR2004 - greater or equal
            i += jt if accumulator >= k else jf
        else:
            return k


X86_64, AARCH64, I386, ARM = 0xC000003E, 0xC00000B7, 0x40000003, 0x40000028
ALLOW, EPERM = 0x7FFF0000, 0x00050001


@pytest.mark.parametrize(
    ("arch", "ioctl"),
    [(X86_64, 16), (AARCH64, 29), (I386, 54), (ARM, 54)],
)
def test_every_set_of_system_calls_is_filtered(arch: int, ioctl: int) -> None:
    """A 64-bit program making a 32-bit call (`int 0x80`) gets the same answer."""
    program = seccomp.tty_injection_filter()
    assert _run(program, arch, ioctl, seccomp.TIOCSTI) == EPERM
    assert _run(program, arch, ioctl, seccomp.TIOCLINUX) == EPERM
    assert _run(program, arch, ioctl, 0x5413) == ALLOW  # TIOCGWINSZ
    assert _run(program, arch, ioctl + 1, seccomp.TIOCSTI) == ALLOW  # another call, same number as argument


def test_calls_the_filter_cannot_read_are_refused() -> None:
    program = seccomp.tty_injection_filter()
    assert _run(program, X86_64, 0x40000000 | 514, seccomp.TIOCSTI) == EPERM  # x32's ioctl
    assert _run(program, 0xC00000F3, 29, 0) == EPERM  # another machine's calls (riscv64)
