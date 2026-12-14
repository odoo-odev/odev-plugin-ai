"""The sandbox's seccomp filter refuses typing into a terminal, and nothing else (audit H10)."""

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
