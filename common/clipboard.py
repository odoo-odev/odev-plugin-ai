"""The clipboard Odesk relays into the Linux sandbox, which no longer reaches the display.

Odesk hands a folder of its own with ``--clipboard``. odev writes ``xclip``, ``wl-paste`` and
``xsel`` stand-ins into its ``bin``, first on the sandbox's PATH, and mounts the folder read-only.
When the user pastes an image (Ctrl+V, Paste), Odesk saves it as ``image.png`` in that folder for
a few seconds, then sends Ctrl+V: the agent (Claude Code asks ``xclip``/``wl-paste``) reads the
image the user pasted, and nothing else of the clipboard; text reaches it as typed input, and
a copy it asks for goes through the terminal (OSC 52), which Odesk only honours right after the
user acted.
"""

import shlex
from pathlib import Path


#: What odev itself writes in a clipboard folder, besides the image Odesk saves there.
_OWN = {"bin", "image.png"}

_XCLIP = """#!/bin/sh
# odev: the image the user pasted through Odesk, and nothing else of the clipboard.
img={image}
out=0; target=
while [ $# -gt 0 ]; do
    case "$1" in
        -o|-out) out=1 ;;
        -t|-target) shift; target=$1 ;;
    esac
    shift
done
[ "$out" = 1 ] && [ -f "$img" ] || exit 1
case "$target" in
    TARGETS) echo image/png ;;
    image/png|image/\\*) cat "$img" ;;
    *) exit 1 ;;
esac
"""

_WL_PASTE = """#!/bin/sh
# odev: the image the user pasted through Odesk, and nothing else of the clipboard.
img={image}
list=0; type=
while [ $# -gt 0 ]; do
    case "$1" in
        -l|--list-types) list=1 ;;
        -t|--type) shift; type=$1 ;;
        --type=*) type=${{1#--type=}} ;;
    esac
    shift
done
[ -f "$img" ] || {{ echo "Nothing is copied" >&2; exit 1; }}
if [ "$list" = 1 ]; then echo image/png; exit 0; fi
case "$type" in
    image/png|image/\\*|image) cat "$img" ;;
    *) exit 1 ;;
esac
"""

_XSEL = """#!/bin/sh
# odev: text is pasted through Odesk as typed input, never read from the clipboard.
exit 1
"""


class ClipboardFolderError(ValueError):
    """The folder given to --clipboard is not one odev may use."""


def prepare_clipboard(folder: str | Path) -> Path:
    """Write the stand-ins into `folder`/bin and return the folder, resolved.

    Only an empty folder, or one odev already prepared, is accepted: the folder is mounted in
    the sandbox and gets a `bin` written into it, which must never land in a folder of the user.
    """
    root = Path(folder).expanduser().resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not root.is_dir() or {p.name for p in root.iterdir()} - _OWN:
        raise ClipboardFolderError(f"{root} is not a clipboard folder odev may use: it must be empty")
    bin_dir = root / "bin"
    bin_dir.mkdir(mode=0o700, exist_ok=True)
    image = shlex.quote(str(root / "image.png"))
    for name, script in (("xclip", _XCLIP), ("wl-paste", _WL_PASTE), ("xsel", _XSEL)):
        tool = bin_dir / name
        tool.write_text(script.format(image=image))
        tool.chmod(0o700)
    return root
