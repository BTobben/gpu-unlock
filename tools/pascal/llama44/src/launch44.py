"""Pass the checked keys to llama.cpp as a private in-memory snapshot."""
import fcntl
import os
from pathlib import Path
import stat
import sys


def key_file(path):
    if not Path(path).is_absolute():
        raise ValueError
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as src:
        if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
            raise ValueError
        data = src.read(65537)
    if len(data) > 65536:
        raise ValueError
    keys = []
    for line in data.replace(b"\r\n", b"\n").split(b"\n"):
        if not line.strip() or line.lstrip().startswith(b"#"):
            continue
        if not all(33 <= c <= 126 for c in line):
            raise ValueError
        keys.append(line)
    if not keys:
        raise ValueError
    return b"\n".join(keys) + b"\n"


def launch(plugins, args):
    env = os.environ.copy()
    if "PASCAL_KEY_FILE" in env:
        try:
            keys = key_file(env.pop("PASCAL_KEY_FILE"))
        except (ValueError, OSError):
            raise SystemExit("Ongeldig sleutelbestand. Geef een absoluut pad en minstens één geldige sleutel op.")
        fd = os.memfd_create("llama-keys", os.MFD_ALLOW_SEALING)
        if os.write(fd, keys) != len(keys):
            raise SystemExit("Sleutels niet volledig ingelezen.")
        os.lseek(fd, 0, os.SEEK_SET)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
        os.set_inheritable(fd, True)
        args.extend(["--api-key-file", f"/proc/self/fd/{fd}"])
        env.pop("LLAMA_API_KEY", None)
    else:
        if "LLAMA_API_KEY" in env or "LLAMA_ARG_API_KEY_FILE" in env:
            raise SystemExit("Gebruik PASCAL_KEY_FILE om de toegangssleutels in te stellen.")
        print("Lokale API zonder sleutel. Gebruik PASCAL_KEY_FILE voor toegangscontrole.", file=sys.stderr)
    env.pop("LLAMA_ARG_API_KEY_FILE", None)
    if plugins:
        env["LD_PRELOAD"] = plugins
    os.execve(args[0], args, env)


if __name__ == "__main__":
    launch(sys.argv[1], sys.argv[2:])
