"""Start the local AFM simulator console."""

import argparse
import os
from pathlib import Path
import sys
import webbrowser


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kit", type=Path, default=root, help="Public participant kit directory"
    )
    parser.add_argument(
        "--port", type=int, default=8731, help="Loopback port (0 selects a free port)"
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("Invalid port.")
    code = args.kit.resolve() / "code"
    if not all(
        (code / name).is_file()
        for name in ["simulator/twin.py", "evaluation/harness.py"]
    ):
        parser.error(
            "Use --kit with the public kit containing code/simulator and code/evaluation."
        )
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path[:0] = [str(root), str(root / "code"), str(code)]
    from afm_console.server import Server

    try:
        server = Server(args.port)
    except OSError as exc:
        parser.error(f"{exc}. Try --port 0.")
    with server:
        print(server.origin + "/", flush=True)
        if not args.no_browser:
            webbrowser.open(server.origin + "/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
