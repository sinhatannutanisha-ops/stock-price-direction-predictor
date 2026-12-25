"""Start the app and share it on the local network: python run.py [--port 8501] [--local]"""
import argparse
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path


def lan_ip() -> str | None:
    """Find this computer's Wi-Fi/LAN address. No data is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return None


def port_is_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def open_when_ready(port: int) -> None:
    for _ in range(60):
        if port_is_open(port):
            webbrowser.open(f"http://localhost:{port}")
            return
        time.sleep(0.5)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--local", action="store_true", help="only allow this computer")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if port_is_open(args.port):
        print(f"Port {args.port} is already in use. Try: python run.py --port {args.port + 1}")
        return 1

    print(f"\n  On this computer:      http://localhost:{args.port}")
    ip = None if args.local else lan_ip()
    if ip:
        print(f"  On the same Wi-Fi:     http://{ip}:{args.port}")
    print("  Press Ctrl+C to stop.\n", flush=True)
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(args.port,), daemon=True).start()
    address = "127.0.0.1" if args.local else "0.0.0.0"
    root = Path(__file__).resolve().parent
    try:
        return subprocess.call(
            [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless=true",
             f"--server.port={args.port}", f"--server.address={address}"], cwd=root)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
