"""Forward Codex's stdio MCP connection to the host-owned Unix socket."""
import os
import socket
import sys
import threading


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.environ['RAX_MCP_SOCKET']
    with socket.socket(socket.AF_UNIX) as conn:
        conn.connect(path)
        def upload():
            while block := os.read(0, 65536):
                conn.sendall(block)
            try: conn.shutdown(socket.SHUT_WR)
            except OSError: pass
        threading.Thread(target=upload, daemon=True).start()
        while block := conn.recv(65536):
            sys.stdout.buffer.write(block); sys.stdout.buffer.flush()


if __name__ == '__main__': main()
