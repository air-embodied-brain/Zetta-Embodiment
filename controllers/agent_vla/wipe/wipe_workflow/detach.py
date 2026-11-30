"""Start one experiment entrypoint outside the SSH connection lifetime."""
import os
from pathlib import Path
import sys
import time


def main():
    log = Path(sys.argv[1]).resolve()
    command = sys.argv[2:]
    if not command:
        raise ValueError("supply a command")
    initializer = os.fork()
    if initializer:
        os.waitpid(initializer, 0)
        return
    os.setsid()
    owner = os.getpid()
    pid = os.fork()
    if pid:
        print(pid, flush=True)
        os._exit(0)
    while os.getppid() == owner:
        time.sleep(.01)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    input_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(input_fd, 0)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(input_fd)
    os.close(fd)
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
