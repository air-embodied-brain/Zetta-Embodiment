"""Host-owned lifecycle for the existing Agentic-Embodied Pi0.5 server."""
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import threading


class ZevaService:
    def __init__(self, root, export_path, options, gpu):
        self.root = Path(root)
        self.export = Path(export_path).resolve().parent
        self.options = dict(options)
        self.gpu = str(gpu)
        self.stack = ExitStack()
        self.process = None

    def start(self, stop=None):
        service = self.options.get('service')
        if not service:
            return self.options
        source = self.export/'runs/pi05_pen_lerobot_new10_opposite300/run_parallel.py'
        spec = importlib.util.spec_from_file_location('zeva_processes', source)
        processes = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(processes)
        reservation = processes.reserve_port()
        port = reservation.getsockname()[1]
        environment = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID',
            CUDA_VISIBLE_DEVICES=self.gpu, XLA_PYTHON_CLIENT_PREALLOCATE='false',
            PYTHONPATH=os.pathsep.join(map(str, (self.export, Path(service['openpi_source'])/'src',
                Path(service['openpi_source'])/'packages/openpi-client/src'))))
        command = [service['python'], service['server_script'], '--checkpoint', service['checkpoint'],
                   '--tokenizer', service['tokenizer'], '--host', '127.0.0.1', '--port', str(port)]
        reservation.close()
        try:
            log = self.root/'zeva-server.log'
            self.process = self.stack.enter_context(processes.launch(command, environment, log, 15))
            processes.wait_for_server(self.process, log, port, service.get('startup_timeout_s', 600),
                                      stop if stop is not None else threading.Event())
            self.options.update(host='127.0.0.1', port=port)
            return self.options
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stack.close()
