"""Local stdlib MCP controller client over SSH to the bound H20 simulator.

Context.call/value/images retain the ordinary controller API. No local Unix socket
or remote controller process is required. Use write_text for authoritative remote
reports/memory. Close and recreate Context after a full trial reset; a connection
is bound to one episode and must not silently switch while a controller is running.
"""
import json
import os
import socket
import threading
import pathlib
import subprocess
import sys
import shlex

PROTOCOL_VERSION = '2025-06-18'


class Context:
    def __init__(self, path=None):
        self._lock = threading.RLock()
        self._sequence = 0
        self._socket = None
        self._process = None
        self._project = pathlib.Path(__file__).resolve().parents[1]
        self._binding = json.loads((self._project/'harness/session.json').read_text(encoding='utf-8-sig'))
        if path is not None:
            raise ValueError('Local Context uses SSH; do not pass the H20 Unix socket path')
        command='/usr/bin/python3 -B -I /opt/zetta-rsr/code/rax/harness/codex_cli/mcp_bridge.py '+shlex.quote(self._binding['socket'])
        self._process=subprocess.Popen(['ssh','-T','-o','BatchMode=yes',self._binding['host'],command],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            text=True,encoding='utf-8',errors='replace')
        self._reader,self._writer=self._process.stdout,self._process.stdin
        try:
            self.request('initialize', {'protocolVersion': PROTOCOL_VERSION, 'capabilities': {},
                                        'clientInfo': {'name': 'local-python-controller', 'version': '1'}})
        except BaseException:
            self.close()
            raise

    def close(self):
        process=self._process
        if process is None:return
        self._process=None
        self._writer.close()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # This stops transport only; it cannot cancel dispatched robot motion.
            process.terminate();process.wait(timeout=10)
        self._reader.close();process.stderr.close()

    def write_text(self, relative, text):
        """Persist controller reports/memory on H20, not in local output directories."""
        code="import pathlib,sys; w=pathlib.Path(sys.argv[1]).resolve(); p=(w/sys.argv[2]).resolve(); assert p.is_relative_to(w) and p.relative_to(w).parts[0] in ('memory','code','output'); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(sys.stdin.read(),encoding='utf-8')"
        command='/usr/bin/python3 -B -c '+shlex.quote(code)+' '+shlex.quote(self._binding['remote_workspace'])+' '+shlex.quote(relative)
        subprocess.run(['ssh','-T','-o','BatchMode=yes',self._binding['host'],command],input=text,text=True,encoding='utf-8',check=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def request(self, method, params):
        with self._lock:
            self._sequence += 1
            request = {'jsonrpc': '2.0', 'id': self._sequence, 'method': method, 'params': params}
            self._writer.write(json.dumps(request, allow_nan=False) + '\n')
            self._writer.flush()
            line = self._reader.readline(64 * 1024 * 1024)
            if not line:
                raise ConnectionError('SSH robot transport closed; observe before retrying any ambiguous motion')
            response = json.loads(line)
            if response.get('id') != self._sequence:
                raise RuntimeError('MCP request failed: identity mismatch')
            if 'error' in response:
                raise RuntimeError('MCP tool failed: ' + json.dumps({'error': response['error']}, allow_nan=False))
            return response['result']

    def call(self, tool, **arguments):
        """Call one MCP tool; returns {'content': [...]} or raises on a tool error."""
        result = self.request('tools/call', {'name': tool, 'arguments': arguments})
        if result.get('isError'):
            text = next((b.get('text', '') for b in result.get('content', []) if b.get('type') == 'text'), '')
            raise RuntimeError('MCP tool failed: ' + text)
        return result

    def value(self, tool, **arguments):
        """Call a tool and decode its JSON text block."""
        result = self.call(tool, **arguments)
        text = next(b['text'] for b in result['content'] if b.get('type') == 'text')
        return json.loads(text)

    @staticmethod
    def images(result):
        """The image blocks of a tool result ({'mimeType', 'data'(base64)})."""
        return [b for b in result.get('content', []) if b.get('type') == 'image']
