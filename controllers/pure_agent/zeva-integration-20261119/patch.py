from pathlib import Path
import shutil
R=Path('/opt/zetta-rsr/code/rax')
E=Path('/opt/zetta-rsr/code/Agentic-Embodied')
backup=R/'artifacts/zeva-integration-20261119/before'
def edit(path, old, new):
    text=path.read_text()
    if text.count(old)!=1:
        raise ValueError((str(path),old[:120],text.count(old)))
    label=path.relative_to(R) if path.is_relative_to(R) else Path('Agentic-Embodied')/path.relative_to(E)
    saved=backup/label
    if not saved.exists():
        saved.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,saved)
    path.write_text(text.replace(old,new))
p=E/'robots/arx/pi05/execution.py'
edit(p,"    command_hz: Literal[60] = 60\n", "    command_hz: Literal[60] = 60\n    robot_profile_id: str | None = None\n")
p=R/'services/arx/backend.py'
edit(p,"        self._closed = False\n","        self._closed = False\n        self._zeva = None\n        self.zeva_idle = lambda: None\n")
edit(p,"        result.append({'name':'arx_save_end_scene'",
"""        if self.config.backend_options.get('zeva'):
            result.append({'name': 'arx.zeva', 'description': 'Infer fresh Zeva actions from the current observations and execute the configured prefix for each requested chunk.',
                           'inputSchema': _schema({'max_chunks': {'type': 'integer', 'minimum': 1, 'maximum': 4}}, ['max_chunks'])})
        result.append({'name':'arx_save_end_scene'""")
edit(p,"        self.validate(name, arguments)\n        if name == 'arx_self_collision':",
"""        self.validate(name, arguments)
        if self._zeva and name in self.mutating:
            self._zeva.clear()
        if name == 'arx.zeva':
            if self._zeva is None:
                export = importlib.import_module('export.zeva')
                self._zeva = export.ZevaTools(self._session, self.config.backend_options['zeva'],
                                             output=self.config.root/'agent-workspace/output/zeva')
            self._zeva.idle = self.zeva_idle
            return self._zeva.execute(arguments['max_chunks']), []
        if name == 'arx_self_collision':""")
text=p.read_text()
print(text[text.index('    def close(self)'):])
p=R/'services/arx/features.py'
edit(p,"('arx_move_eef','arx_gripper','arx_reset_robot_state','arx_move_base')",
       "('arx_move_eef','arx_gripper','arx_reset_robot_state','arx_move_base','arx.zeva')")
p=R/'services/arx/access.py'
edit(p,"'arx_pixel_to_position','arx_move_eef','arx_move_base','arx_gripper','arx_hold','gemini_generate'",
       "'arx_pixel_to_position','arx_move_eef','arx_move_base','arx_gripper','arx_hold','gemini_generate','arx.zeva'")
p=R/'services/arx/host.py'
edit(p,"    exploration=selection(mode or 'manual',demo)\n",
"""    exploration=selection(mode or 'manual',demo)
    zeva = prior.backend_options.get('zeva') if previous else None
    if getattr(args, 'zeva_config', None):
        import sys
        sys.path.insert(0, str(Path(args.export_path).resolve().parent))
        from export.zeva import load_options
        zeva = load_options(args.zeva_config)
""")
edit(p,"backend_options={'simulation_mode':simulation_mode,", "backend_options={**({'zeva':zeva} if zeva else {}),'simulation_mode':simulation_mode,")
edit(p,"        original_wait=operator.wait\n","        backend.zeva_idle = background\n        original_wait=operator.wait\n")
edit(p,"    p.add_argument('--export-path',default=", "    p.add_argument('--zeva-config', help='Host-side JSON with external Zeva host, port and model contract')\n    p.add_argument('--export-path',default=")
p=R/'services/workspace/setup.py'
edit(p,'    demo_path: str | None = None\n','    demo_path: str | None = None\n    zeva: bool = False\n')
edit(p,"mode.get('mode', 'manual'), mode.get('demo_path'))",
       "mode.get('mode', 'manual'), mode.get('demo_path'), bool(config.backend_options.get('zeva')))")
edit(p,"*(('gemini_generate',) if self.gemini else ())", "*(('gemini_generate',) if self.gemini else ()),\n                             *(('arx.zeva',) if self.robot == 'arx' and self.zeva else ())")
edit(p,"            'gemini': self.gemini,\n","            'gemini': self.gemini,\n            'zeva': self.zeva,\n")
p=R/'services/workspace/contract_files.py'
edit(p,"        listing += ' Routine full-scene reset", """        if setup.zeva:
            listing += ' arx.zeva(max_chunks) obtains fresh policy observations and runs the configured external VLA action prefixes; max_chunks is 1..4. It is available through controller.sock.'
        listing += ' Routine full-scene reset""")
