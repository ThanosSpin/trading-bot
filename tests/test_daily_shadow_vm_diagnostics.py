import json,subprocess,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from deploy_daily_shadow_vm import logged_phase
from daily_shadow_vm_diagnostics import matching_shadow_venv,vm_diagnostics

class ShellReceiver:
    def execute(self,command,**kwargs):
        return subprocess.run(['bash','-c',command],check=True,capture_output=True)

class VmDiagnosticsTests(unittest.TestCase):
    def test_phase_failure_preserves_exit_code_and_does_not_continue(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'tests.log'
            with self.assertRaises(subprocess.CalledProcessError) as error:
                logged_phase(ShellReceiver(),'echo before\nexit 7\necho after',str(path))
            self.assertEqual(error.exception.returncode,7)
            self.assertEqual(path.with_suffix('.exitcode').read_text(),'7\n')
            self.assertEqual(path.read_text(),'before\n')

    def test_matching_shadow_environment_requires_all_pins(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for name in ['a','b']:
                python=root/f'.venvs/daily-shadow-{name}/bin/python';python.parent.mkdir(parents=True);python.touch()
            expected={'numpy':'2.2.5','catboost':'1.2.10'}
            def probe(command,**kwargs):
                values=expected if 'daily-shadow-a/' in command[0] else {'numpy':'2.1','catboost':'1.2.10'}
                return subprocess.CompletedProcess(command,0,stdout=json.dumps(values))
            with patch('subprocess.run',side_effect=probe):
                self.assertEqual(matching_shadow_venv(d,expected),str(root/'.venvs/daily-shadow-a'))
                with self.assertRaisesRegex(ValueError,'does not match'):matching_shadow_venv(d,expected,str(root/'.venvs/daily-shadow-b'))
                with self.assertRaisesRegex(ValueError,'restricted'):matching_shadow_venv(d,expected,str(root/'production-env'))

    def test_diagnostics_filter_kernel_output_to_memory_events(self):
        with tempfile.TemporaryDirectory() as d:
            with patch('pathlib.Path.home',return_value=Path(d)),patch('subprocess.run',return_value=subprocess.CompletedProcess([],0,stdout='unrelated kernel information\nOut of memory: Killed process 123 (python)\n')):
                result=vm_diagnostics()
            self.assertEqual(result['kernel_journal'],'readable')
            self.assertEqual(result['oom_events_last_2h'],['Out of memory: Killed process 123 (python)'])
