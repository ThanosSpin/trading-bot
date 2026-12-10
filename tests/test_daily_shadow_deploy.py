import json,subprocess,shlex,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from deploy_daily_shadow_vm import Remote,receive_file,receive_bundle,stop_source

class LocalReceiver:
    def execute(self,command,*,input=None,**kwargs):
        subprocess.run(shlex.split(command),input=input,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)

class DeploymentSafetyTests(unittest.TestCase):
    def test_control_session_failure_never_falls_back_to_another_ssh_route(self):
        with patch('deploy_daily_shadow_vm.run',side_effect=subprocess.CalledProcessError(255,['ssh'])) as call:
            with self.assertRaises(subprocess.CalledProcessError):Remote('/missing','host').execute('touch forbidden')
            self.assertEqual(call.call_count,1)
            self.assertIn('check',call.call_args.args[0])

    def test_transferred_source_is_exact_and_cannot_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.write_bytes(b'verified source')
            target=root/'remote'/'source.bundle';receive_file(LocalReceiver(),source,str(target))
            self.assertEqual(target.read_bytes(),source.read_bytes())
            with self.assertRaises(subprocess.CalledProcessError):receive_file(LocalReceiver(),source,str(target))

    def test_bundle_relocation_preserves_files_and_rejects_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'bundle';(source/'store').mkdir(parents=True)
            (source/'store/events.sqlite3').write_bytes(b'journal');(source/'handoff.json').write_text('{}')
            target=root/'remote';receive_bundle(LocalReceiver(),source,str(target))
            self.assertEqual((target/'store/events.sqlite3').read_bytes(),b'journal')
            with self.assertRaises(subprocess.CalledProcessError):receive_bundle(LocalReceiver(),source,str(target))
            (source/'bad-link').symlink_to(root/'other')
            with self.assertRaisesRegex(ValueError,'Symlink'):receive_bundle(LocalReceiver(),source,str(root/'another'))

    def test_failed_source_stop_prevents_cutover(self):
        with patch('deploy_daily_shadow_vm.local_status',return_value={'worker_running':True}),patch('deploy_daily_shadow_vm.local_command',side_effect=PermissionError('denied')):
            with self.assertRaises(PermissionError):stop_source('python','store')
