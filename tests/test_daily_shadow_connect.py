import base64,hashlib,io,subprocess,unittest
from unittest.mock import patch
from connect_daily_shadow_vm import pinned_host,ssh_arguments,HOST_ALIAS

class ShadowConnectTests(unittest.TestCase):
    def test_pinned_key_is_required(self):
        key=base64.b64encode(b'test host key').decode()
        fingerprint='SHA256:'+base64.b64encode(hashlib.sha256(b'test host key').digest()).decode().rstrip('=')
        with patch('connect_daily_shadow_vm.FINGERPRINT',fingerprint):
            self.assertEqual(pinned_host(HOST_ALIAS,'ssh-ed25519',key),HOST_ALIAS+' ssh-ed25519 '+key)
            with self.assertRaises(ValueError):pinned_host('other','ssh-ed25519',key)
            with self.assertRaises(ValueError):pinned_host(HOST_ALIAS,'ssh-rsa',key)
        with self.assertRaises(ValueError):pinned_host(HOST_ALIAS,'ssh-ed25519',key)
        self.assertEqual(pinned_host(HOST_ALIAS,'NONE','NONE'),'')

    def test_sdk_error_is_printed_without_hiding_cause(self):
        result=subprocess.CompletedProcess([],1,stdout='',stderr='No active account selected')
        with patch('subprocess.run',return_value=result),patch('sys.stderr',new_callable=io.StringIO) as error:
            with self.assertRaises(SystemExit) as exc:ssh_arguments({'CLOUDSDK_CONFIG':'/normal/config'})
            self.assertEqual(exc.exception.code,1);self.assertIn('No active account selected',error.getvalue())

    def test_caller_configuration_is_preserved_and_stale_host_file_replaced(self):
        result=subprocess.CompletedProcess([],0,stdout='/usr/bin/ssh -T -o UserKnownHostsFile=/old -o StrictHostKeyChecking=yes user@compute.2280752642261862300 -- true',stderr='')
        environment={'CLOUDSDK_CONFIG':'/normal/config'}
        with patch('subprocess.run',return_value=result) as run:argv=ssh_arguments(environment)
        self.assertEqual(run.call_args.kwargs['env'],environment)
        self.assertNotIn('UserKnownHostsFile=/old',argv)
        self.assertIn('StrictHostKeyChecking=yes',argv)
        self.assertTrue(any(x.startswith('KnownHostsCommand=') for x in argv))
