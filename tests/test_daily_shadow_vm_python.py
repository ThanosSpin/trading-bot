import hashlib,io,json,subprocess,tempfile,unittest,zipfile
from pathlib import Path
from unittest.mock import patch
from daily_shadow_vm_python import interpreter_inventory,install_shadow_python

class InterpreterTests(unittest.TestCase):
    def fake_python(self,path,version,venv=True):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("#!/bin/sh\nprintf '%s\\n' '"+json.dumps({'version':version,'venv':venv})+"'\n")
        path.chmod(0o700);return str(path)

    def test_rejects_old_default_and_finds_supported_alternative(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);old=self.fake_python(home/'old',[3,9,2]);new=self.fake_python(home/'new',[3,11,9])
            with patch('pathlib.Path.home',return_value=home),patch('shutil.which',side_effect=lambda n:{'python3.10':old,'python3.11':new}.get(n)),patch('sys.executable',old):
                result=interpreter_inventory()
            self.assertEqual(result['python'],new)
            self.assertFalse(result['interpreters'][0]['supported'])

    def test_no_supported_runtime_is_reported_before_installation(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);old=self.fake_python(home/'old',[3,9,2])
            with patch('pathlib.Path.home',return_value=home),patch('shutil.which',return_value=None),patch('sys.executable',old):result=interpreter_inventory()
            self.assertIsNone(result['python']);self.assertEqual(result['interpreters'][0]['version'],[3,9,2])

    def test_explicit_interpreter_needs_venv_support(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);python=self.fake_python(home/'python',[3,10,16],False)
            with patch('pathlib.Path.home',return_value=home):result=interpreter_inventory(python)
            self.assertIsNone(result['python'])

    def wheel(self):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w') as archive:archive.writestr('uv-0.9.18.data/scripts/uv',b'verified fake binary')
        return stream.getvalue()

    def metadata(self,body,checksum=None):
        return {'urls':[{'filename':'uv-0.9.18-py3-none-manylinux_2_17_x86_64.whl','url':'https://files.pythonhosted.org/uv.whl',
                         'digests':{'sha256':checksum or hashlib.sha256(body).hexdigest()}}]}

    def test_bad_download_never_executes(self):
        with tempfile.TemporaryDirectory() as d:
            body=self.wheel();metadata=self.metadata(body,'0'*64)
            with patch('platform.system',return_value='Linux'),patch('platform.machine',return_value='x86_64'),patch('urllib.request.urlopen',side_effect=[io.BytesIO(json.dumps(metadata).encode()),io.BytesIO(body)]),patch('subprocess.run') as run:
                with self.assertRaisesRegex(RuntimeError,'checksum'):install_shadow_python(d)
                run.assert_not_called()
            self.assertFalse((Path(d)/'.local/share/tradingbot-shadow-bootstrap/uv-0.9.18/uv').exists())

    def test_managed_install_uses_private_directories(self):
        with tempfile.TemporaryDirectory() as d:
            body=self.wheel();metadata=self.metadata(body)
            python=Path(d)/'.local/share/tradingbot-shadow-python/cpython-3.10/bin/python3.10'
            with patch('platform.system',return_value='Linux'),patch('platform.machine',return_value='x86_64'),patch('urllib.request.urlopen',side_effect=[io.BytesIO(json.dumps(metadata).encode()),io.BytesIO(body)]),patch('subprocess.run',side_effect=[subprocess.CompletedProcess([],0),subprocess.CompletedProcess([],0,stdout=str(python)+'\n')]) as run:
                receipt=install_shadow_python(d)
            self.assertEqual(receipt['python'],str(python))
            for call in run.call_args_list:
                self.assertEqual(call.kwargs['env']['UV_PYTHON_INSTALL_DIR'],str(Path(d)/'.local/share/tradingbot-shadow-python'))
                self.assertTrue(call.kwargs['env']['UV_PYTHON_BIN_DIR'].startswith(d+'/'))
