import json,tempfile,unittest,subprocess
from pathlib import Path
from unittest.mock import patch
from diagnose_pyramid_volume import collect_snapshot,assess

class PyramidDiagnosticTests(unittest.TestCase):
    def collect(self,root):
        with patch('subprocess.run',return_value=subprocess.CompletedProcess([],1,stdout='',stderr='')) as command:
            result=collect_snapshot(root,'NVDA','live')
            self.assertTrue(all(call.args[0][0] in ['git','crontab','systemctl'] for call in command.call_args_list))
        return result
    def test_existing_rows_are_read_without_modification_or_secret_collection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'logs/live';folder.mkdir(parents=True)
            path=folder/'signals_NVDA.csv'
            path.write_text('timestamp,symbol,intradayprobabilitystatus,intradaybarfresh,intradaydatasource,volumetimeratio\n2026-12-11T16:00:00+00:00,NVDA,stale_intraday_model_excluded,True,alpaca_sip,\n')
            (root/'.env').write_text('PRIVATE_API_SECRET=do-not-read')
            before=path.read_bytes();result=self.collect(d)
            self.assertEqual(path.read_bytes(),before);self.assertNotIn('do-not-read',json.dumps(result))
            value=assess(result);self.assertEqual(value['status'],'missing_volume_logged');self.assertIn('No usable intraday model',value['reason'])
            self.assertTrue(result['read_only']);self.assertFalse(result['orders_submitted'])

    def test_old_log_schema_is_not_treated_as_missing_volume_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'logs/live';folder.mkdir(parents=True)
            (folder/'signals_NVDA.csv').write_text('timestamp,symbol,finalprob\n2026-12-11,NVDA,.567\n')
            result=assess(self.collect(d));self.assertEqual(result['status'],'insufficient_evidence');self.assertIn('schema',result['reason'])

    def test_latest_value_cannot_explain_an_earlier_hold_automatically(self):
        sample={'environment':'live','csv_reports':[{'path':'/root/logs/live/signals_NVDA.csv','rows':[{'volumetimeratio':'1.2','timestamp':'later'}]}]}
        result=assess(sample);self.assertEqual(result['status'],'volume_value_recorded');self.assertIn('timestamp',result['reason'])

    def test_symbol_rows_and_text_context_remain_separate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'logs/live';folder.mkdir(parents=True)
            (folder/'guard_decisions.csv').write_text('timestamp,symbol,action,explain\nnow,AAPL,buy,other\nnow,NVDA,hold,pyramid confirmation incomplete\n')
            (folder/'bot.log').write_text('[INTRADAY MODEL DATA] NVDA source=alpaca_sip fresh=True\n[PYRAMID DATA] volume_time=NA volume_source=None\n[INTRADAY MODEL DATA] AAPL fresh=True\n')
            result=self.collect(d)
            self.assertEqual(len(result['csv_reports'][0]['rows']),1)
            lines=result['text_logs'][0]['matching_lines'];self.assertEqual(len(lines),2);self.assertTrue(all('AAPL' not in x for x in lines))

    def test_no_logs_does_not_invent_a_cause(self):
        with tempfile.TemporaryDirectory() as d:self.assertEqual(assess(self.collect(d))['status'],'insufficient_evidence')
