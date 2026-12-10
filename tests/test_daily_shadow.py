import hashlib,json,sqlite3,tempfile,unittest
from pathlib import Path
import joblib,numpy as np,pandas as pd
from evaluate_daily_broad_training import FEATURES
from predictive_model.daily_shadow import (Journal,ShadowAdapter,TARGETS,forecast_window,trading_plan,
    upcoming_plan,check_frame,simulated_roundtrip,feature_fingerprint)
from predictive_model.time_features import nyse


class ConstantReturnModel:
    def predict(self,X):return np.full(len(X),.01)


class Source:
    origin='synthetic_test_only';price_basis='synthetic_raw'
    def __init__(self):
        schedule=nyse.schedule(start_date='2026-01-01',end_date='2026-12-10')
        index=pd.DatetimeIndex([pd.Timestamp(d.date()).tz_localize('America/New_York').tz_convert('UTC') for d in schedule.index])
        c=100+.01*np.arange(len(index))+np.sin(np.arange(len(index))*.2)
        self.frame=pd.DataFrame({'Open':c-.1,'High':c+.2,'Low':c-.2,'Close':c,'Volume':1000.},index=index)
        self.calls=0
    def history(self,symbol,asof):self.calls+=1;return self.frame.copy()
    def prices(self,symbol,day):
        self.calls+=1
        return pd.DataFrame({'Open':[100.],'High':[103.],'Low':[99.],'Close':[102.],'Volume':[1000.]},
                            index=pd.DatetimeIndex([pd.Timestamp(day,tz='America/New_York')]))


class DailyShadowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.now=pd.Timestamp('2026-12-10T20:00:00Z')
        self.adapter=ShadowAdapter(self.root/'shadow',clock=lambda:self.now)
        manifest={}
        for name in ['five','broad']:
            a={'schema':'daily_return_research_v1','candidate':name,'shadow_only':True,'deployment_eligible':False,
               'horizon_sessions':1,'prospective_start':'2026-12-11','tradable_symbols':TARGETS,
               'features':FEATURES,'model':ConstantReturnModel(),'decision_threshold':.0015,
               'qualification':{s:{'eligible':True} for s in TARGETS}}
            path=self.root/f'{name}.pkl';joblib.dump(a,path)
            manifest[name]={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        self.manifest=self.root/'manifest.json';self.manifest.write_text(json.dumps(manifest))
        self.adapter.initialize(self.manifest)
        self.source=Source()
    def tearDown(self):self.temp.cleanup()
    def record(self):
        self.now=pd.Timestamp('2026-12-11T13:00:00Z')
        return self.adapter.record('2026-12-10',self.source)

    def test_forecast_atomic_pair_duplicate_and_input_hashes(self):
        event,created=self.record();self.assertTrue(created)
        self.assertEqual(len(event['payload']['candidate_forecasts']),2)
        for candidate in event['payload']['candidate_forecasts']:
            self.assertEqual([x['symbol'] for x in candidate['selected']],['AAPL','ABBV'])
        for snapshot in event['payload']['input_snapshots'].values():
            self.assertEqual(hashlib.sha256(Path(snapshot['path']).read_bytes()).hexdigest(),snapshot['sha256'])
        calls=self.source.calls
        duplicate,created=self.adapter.record('2026-12-10',self.source)
        self.assertFalse(created);self.assertEqual(duplicate['event_hash'],event['event_hash']);self.assertEqual(self.source.calls,calls)

    def test_early_and_late_record_refused_without_data_requests(self):
        with self.assertRaisesRegex(ValueError,'not available'):self.adapter.record('2026-12-10',self.source)
        self.now=pd.Timestamp('2026-12-11T14:25:00Z')
        with self.assertRaisesRegex(ValueError,'deadline'):self.adapter.record('2026-12-10',self.source)
        self.assertEqual(self.source.calls,0);self.assertEqual(len(self.adapter.journal.events()),1)

    def test_commit_guard_rechecks_deadline_after_slow_inputs(self):
        self.now=pd.Timestamp('2026-12-11T14:24:59Z')
        source=self.source;original=source.history
        def slow(symbol,day):
            value=original(symbol,day)
            self.now=pd.Timestamp('2026-12-11T14:25:01Z')
            return value
        source.history=slow
        with self.assertRaisesRegex(ValueError,'deadline'):self.adapter.record('2026-12-10',source)
        self.assertEqual(len(self.adapter.journal.events()),1)

    def test_stale_inputs_and_changed_checkpoint_refused(self):
        self.now=pd.Timestamp('2026-12-11T13:00Z')
        self.source.frame=self.source.frame.iloc[:-1]
        with self.assertRaisesRegex(ValueError,'Stale'):self.adapter.record('2026-12-10',self.source)
        path=self.root/'five.pkl';path.write_bytes(path.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'hash changed'):self.adapter.artifacts()

    def test_settlement_after_close_is_appended_once_and_funded(self):
        forecast,_=self.record()
        with self.assertRaisesRegex(ValueError,'not yet available'):self.adapter.settle('2026-12-11',self.source)
        self.now=pd.Timestamp('2026-12-12T06:00Z')
        event,created=self.adapter.settle('2026-12-11',self.source);self.assertTrue(created)
        self.assertEqual(event['payload']['forecast_event_hash'],forecast['event_hash'])
        for p in event['payload']['portfolios']:
            self.assertEqual(len(p['primary']['fills']),2)
            self.assertAlmostEqual(p['primary']['equity_after'],100000*1.02*(1-.0005)/(1+.0005))
            self.assertLess(p['stress']['equity_after'],p['primary']['equity_after'])
        calls=self.source.calls;again,created=self.adapter.settle('2026-12-11',self.source)
        self.assertFalse(created);self.assertEqual(calls,self.source.calls)

    def test_database_update_delete_and_corruption_are_detected(self):
        with self.adapter.journal.connect() as db:
            with self.assertRaises(sqlite3.IntegrityError):db.execute("UPDATE events SET payload='{}'")
            with self.assertRaises(sqlite3.IntegrityError):db.execute('DELETE FROM events')
            db.execute('DROP TRIGGER events_no_update');db.execute("UPDATE events SET payload='{}'")
        with self.assertRaisesRegex(ValueError,'integrity'):self.adapter.journal.events()

    def test_holiday_weekend_dst_and_early_close_calendar(self):
        p=trading_plan('2026-11-25')
        self.assertEqual(p['trade_date'],'2026-11-27')
        self.assertEqual(pd.Timestamp(p['exit_time']).tz_convert('America/New_York').hour,13)
        self.assertEqual(trading_plan('2026-03-06')['entry_time'],'2026-03-09T13:30:00+00:00')
        self.assertEqual(trading_plan('2026-12-11')['trade_date'],'2026-12-14')

    def test_older_settlement_must_precede_newer_batch(self):
        self.record()
        # A second valid forecast can be recorded before the prior outcome is settled.
        self.now=pd.Timestamp('2026-12-12T06:00Z')
        frame=self.source.frame
        extra=self.source.prices('AAPL','2026-12-11')
        extra.index=extra.index.tz_convert(frame.index.tz)
        self.source.frame=pd.concat([frame,extra])
        self.adapter.record('2026-12-11',self.source)
        self.now=pd.Timestamp('2026-12-15T06:00Z')
        with self.assertRaisesRegex(ValueError,'older'):self.adapter.settle('2026-12-14',self.source)

    def test_no_selection_is_cash_and_forecasts_keep_probabilities_separate(self):
        result=simulated_roundtrip(100000.,[],{},10)
        self.assertEqual(result['equity_after'],100000.)
        self.assertEqual(result['fills'],[])
        with self.assertRaises(ValueError):simulated_roundtrip(100000.,[{'symbol':'MSFT','slot_budget_fraction':.5}],{},10)

    def test_vm_bundle_preserves_journal_and_relocates_checkpoints(self):
        from daily_shadow_handoff import package,verify
        self.record()
        bundle=self.root/'handoff'
        result=package(self.adapter.store,bundle)
        self.assertTrue(result['verified'])
        original=self.adapter.journal.events()
        for item in self.adapter.registry()['candidates']:Path(item['path']).unlink()
        moved=ShadowAdapter(bundle/'store',clock=lambda:self.now,artifact_dir=bundle/'artifacts')
        self.assertEqual(len(moved.artifacts()),2)
        self.assertEqual(moved.journal.events(),original)
        self.assertTrue(verify(bundle)['verified'])
        with (bundle/'artifacts/five.pkl').open('ab') as out:out.write(b'tamper')
        with self.assertRaisesRegex(ValueError,'checksum'):verify(bundle)

    def test_handoff_refuses_active_worker(self):
        from daily_shadow_adapter import lock_worker
        from daily_shadow_handoff import package
        handle=lock_worker(self.adapter.store)
        try:
            with self.assertRaisesRegex(ValueError,'already running'):package(self.adapter.store,self.root/'handoff')
            self.assertFalse((self.root/'handoff').exists())
            self.assertTrue(package(self.adapter.store,self.root/'snapshot',snapshot=True)['verified'])
            self.assertTrue(json.loads((self.root/'snapshot/handoff.json').read_text())['live_snapshot'])
        finally:handle.close()
