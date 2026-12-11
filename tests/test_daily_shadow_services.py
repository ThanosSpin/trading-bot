import copy,datetime as dt,hashlib,json,sqlite3,tempfile,unittest
from pathlib import Path
from daily_shadow_ops.monitor import canonical,sha,read_journal,evaluate,atomic_json,timestamp
from daily_shadow_ops.supervisor import progress
from install_daily_shadow_services import build_calendar,render_units,WORKER,TIMER

class ShadowServicesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.calendar=build_calendar('2026-12-11')
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.events=[]
        candidates=[]
        for name in ['five','broad']:
            path=self.root/(name+'.pkl');path.write_bytes(name.encode())
            candidates.append({'candidate':name,'path':str(path),'sha256':sha(path)})
        registry={'candidates':candidates,'initial_virtual_equity':100000.,'automatic_promotion':False,'tracking_start_trade_date':'2026-12-11'}
        self.append('registry',registry,'2026-12-10T20:00:00+00:00')
        self.config={'registry_hash':self.events[0]['event_hash'],'artifact_dir':str(self.root),'sessions':self.calendar,
                     'review_sessions':60,'hang_timeout_seconds':900}
    def tearDown(self):self.temp.cleanup()
    def append(self,kind,payload,created):
        e={'seq':len(self.events)+1,'kind':kind,'event_key':str(len(self.events)),
           'created_at':created,'payload':payload,'previous_hash':self.events[-1]['event_hash'] if self.events else '0'*64}
        e['event_hash']=hashlib.sha256(canonical(e)).hexdigest();self.events.append(e);return e
    def complete(self,count,skip=None):
        index=0
        for row in self.calendar[:count]:
            if row['trade_date']==skip:continue
            index+=1;deadline=timestamp(row['forecast_deadline'])
            payload={'trade_date':row['trade_date'],'feature_available':(deadline-dt.timedelta(hours=3)).isoformat(),'forecast_deadline':row['forecast_deadline']}
            forecast=self.append('forecast_batch',payload,(deadline-dt.timedelta(hours=1)).isoformat())
            portfolios=[{'candidate':name,'primary':{'equity_after':100000*1.001**index,'fills':[{'symbol':'AAPL'}]},
                         'stress':{'equity_after':100000*.999**index}} for name in ['five','broad']]
            self.append('settlement_batch',{'trade_date':row['trade_date'],'forecast_event_hash':forecast['event_hash'],'portfolios':portfolios},row['settlement_available'])
    def state(self,now):
        return {'pid':42,'heartbeat':now.isoformat(),'last_error':None,'result':{}},{'pid':41,'worker_pid':42,'heartbeat':now.isoformat(),'worker_heartbeat':now.isoformat(),'started_at':now.isoformat()}
    def now(self,count=60):return timestamp(self.calendar[count-1]['settlement_available'])+dt.timedelta(minutes=1)

    def test_hash_chain_read_is_read_only_and_tampering_is_detected(self):
        self.complete(2);path=self.root/'events.sqlite3'
        with sqlite3.connect(path) as db:
            db.execute('CREATE TABLE events(seq,kind,event_key,created_at,payload,previous_hash,event_hash)')
            for e in self.events:db.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?)',(e['seq'],e['kind'],e['event_key'],e['created_at'],json.dumps(e['payload']),e['previous_hash'],e['event_hash']))
        before=path.read_bytes();self.assertEqual(read_journal(self.root),self.events);self.assertEqual(path.read_bytes(),before)
        with sqlite3.connect(path) as db:db.execute("UPDATE events SET payload='{}' WHERE seq=2")
        with self.assertRaisesRegex(ValueError,'integrity'):read_journal(self.root)

    def test_review_waits_for_sixty_scheduled_settlement_windows(self):
        self.complete(59);now=self.now(59);worker,supervisor=self.state(now)
        health,reviews=evaluate(self.config,self.events,worker,supervisor,now)
        self.assertTrue(health['healthy']);self.assertFalse(health['review_due']);self.assertEqual(reviews,[])

    def test_sixty_sessions_create_review_without_promotion_or_stop(self):
        self.complete(60);now=self.now();worker,supervisor=self.state(now)
        health,reviews=evaluate(self.config,self.events,worker,supervisor,now)
        self.assertTrue(health['healthy']);self.assertTrue(health['review_due']);self.assertTrue(health['review_evidence_complete'])
        self.assertEqual(len(reviews),2)
        for report in reviews:
            self.assertEqual(report['settled_sessions'],60);self.assertFalse(report['automatic_promotion'])
            self.assertEqual(report['portfolios']['five']['position_entries'],60)
            self.assertAlmostEqual(report['portfolios']['five']['net_return'],1.001**60-1)
            self.assertEqual(report['portfolios']['five']['close_drawdown'],0)

    def test_missing_session_cannot_be_counted_as_forward_evidence(self):
        missing=self.calendar[0]['trade_date'];self.complete(60,skip=missing);now=self.now()+dt.timedelta(minutes=30);worker,supervisor=self.state(now)
        health,reviews=evaluate(self.config,self.events,worker,supervisor,now)
        self.assertFalse(health['healthy']);self.assertTrue(health['review_due']);self.assertFalse(health['review_evidence_complete'])
        self.assertEqual(len(reviews),1);self.assertEqual(reviews[0]['missing_forecast_dates'],[missing]);self.assertEqual(reviews[0]['settled_sessions'],59)

    def test_initial_child_start_is_not_falsely_reported_healthy(self):
        self.complete(60);now=self.now();worker,supervisor=self.state(now);worker['pid']=99;supervisor['worker_heartbeat']=None
        health,_=evaluate(self.config,self.events,worker,supervisor,now)
        self.assertFalse(health['healthy']);self.assertEqual(health['state'],'checking');self.assertEqual(health['findings'],[])

    def test_stale_heartbeat_and_worker_error_are_reported(self):
        self.complete(60);now=self.now();worker,supervisor=self.state(now)
        worker['heartbeat']=(now-dt.timedelta(minutes=20)).isoformat();worker['last_error']='API unavailable'
        supervisor['heartbeat']=(now-dt.timedelta(minutes=5)).isoformat()
        health,_=evaluate(self.config,self.events,worker,supervisor,now)
        codes={x['code'] for x in health['findings']}
        self.assertTrue({'worker_heartbeat_stale','supervisor_heartbeat_stale','worker_error'}<=codes)

    def test_checkpoint_mutation_and_wrong_settlement_reference_fail(self):
        self.complete(60);now=self.now();worker,supervisor=self.state(now)
        (self.root/'five.pkl').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'checkpoint hash'):evaluate(self.config,self.events,worker,supervisor,now)
        (self.root/'five.pkl').write_bytes(b'five');self.events[-1]['payload']['forecast_event_hash']='bad'
        with self.assertRaisesRegex(ValueError,'linkage'):evaluate(self.config,self.events,worker,supervisor,now)

    def test_review_file_cannot_be_overwritten(self):
        path=self.root/'reports/review.json'
        self.assertTrue(atomic_json(path,{'original':True},exclusive=True))
        self.assertFalse(atomic_json(path,{'original':False},exclusive=True))
        self.assertEqual(json.loads(path.read_text()),{'original':True})

    def test_supervisor_requires_progress_from_its_own_child(self):
        self.assertEqual(progress({'pid':99,'heartbeat':'new'},42,None,0,500),(None,0))
        self.assertEqual(progress({'pid':42,'heartbeat':'new'},42,None,0,500),('new',500))
        self.assertEqual(progress({'pid':42,'heartbeat':'new'},42,'new',500,1500),('new',500))

    def test_review_calendar_uses_exchange_holidays_and_dst(self):
        dates={r['trade_date']:r for r in self.calendar}
        for day in ['2026-12-25','2027-01-01','2027-01-18','2027-02-15']:self.assertNotIn(day,dates)
        self.assertEqual(dates['2027-03-15']['forecast_deadline'],'2027-03-15T13:25:00+00:00')
        self.assertEqual(len({r['trade_date'] for r in self.calendar[:60]}),60)

    def test_units_limit_writes_to_shadow_and_enable_reboot_and_timer(self):
        config={**self.config,'python':'/home/user/venv/bin/python','store':'/home/user/shadow/store','checkout':'/home/user/shadow/code','artifact_dir':'/home/user/shadow/artifacts'}
        units=render_units(config,'/home/user/ops/release','user')
        self.assertIn('Restart=always',units[WORKER]);self.assertIn('WantedBy=multi-user.target',units[WORKER])
        self.assertIn('ReadWritePaths=/home/user/shadow/store',units[WORKER]);self.assertIn('ProtectHome=read-only',units[WORKER])
        self.assertIn('Persistent=true',units[TIMER]);self.assertIn('OnCalendar=*-*-* *:00/5:00',units[TIMER])
        with self.assertRaises(ValueError):render_units({**config,'store':'/tmp/path\nExecStart=bad'},'/home/user/ops/release','user')

    def run_supervisor(self,mode):
        import subprocess,sys
        script=self.root/'daily_shadow_adapter.py'
        script.write_text("import json,os,sys,time\nfrom pathlib import Path\nstore=Path(sys.argv[sys.argv.index('--store')+1])\n(store/'worker_status.json').write_text(json.dumps({'pid':os.getpid(),'heartbeat':'2026-12-11T09:00:00+00:00'}))\n"+("sys.exit(7)\n" if mode=='crash' else "time.sleep(60)\n"))
        config={'python':sys.executable,'store':str(self.root),'checkout':str(self.root),'artifact_dir':str(self.root),'hang_timeout_seconds':.2}
        settings=self.root/'config.json';settings.write_text(json.dumps(config))
        journal=self.root/'events.sqlite3';journal.write_bytes(b'unchanged forecast journal')
        ops=Path(__file__).resolve().parents[1]/'daily_shadow_ops'
        program='import sys,time; sys.path.insert(0,'+repr(str(ops))+'); import supervisor; original=time.sleep; supervisor.time.sleep=lambda seconds:original(.02); supervisor.main()'
        result=subprocess.run([sys.executable,'-c',program,'--config',str(settings)],capture_output=True,text=True,timeout=10)
        self.assertEqual(journal.read_bytes(),b'unchanged forecast journal')
        return result

    def test_supervisor_propagates_child_crash_for_systemd_restart(self):
        result=self.run_supervisor('crash')
        self.assertEqual(result.returncode,7);self.assertIn('child_exit',result.stdout)

    def test_supervisor_terminates_stuck_child_without_rewriting_journal(self):
        result=self.run_supervisor('stuck')
        self.assertNotEqual(result.returncode,0);self.assertIn('worker_heartbeat_stuck',result.stdout)
