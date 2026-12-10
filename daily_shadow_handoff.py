#!/usr/bin/env python3
"""Package or verify a trusted daily-shadow store for a controlled VM handoff."""
import argparse,hashlib,json,shutil,sqlite3,sys
from pathlib import Path
from daily_shadow_adapter import lock_worker
from predictive_model.daily_shadow import ShadowAdapter,PROJECT_ROOT,utc_now


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def package(store,output,artifact_dir=None,snapshot=False):
    store=Path(store).resolve();output=Path(output).resolve()
    if output==store or store in output.parents:raise ValueError('Bundle must be outside the authoritative store')
    adapter=ShadowAdapter(store,artifact_dir=artifact_dir)
    handle=None if snapshot else lock_worker(store)
    try:
        adapter.artifacts()
        output.mkdir(parents=True,exist_ok=False)
        target=output/'store';target.mkdir();(output/'artifacts').mkdir()
        with adapter.journal.connect() as source,sqlite3.connect(target/'events.sqlite3') as dest:source.backup(dest)
        # Derive the inventory from the atomic backup, not a moving source head.
        copied=ShadowAdapter(target,artifact_dir=artifact_dir)
        events=copied.journal.events()
        for item in adapter.registry()['candidates']:
            path=adapter.artifact_path(item);shutil.copy2(path,output/'artifacts'/path.name)
        snapshots={v['sha256'] for e in events for v in e['payload'].get('input_snapshots',{}).values()}
        if snapshots:(target/'snapshots').mkdir()
        for checksum in snapshots:
            path=store/'snapshots'/f'{checksum}.parquet'
            if sha(path)!=checksum:raise ValueError('Source snapshot hash mismatch')
            shutil.copy2(path,target/'snapshots'/path.name)
        shutil.copy2(PROJECT_ROOT/'requirements-daily-shadow.txt',output/'requirements-daily-shadow.txt')
        files={str(f.relative_to(output)):sha(f) for f in output.rglob('*') if f.is_file()}
        metadata={'schema':'daily_shadow_handoff_v1','created_at':utc_now().isoformat(),
                  'python':sys.version.split()[0],'source_store':str(store),'files':files,'live_snapshot':snapshot,
                  'journal_head':events[-1]['event_hash'],'events':len(events),
                  'note':'Checkpoint snapshot only. Stop the source worker and make a FINAL fresh bundle before activating the VM. Never run two authoritative workers.'}
        (output/'handoff.json').write_text(json.dumps(metadata,indent=2)+'\n')
        return verify(output)
    finally:
        if handle is not None:handle.close()


def verify(bundle):
    bundle=Path(bundle).resolve();metadata=json.loads((bundle/'handoff.json').read_text())
    if metadata.get('schema')!='daily_shadow_handoff_v1':raise ValueError('Unexpected bundle schema')
    for name,checksum in metadata['files'].items():
        path=(bundle/name).resolve()
        if not path.is_relative_to(bundle):raise ValueError('Path outside bundle')
        if sha(path)!=checksum:raise ValueError(f'Bundle checksum mismatch: {name}')
    adapter=ShadowAdapter(bundle/'store',artifact_dir=bundle/'artifacts');adapter.artifacts()
    events=adapter.journal.events()
    if len(events)!=metadata['events'] or events[-1]['event_hash']!=metadata['journal_head']:raise ValueError('Journal head mismatch')
    return {'verified':True,'journal_head':metadata['journal_head'],'events':len(events),'files':len(metadata['files']),
            'mode':'virtual_shadow_no_broker_orders'}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['package','verify'])
    parser.add_argument('--store',type=Path,default=PROJECT_ROOT/'logs/daily_shadow')
    parser.add_argument('--artifact-dir',type=Path);parser.add_argument('--bundle',required=True,type=Path)
    parser.add_argument('--snapshot',action='store_true',help='Atomic test snapshot while source runs; not a final cutover')
    args=parser.parse_args()
    result=package(args.store,args.bundle,args.artifact_dir,args.snapshot) if args.command=='package' else verify(args.bundle)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
