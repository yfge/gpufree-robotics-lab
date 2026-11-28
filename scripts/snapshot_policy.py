"""Freeze a complete checkpoint while training continues, validating ZIP CRC."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    run=ROOT/a.run;out=ROOT/a.out;out.mkdir(parents=True,exist_ok=False)
    src=run/'latest-policy.zip';temporary=out/'policy.tmp'
    for attempt in range(40):
        try:
            before=src.stat();shutil.copyfile(src,temporary)
            with zipfile.ZipFile(temporary) as archive:
                assert archive.testzip() is None
                assert {'data','policy.pth','policy.optimizer.pth'}.issubset(archive.namelist())
                metadata=json.loads(archive.read('data'))
            after=src.stat()
            assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
            temporary.replace(out/'policy.zip');break
        except (OSError,zipfile.BadZipFile,AssertionError):
            if attempt==39:raise
            time.sleep(.1)
    for name in ('arguments.json','recipe.json','algorithm.json','upstream.lock.json','native-source.lock.json'):
        path=run/name
        if path.exists():shutil.copy2(path,out/name)
    report={'source_run':str(run.relative_to(ROOT)),'source_file':'latest-policy.zip',
            'saved_num_timesteps':metadata.get('num_timesteps'),'zip_crc_valid':True,
            'sha256':hashlib.sha256((out/'policy.zip').read_bytes()).hexdigest()}
    (out/'snapshot.json').write_text(json.dumps(report,indent=2));shutil.copy2(__file__,out/'snapshot-code.py')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
