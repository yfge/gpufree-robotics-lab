"""Build publication assets from the immutable, SHA-verified experiment export."""
from pathlib import Path
import concurrent.futures, csv, hashlib, io, json, shutil, subprocess

from paths import workspace, export_root, repository
export = export_root
raw = export / 'full'
assets = export / 'final-release-assets'
assets.mkdir(exist_ok=True)
cache = export / 'video-encode-cache'
cache.mkdir(exist_ok=True)

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, obj): p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')

summary = []
for number in range(1, 15):
    candidates = [p for p in raw.glob(f'r{number:02}-*')
                  if p.is_dir() and not read(p/'arguments.json').get('eval_only', False)]
    assert len(candidates) == 1, candidates
    directory = candidates[0]
    args = read(directory/'arguments.json')
    result_path = directory/'result.json'
    result = read(result_path if result_path.exists() else directory/'progress.json')
    evaluation_dir, label = directory, 'after'
    if number == 1: evaluation_dir, label = raw/'r01b-interrupted-checkpoint-eval', 'reloaded'
    if number in [11, 12]: evaluation_dir, label = raw/f'r{number:02}f-interrupted-final-eval', 'reloaded'
    episodes = read(evaluation_dir/f'{label}-evaluation.json')
    video = evaluation_dir/(label+('-musa' if number >= 4 else '')+'.mp4')
    metadata = read(video.with_name(video.stem+'-video.json'))
    assert sha(video) == metadata['sha256']
    record = dict(round=number, directory=directory.name, arguments=args,
                  steps_this_round=result['steps_this_round'], steps_total=result['steps_total'],
                  optimizer_updates=result.get('optimizer_updates_this_round', result.get('optimizer_updates')),
                  training_seconds=result.get('training_seconds', result.get('elapsed_seconds')),
                  passed=sum(e['walking_10s_passed'] for e in episodes), episodes=len(episodes),
                  forward_distance_min_m=min(e['forward_distance_m'] for e in episodes),
                  forward_distance_max_m=max(e['forward_distance_m'] for e in episodes),
                  seconds_min=min(e['seconds'] for e in episodes), seconds_max=max(e['seconds'] for e in episodes),
                  alternations_min=min(e['foot_alternations'] for e in episodes),
                  alternations_max=max(e['foot_alternations'] for e in episodes),
                  interrupted=number in [1,11,12], evaluation_directory=evaluation_dir.name,
                  video=str(video.relative_to(raw)), video_metadata=metadata)
    summary.append(record)
dump(export/'rounds01-14-summary.json', summary)
dump(assets/'rounds01-14-summary.json', summary)
columns = ['round','directory','steps_this_round','steps_total','optimizer_updates','passed','episodes',
           'forward_distance_min_m','forward_distance_max_m','seconds_min','seconds_max',
           'alternations_min','alternations_max','interrupted','video']
with (assets/'rounds01-14-summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');w.writeheader();w.writerows(summary)

clips = [dict(round=0, video='r01-random-pilot/before.mp4',
              video_metadata=read(raw/'r01-random-pilot/before-video.json'))] + summary
offset = 0
manifest = []
for clip in clips:
    meta = clip['video_metadata']; source = raw/clip['video']
    duration = float(meta.get('actual_seconds', meta.get('seconds', 0)))
    if not duration:
        duration = float(subprocess.check_output(['ffprobe','-v','error','-show_entries',
                         'format=duration','-of','csv=p=0',str(source)]))
    manifest.append(dict(round=clip['round'], file=clip['video'], sha256=sha(source),
                         montage_start_seconds=round(offset,2), duration_seconds=duration,
                         rendering=meta.get('rendering','CPU MuJoCo rendering of recorded GPU states'),
                         trajectory=meta.get('trajectory'),trajectory_sha256=meta.get('trajectory_sha256'),
                         environment=0, playback_speed=1))
    offset += duration

def encode(item):
    n, clip = item
    out = cache/f'{n:02}.mp4'
    subprocess.run(['ffmpeg','-y','-loglevel','error','-i',str(raw/clip['file']),
                    '-vf','scale=640:360,fps=50','-an','-c:v','libx264','-preset','fast',
                    '-crf','27','-maxrate','450k','-bufsize','900k','-pix_fmt','yuv420p',
                    '-video_track_timescale','12800','-movflags','+faststart',str(out)],check=True)
    return out
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    encoded = list(pool.map(encode, enumerate(manifest)))
listing = cache/'concat.txt'
listing.write_text(''.join("file '"+str(p)+"'\n" for p in encoded))
montage = assets/'gpufree-g1-warp-all-14-rounds.mp4'
subprocess.run(['ffmpeg','-y','-loglevel','error','-f','concat','-safe','0','-i',str(listing),
                '-c','copy','-movflags','+faststart',str(montage)],check=True)
actual_duration = float(subprocess.check_output(['ffprobe','-v','error','-show_entries',
                        'format=duration','-of','csv=p=0',str(montage)]))
assert abs(actual_duration-offset)<.03,(actual_duration,offset)
assert montage.stat().st_size < 10*1024*1024, montage.stat().st_size
dump(assets/'video-manifest.json',dict(scope='14 actual training rounds plus initial random policy; env0 full first episode, 1x, no padding',
     clips=manifest, duration_seconds=actual_duration, file=montage.name,
     sha256=sha(montage),bytes=montage.stat().st_size,
     note='CPU render for initial and rounds1-3, Warp-MUSA GPU ray tracing for rounds4-14; all training physics on MUSA'))
shutil.copy2(raw/'r14-independent-seed20261213/reloaded-musa.mp4',assets/'gpufree-g1-warp-independent-10s.mp4')
shutil.copy2(raw/'r14-independent-seed20261213/reloaded-musa-video.json',assets/'independent-video-source.json')
shutil.copy2(raw/'r14-v7-low-lr-from-r12/policy.pt',assets/'gpufree-g1-warp-v7-r14-policy.pt')
for name in ['final-acceptance.json','weight-audit.json']:
    shutil.copy2(raw/name,assets/name)
print(json.dumps(dict(rounds=len(summary),passed_last=summary[-1]['passed'],
      video_seconds=actual_duration,video_bytes=montage.stat().st_size),ensure_ascii=False))
