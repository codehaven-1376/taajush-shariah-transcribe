#!/usr/bin/env python3
# Transcribe pre-downloaded audio (route A, approved 2026-12-17):
# audio/<id>.opus uploaded as GitHub release assets, GH Actions transcribes.
# Same output JSON format as worker_yt.py.
import json,os,sys,wave,subprocess
import numpy as np
from faster_whisper import WhisperModel
queue=json.load(open(sys.argv[1])); start,count=int(sys.argv[2]),int(sys.argv[3])
audio_dir=sys.argv[4] if len(sys.argv)>4 else "audio"
os.makedirs("out",exist_ok=True)
model=WhisperModel("large-v3-turbo",device="cpu",compute_type="int8",cpu_threads=4)
for idx in range(start,min(start+count,len(queue))):
    r=queue[idx]; out=f"out/{r['id']}.json"
    if os.path.exists(out): continue
    src=os.path.join(audio_dir,r['id']+".opus")
    if not os.path.exists(src) or os.path.getsize(src)<1000:
        json.dump({"id":r['id'],"error":"missing_audio","url":r['url']},open(out,"w")); print(idx,"MISSING_AUDIO",r['id'],flush=True); continue
    ff=subprocess.run(["ffmpeg","-y","-v","error","-i",src,"-ar","16000","-ac","1","/tmp/a.wav"])
    if ff.returncode!=0 or not os.path.exists("/tmp/a.wav") or os.path.getsize("/tmp/a.wav")<1000:
        json.dump({"id":r['id'],"error":"ffmpeg_invalid_audio","url":r['url']},open(out,"w")); print(idx,"FFFAIL",flush=True); continue
    try:
        w=wave.open("/tmp/a.wav"); a=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768; w.close()
        segs,info=model.transcribe(a,language="ur",beam_size=1,vad_filter=True); segs=list(segs)
    except Exception as e:
        json.dump({"id":r['id'],"error":f"transcribe:{type(e).__name__}","url":r['url']},open(out,"w")); print(idx,"TRFAIL",flush=True); continue
    seglist=[{"start":round(s.start,2),"end":round(s.end,2),"text":s.text.strip(),"avg_logprob":round(s.avg_logprob,3),"no_speech_prob":round(s.no_speech_prob,3)} for s in segs]
    text=" ".join(s["text"] for s in seglist).strip()
    json.dump({"id":r['id'],"idx":idx,"qnum":r.get('qnum'),"type":"qa","title":r['resultTitle'].strip(),"url":r['url'],"duration":round(len(a)/16000,1),"words":len(text.split()),"text":text,"segments":seglist},open(out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
    print(idx,r.get('qnum'),f"dur={len(a)/16000:.0f}s words={len(text.split())}",flush=True)
print("SHARD DONE",start,count)
