#!/usr/bin/env python3
"""CI shard worker v2: python worker_ci2.py QUEUE_FILE START COUNT (outputs out/<id>.json)
Long-audio safe: downloads direct (play doesn't work), ffmpeg to 16k wav, Whisper segments with timestamps for Q&A segmentation later."""
import json,os,sys,time,wave,subprocess
import numpy as np
from faster_whisper import WhisperModel
queue=json.load(open(sys.argv[1])); start,count=int(sys.argv[2]),int(sys.argv[3])
os.makedirs("out",exist_ok=True)
model=WhisperModel("large-v3-turbo",device="cpu",compute_type="int8",cpu_threads=4)
for idx in range(start,min(start+count,len(queue))):
    r=queue[idx]; out=f"out/{r['id']}.json"
    if os.path.exists(out): continue
    dl=None
    for attempt in range(3):
        dl=subprocess.run(["curl","-sL","--retry","2","--max-time","900","-o","/tmp/a.mp3",r['url']])
        if dl.returncode==0 and os.path.exists("/tmp/a.mp3") and os.path.getsize("/tmp/a.mp3")>=1000: break
        time.sleep(5*(attempt+1))
    if dl is None or dl.returncode!=0 or not os.path.exists("/tmp/a.mp3") or os.path.getsize("/tmp/a.mp3")<1000:
        json.dump({"id":r['id'],"error":"download","url":r['url']},open(out,"w")); print(idx,"DLFAIL",flush=True); continue
    ff=subprocess.run(["ffmpeg","-y","-v","error","-i","/tmp/a.mp3","-ar","16000","-ac","1","/tmp/a.wav"])
    if ff.returncode!=0 or not os.path.exists("/tmp/a.wav") or os.path.getsize("/tmp/a.wav")<1000:
        json.dump({"id":r['id'],"error":"ffmpeg_invalid_audio","url":r['url']},open(out,"w")); print(idx,"FFFAIL",flush=True); continue
    try:
        w=wave.open("/tmp/a.wav"); a=np.frombuffer(w.readframes(w.getnframes()),dtype=np.int16).astype(np.float32)/32768; w.close()
        segs,info=model.transcribe(a,language="ur",beam_size=1,vad_filter=True)
        segs=list(segs)
    except Exception as e:
        json.dump({"id":r['id'],"error":f"transcribe:{type(e).__name__}","url":r['url']},open(out,"w")); print(idx,"TRFAIL",type(e).__name__,flush=True); continue
    seglist=[{"start":round(s.start,2),"end":round(s.end,2),"text":s.text.strip(),"avg_logprob":round(s.avg_logprob,3),"no_speech_prob":round(s.no_speech_prob,3)} for s in segs]
    text=" ".join(s["text"] for s in seglist).strip()
    json.dump({"id":r['id'],"idx":idx,"type":r['contentType'],"date":r['date'],"title":r['resultTitle'].strip(),"url":r['url'],
               "duration":round(len(a)/16000,1),"words":len(text.split()),"text":text,"segments":seglist},
              open(out,"w",encoding="utf-8"),ensure_ascii=False,indent=1)
    print(idx,r['contentType'],f"dur={len(a)/16000:.0f}s words={len(text.split())}",flush=True)
print("SHARD DONE",sys.argv[1],start,count)
