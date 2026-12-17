#!/usr/bin/env python3
import json,os,sys,time,wave,subprocess
import numpy as np
from faster_whisper import WhisperModel
queue=json.load(open(sys.argv[1])); start,count=int(sys.argv[2]),int(sys.argv[3])
os.makedirs("out",exist_ok=True)
model=WhisperModel("large-v3-turbo",device="cpu",compute_type="int8",cpu_threads=4)
for idx in range(start,min(start+count,len(queue))):
    r=queue[idx]; out=f"out/{r['id']}.json"
    if os.path.exists(out): continue
    ok=False; last_err=""
    # Run 49956754479: default client failed download for 1485/1485 on GH runners.
    # Try alternate player clients (visionos verified locally 2026-12-17) and
    # keep the yt-dlp stderr tail in the error file so failures are diagnosable.
    for attempt,client in enumerate(["tv_embedded","visionos","default","android_vr"]):
        for f in ["/tmp/a.m4a","/tmp/a.webm","/tmp/a.mp3","/tmp/a.opus","/tmp/a.wav"]:
            try: os.remove(f)
            except: pass
        cmd=["yt-dlp","--no-playlist","--no-progress","-f","bestaudio[ext=m4a]/bestaudio/best","-o","/tmp/a.%(ext)s"]
        if client!="default":
            cmd+=["--extractor-args",f"youtube:player_client={client}"]
        cmd+=[r['url']]
        try:
            dl=subprocess.run(cmd,timeout=900,capture_output=True,text=True)
            last_err=(dl.stderr or dl.stdout or "")[-500:]
        except Exception as e:
            last_err=f"{type(e).__name__}: {e}"
        cand=[f"/tmp/a.{e}" for e in ("m4a","webm","mp3","opus") if os.path.exists(f"/tmp/a.{e}") and os.path.getsize(f"/tmp/a.{e}")>=1000]
        if cand: ok=True; src=cand[0]; print(idx,"DL_OK",client,flush=True); break
        print(idx,"DLFAIL",client,last_err.strip().splitlines()[-1:] ,flush=True)
        time.sleep(5*(attempt+1))
    if not ok:
        json.dump({"id":r['id'],"error":"download","detail":last_err,"url":r['url']},open(out,"w")); print(idx,"DLFAIL_ALL",flush=True); continue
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
