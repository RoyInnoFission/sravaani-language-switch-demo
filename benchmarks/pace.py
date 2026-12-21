"""Paced ABBA. Compare text, speaker decisions, sample boundaries and emitted bytes in memory."""
import sys
import gc
from time import perf_counter as now,process_time,sleep
import numpy as np
import onnxruntime as ort
from benchmarks.paired import setup,save,available,guard,options,Protected
from playback.economy import Economy


def stats(v):
    return np.round(np.percentile(v,[50,95,100]),2).tolist() if v else []


def measure(model,x,refs,cls):
    start=now()
    s=cls(model,options(refs))
    init=now()-start
    queue,work,cpu,dec,fin,delivery,ram,avail=[[] for _ in range(8)]
    begin=last=now()
    base=c=process_time()
    for i in range(0,len(x)+2560,2560):
        buf=x[i:i+2560].tobytes()
        due=begin+min(len(x),i+2560)/16000
        sleep(max(0,due-now()))
        guard()
        t=now()
        queue.append((t-due)*1000)
        out=s.feed(buf,not buf)
        at=now()
        work.append((at-t)*1000)
        if at-last>.8:
            cpu.append(100*(process_time()-c)/(at-last))
            last,c=at,process_time()
        ram.append(out["stats"]["ram"])
        avail.append(available())
        for e in out["timeline"]["events"]:
            if e["type"]=="end" and not e["forced"]:
                dec.append(e["compute_ms"])
                fin.append(e["finalize_ms"])
        for card in out["cards"]:
            b=card["boundary"]
            if card["text"] and b and b["offset"] is not None:
                delivery.append(1000*(at-begin)-b["offset"]/16)
    elapsed=at-begin
    seconds=len(x)/16000
    result=dict(name=cls.__name__,init=round(init,3),seconds=seconds,
                cpu=round(100*(process_time()-base)/elapsed),peak=round(max(cpu)),
                ram=max(ram),free=min(avail),active=round(sum(work)/1000/seconds,3),
                paced=round(elapsed/seconds,3),queue=stats(queue),packet=stats(work),
                decision=stats(dec),finalize=stats(fin),delivery=stats(delivery),
                calls=s.profile.snapshot(),hits=[getattr(s,k).cache_info().hits for k in
                  ("bank_cache","region_cache") if hasattr(s,k)])
    signature=(bytes(s.routed),[(v["text"],v["sample_end"],v["speaker"]["status"],
              (v["boundary"] or {}).get("offset")) for v in s.cards.values()])
    s.discard_audio()
    return result,signature


def main(m,tests):
    _,x,spans,refs=tests[0]
    rows=[]
    print(ort.__version__,ort.get_available_providers(),flush=True)
    for cls in (Protected,Economy,Economy,Protected):
        row,sig=measure(m,x[:spans[3][4]],refs,cls)
        if not rows:
            baseline=sig
        row["same"]=sig==baseline
        rows.append(row)
        save("8b",rows)
        print({k:v for k,v in row.items() if k!="calls"},flush=True)
        gc.collect()


if __name__=="__main__":
    main(*setup(sys.argv[1]))
