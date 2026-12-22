"""Synthetic silence stress on an idle local studio. No user audio or transcripts."""
import json
from uuid import uuid4
from urllib.request import Request,build_opener,ProxyHandler
from urllib.error import HTTPError

HOST="http://127.0.0.1:18255"
CLIENT=build_opener(ProxyHandler({}))


def call(token,n,action,data=b""):
    h={"Origin":HOST,"X-Sequence":str(n),"X-Stream-Id":token}
    r=Request(HOST+"/api/"+action,data=data,headers=h)
    with CLIENT.open(r,timeout=45) as reply:
        return json.load(reply)


def silence(packets):
    key=str(uuid4())
    assert call(key,0,"start")["stage"]=="first"
    seen=words=0
    for n in range(packets+1):
        out=call(key,n,"audio",bytes(5120)) if n<packets else call(key,n,"finish")
        assert out["stage"]=="first"
        for c in out["cards"]:
            seen+=1
            words+=int(bool(c["text"]))
            assert c["state"]!="complete"
    print(packets,"packets, events",seen,"nonempty",words,flush=True)


if __name__=="__main__":
    token=str(uuid4())
    call(token,0,"start")
    try:
        call(token,2,"audio",bytes(5120))
    except HTTPError as err:
        assert err.code==409
    else:
        raise AssertionError("Packet loss went unnoticed")
    for packets in (10,1125,10):
        silence(packets)
