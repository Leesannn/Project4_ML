import json, sys, urllib.request, collections
out=open("responses.jsonl","w"); cnt=collections.Counter(); tab=collections.Counter()
for line in open("requests.jsonl"):
    r=json.loads(line); body=json.dumps(r["request"]).encode()
    req=urllib.request.Request("http://localhost:8000/predict",data=body,headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req) as h: code=h.status; resp=json.loads(h.read())
    except urllib.error.HTTPError as e: code=e.code; resp=json.loads(e.read())
    cp=r["request"]["checkpoint"]; dec=resp.get("decision"); cnt[(cp,code)]+=1; tab[(cp,r["label"],dec)]+=1
    out.write(json.dumps({"label":r["label"],"code":code,"request":r["request"],"response":resp})+"\n")
print(dict(cnt)); 
for k in sorted(tab, key=str): print(k, tab[k])
