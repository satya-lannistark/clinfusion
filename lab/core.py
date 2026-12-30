import math,random,statistics,base64,struct,zlib,json
from .local_model import complete
def sigmoid(x):return 1/(1+math.exp(-max(-60,min(60,x))))
def features(row):
    img=row.get("image")
    sig=row.get("wave")
    note=row.get("note")
    if img is not None and (not isinstance(img,list) or not img or len(img)>10000):raise ValueError("Image must be a bounded flattened grid")
    if sig is not None and (not isinstance(sig,list) or not sig or len(sig)>10000):raise ValueError("Wave must be bounded")
    if note is not None and not isinstance(note,str):raise ValueError("Note must be text")
    return [statistics.mean(img)-0.5 if img is not None else 0,statistics.mean(sig) if sig is not None else 0,(note.split().count("pattern-alpha")-note.split().count("pattern-beta"))/4 if note is not None else 0]
def sample(rng):
    latent=rng.uniform(-1,1)
    image=[min(1,max(0,0.5+latent*.3+rng.gauss(0,.15))) for _ in range(16)]
    wave=[latent*.4+rng.gauss(0,.3) for _ in range(16)]
    note=" ".join("pattern-alpha" if rng.random()<.5+latent*.25 else "pattern-beta" for _ in range(4))
    return {"image":image,"wave":wave,"note":note},int(latent+rng.gauss(0,.25)>0)
def train(rows):
    w=[0.0]*4
    for _ in range(220):
        grad=[0.0]*4
        for row,y in rows:
            x=[1]+features(row)
            error=sigmoid(sum(a*b for a,b in zip(w,x)))-y
            for j in range(4):grad[j]+=error*x[j]
        for j in range(4):w[j]-=.3*(grad[j]/len(rows)+(.005*w[j] if j else 0))
    return w
def probability(w,row):
    return sigmoid(w[0]+sum(a*b for a,b in zip(w[1:],features(row))))
def synthetic_png(values):
    # Convert a square, normalized fictional image fixture to a genuine PNG.
    n=math.isqrt(len(values))
    if n*n!=len(values) or not 1<=n<=100:raise ValueError("Vision mode requires a square synthetic image")
    if not all(isinstance(v,(int,float)) and math.isfinite(v) and 0<=v<=1 for v in values):raise ValueError("Pixels must be finite values between zero and one")
    raw=b"".join(bytes([0])+bytes(round(v*255) for v in values[i*n:(i+1)*n]) for i in range(n))
    def chunk(tag,content):
        return struct.pack(">I",len(content))+tag+content+struct.pack(">I",zlib.crc32(tag+content)&0xffffffff)
    # PNG header, grayscale 8-bit, zlib-compressed rows.
    png=bytes([137,80,78,71,13,10,26,10])+chunk(b"IHDR",struct.pack(">IIBBBBB",n,n,8,0,0,0,0))+chunk(b"IDAT",zlib.compress(raw))+chunk(b"IEND",b"")
    return "data:image/png;base64,"+base64.b64encode(png).decode()
def run(payload):
    rng=random.Random(44)
    train_rows=[sample(rng) for _ in range(240)]
    holdout=[sample(rng) for _ in range(100)]
    w=train(train_rows)
    scores={}
    for removed in [None,"image","wave","note"]:
        pred=[int(probability(w,{k:v for k,v in row.items() if k!=removed})>=.5)==y for row,y in holdout]
        scores["all" if removed is None else "without_"+removed]=sum(pred)/len(pred)
    row=payload.get("sample",{})
    xs=features(row)
    if not any(k in row and row[k] is not None for k in ("image","wave","note")):raise ValueError("At least one modality required")
    if not all(math.isfinite(x) for x in xs):raise ValueError("Finite features required")
    names=["image_mean","wave_mean","note_pattern_balance"]
    result={"synthetic":True,"heldout_accuracy":scores,"train_size":240,"test_size":100,"class1_probability":round(probability(w,row),6),"feature_contributions":dict(zip(names,[round(a*b,6) for a,b in zip(w[1:],xs)])),"missing_modalities":[k for k in ("image","wave","note") if row.get(k) is None],"qualification":"Fictional pattern class, not a clinical prediction"}

    if payload.get("use_local_model") is True:
        if row.get("image") is None:raise ValueError("Optional vision model requires synthetic pixels")
        prompt="This is an abstract fictional image, not a medical image. Describe only the visible bright/dark pattern and the supplied fictional waveform/text features. Do not provide clinical interpretation. "+json.dumps({"wave_feature":xs[1],"note_feature":xs[2]})
        result["unverified_multimodal_model_draft"]=complete(prompt,synthetic_png(row["image"]))
    return result
