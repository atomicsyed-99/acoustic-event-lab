"""Synthetic acoustic fault-event classification; no external audio or ML libraries."""
import argparse
import cmath
from functools import lru_cache
import json
import math
from pathlib import Path
import random
import statistics as st
import struct
import wave

RATE = 4000
FRAME = 256
HOP = 128
LABELS = ("steady", "dropout", "sweep")


@lru_cache(maxsize=12)
def twiddles(n):
    return [cmath.exp(-2j*math.pi*k/n) for k in range(n//2)]


def fft(x):
    """Radix-2 Cooley-Tukey, using decimation in time."""
    n = len(x)
    if n < 1 or n & (n-1):
        raise ValueError("FFT length must be a positive power of two")
    if n == 1:
        return [complex(x[0])]
    even, odd = fft(x[::2]), fft(x[1::2])
    a = [w*z for w,z in zip(twiddles(n),odd)]
    return [e+z for e,z in zip(even,a)] + [e-z for e,z in zip(even,a)]


def rms(x):
    return math.sqrt(sum(v*v for v in x)/len(x))


def frames(x, size=FRAME, hop=HOP):
    if size<2 or hop<1 or len(x)<size:
        raise ValueError("invalid frame, hop or clip length")
    return [x[i:i+size] for i in range(0,len(x)-size+1,hop)]


def spectrogram(x):
    win = [.5-.5*math.cos(2*math.pi*i/(FRAME-1)) for i in range(FRAME)]
    return [[abs(z)**2 for z in fft([v*w for v,w in zip(f,win)])[:FRAME//2+1]]
            for f in frames(x)]


def mel(f):
    return 2595*math.log10(1+f/700)


@lru_cache(maxsize=1)
def mel_filters():
    # Equally spaced centers in mel units, triangular weights on FFT bins.
    lo,hi=mel(0),mel(RATE/2)
    edges=[lo+(hi-lo)*i/17 for i in range(18)]
    hzmel=[mel(k*RATE/FRAME) for k in range(FRAME//2+1)]
    return [[max(0,min((p-a)/(b-a),(c-p)/(c-b))) for p in hzmel]
            for a,b,c in zip(edges,edges[1:],edges[2:])]


def mfcc(power):
    bands=[math.log(max(1e-12,sum(v*w for v,w in zip(power,f)))) for f in mel_filters()]
    # DCT-II; exclude c0 (overall log energy). No orthonormal normalization needed.
    return [sum(v*math.cos(math.pi*k*(i+.5)/len(bands)) for i,v in enumerate(bands))
            for k in range(1,9)]


def features(x):
    if len(x)<FRAME or not all(math.isfinite(v) for v in x):
        raise ValueError("need at least one finite frame")
    zcr=sum((a>=0)!=(b>=0) for a,b in zip(x,x[1:]))/(len(x)-1)
    temporal=[rms(x),zcr]
    power=spectrogram(x)
    cs=[mfcc(p) for p in power]
    centroids=[sum(k*RATE/FRAME*v for k,v in enumerate(p))/max(1e-12,sum(p)) for p in power]
    energy=[math.log(max(1e-9,rms(f))) for f in frames(x)]
    spectral=[st.mean(c) for c in zip(*cs)]+[st.pstdev(c) for c in zip(*cs)]
    spectral += [st.mean(centroids),st.pstdev(centroids),st.pstdev(energy)]
    return {"time":temporal,"spectral":spectral}


def synth(label,rng,stress=False):
    if label not in LABELS:
        raise ValueError("unknown event")
    f=rng.uniform(240,460)
    delta=rng.uniform(170,230) if stress else rng.uniform(220,340)
    phase=rng.uniform(0,2*math.pi)
    # A sweep is one diagnostic test signal, not a melody or musical phrase.
    x=[math.sin(2*math.pi*(f*i/RATE + (delta*(i/RATE)**2/2-delta*i/RATE/2 if label=="sweep" else 0))+phase)
       for i in range(RATE)]
    if label=="dropout":
        for _ in range(rng.randint(2,4)):
            start=rng.randint(160,RATE-520)
            length=rng.randint(100,220) if stress else rng.randint(160,360)
            x[start:start+length]=[0.0]*min(length,RATE-start)
    # Identical amplitude distribution across classes; noisy clips independently sampled.
    target=rng.uniform(.15,.34)
    scale=target/max(1e-9,rms(x))
    sigma=rng.uniform(.06,.16) if stress else rng.uniform(.002,.025)
    return [max(-.999,min(.999,scale*v+rng.gauss(0,sigma))) for v in x]


def make_split(seed,n,stress=False):
    rng=random.Random(seed)
    return [(f"{seed}:{label}:{i}",label,synth(label,rng,stress)) for label in LABELS for i in range(n)]


def fit(rows):
    # Fit preprocessing on training rows only.
    cols=list(zip(*(v for _,v in rows)))
    mu=[st.mean(c) for c in cols]
    sd=[max(st.pstdev(c),1e-9) for c in cols]
    return {"mean":mu,"std":sd,"rows":[[y,standardize(v,mu,sd)] for y,v in rows]}


def standardize(v,mu,sd):
    if len(v)!=len(mu) or len(mu)!=len(sd):
        raise ValueError("feature dimension mismatch")
    return [(x-m)/s for x,m,s in zip(v,mu,sd)]


def predict(model,v,k):
    if not 1<=k<=len(model["rows"]):
        raise ValueError("invalid k")
    z=standardize(v,model["mean"],model["std"])
    nearest=sorted((sum((a-b)**2 for a,b in zip(z,row)),label,i)
                   for i,(label,row) in enumerate(model["rows"]))[:k]
    counts={label:sum(y==label for _,y,_ in nearest) for label in LABELS}
    return min(LABELS,key=lambda y:(-counts[y],sum(d for d,lab,_ in nearest if lab==y),y))


def evaluate(model,rows,k):
    matrix={y:{p:0 for p in LABELS} for y in LABELS}
    for label,v in rows:
        matrix[label][predict(model,v,k)]+=1
    return {"accuracy":sum(matrix[y][y] for y in LABELS)/len(rows),
            "confusion":matrix,"recall":{y:matrix[y][y]/sum(matrix[y].values()) for y in LABELS}}


def read_wav(path):
    with wave.open(str(path),"rb") as f:
        if (f.getnchannels(),f.getsampwidth(),f.getframerate())!=(1,2,RATE):
            raise ValueError("expected mono signed 16-bit PCM at 4000 Hz; no implicit resampling")
        n=f.getnframes()
        if n<FRAME or n>RATE*10:
            raise ValueError("clip length must be between one frame and 10 seconds")
        return [v/32768 for v in struct.unpack("<"+"h"*n,f.readframes(n))]


def write_wav(path,x):
    with wave.open(str(path),"wb") as f:
        f.setparams((1,2,RATE,0,"NONE","not compressed"))
        f.writeframes(struct.pack("<"+"h"*len(x),*(max(-32768,min(32767,round(v*32768))) for v in x)))


def visual(out,examples):
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="290" viewBox="0 0 780 290">',
         '<rect width="780" height="290" fill="#101827"/>',
         '<text x="18" y="25" font-size="18" fill="#f0f9ff" font-family="sans-serif">Held-out diagnostic signals: waveform and spectrogram</text>']
    for i,(label,x) in enumerate(examples):
        left=20+260*i
        svg.append(f'<text x="{left}" y="48" fill="#a5f3fc" font-family="sans-serif" font-size="15">{label}</text>')
        pts=' '.join(f'{left+j*.055:.2f},{91-v*35:.2f}' for j,v in enumerate(x) if j%10==0)
        svg.append(f'<polyline points="{pts}" fill="none" stroke="#67e8f9" stroke-width=".7"/>')
        power=spectrogram(x)
        cap=max(1e-12,max(v for p in power for v in p))
        for j,p in enumerate(power):
            for k in range(64):
                db=10*math.log10(max(1e-7,p[k]/cap)); t=max(0,min(1,(db+45)/45))
                red=int(25+230*t); green=int(25+160*t); blue=int(45+100*(1-t))
                svg.append(f'<rect x="{left+j*7}" y="{240-k*1.7:.1f}" width="7" height="1.7" fill="rgb({red},{green},{blue})"/>')
        svg.append(f'<text x="{left}" y="258" fill="#dceeff" font-size="11" font-family="sans-serif">0–1 s | 0–984 Hz; relative power</text>')
    svg.append('</svg>')
    out.write_text("\n".join(svg))


def benchmark(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    seeds={"train":71,"validation":83,"test":97,"stress":109}
    samples={name:make_split(seed,40 if name=="train" else 15 if name=="validation" else 30,name=="stress")
             for name,seed in seeds.items()}
    rows={name:[(label,features(x)) for _,label,x in clips] for name,clips in samples.items()}
    report={"seeds":seeds,"counts":{s:len(v) for s,v in rows.items()},"methods":{}}
    bundle={"rate":RATE,"frame":FRAME,"hop":HOP,"models":{}}
    for method in ("time","spectral"):
        vectors={s:[(label,fs[method]) for label,fs in data] for s,data in rows.items()}
        model=fit(vectors["train"])
        k=max((1,3,5,7),key=lambda k:(evaluate(model,vectors["validation"],k)["accuracy"],-k))
        bundle["models"][method]={"k":k,**model}
        report["methods"][method]={"k":k,**{s:evaluate(model,vectors[s],k) for s in ("validation","test","stress")}}
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    (out/"model.json").write_text(json.dumps(bundle,separators=(",",":"))+"\n")
    visual(out/"spectrogram.svg",[(label,x) for _,label,x in samples["test"][::30]])
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest="command",required=True)
    b=s.add_parser("benchmark"); b.add_argument("--out",default="results")
    g=s.add_parser("sample"); g.add_argument("label",choices=LABELS);g.add_argument("path");g.add_argument("--seed",type=int,default=201)
    c=s.add_parser("inspect");c.add_argument("path");c.add_argument("--model",default="results/model.json")
    args=p.parse_args()
    if args.command=="benchmark":
        print(json.dumps(benchmark(args.out),indent=2))
    elif args.command=="sample":
        write_wav(args.path,synth(args.label,random.Random(args.seed)))
    else:
        bundle=json.loads(Path(args.model).read_text())
        if (bundle["rate"],bundle["frame"],bundle["hop"])!=(RATE,FRAME,HOP):
            raise ValueError("incompatible model feature config")
        fs=features(read_wav(args.path))
        print(json.dumps({m:predict(model,fs[m],model["k"]) for m,model in bundle["models"].items()},indent=2))


if __name__=="__main__":
    main()
