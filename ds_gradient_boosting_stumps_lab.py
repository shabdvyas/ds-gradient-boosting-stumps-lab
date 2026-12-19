#!/usr/bin/env python3
"""Gradient boosting with decision stumps fitted to residuals, built from scratch in pure Python."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

class Stump:
    def __init__(self,feat,thr,left,right): self.feat,self.thr,self.left,self.right=feat,thr,left,right
    def predict_one(self,x): return self.left if x[self.feat]<=self.thr else self.right

def best_stump(X,res):
    best=None
    for f in range(len(X[0])):
        vals=sorted(set(x[f] for x in X))
        for a,b in zip(vals[::3],vals[3::3]):
            thr=(a+b)/2
            L=[r for x,r in zip(X,res) if x[f]<=thr]; R=[r for x,r in zip(X,res) if x[f]>thr]
            if not L or not R: continue
            sse=sum((r-mean(L))**2 for r in L)+sum((r-mean(R))**2 for r in R)
            if best is None or sse<best[0]: best=(sse,Stump(f,thr,mean(L),mean(R)))
    return best[1]

class GradientBoosting:
    def __init__(self,rounds=60,lr=0.15): self.rounds,self.lr,self.stumps,self.init=rounds,lr,[],0.0
    def fit(self,X,y):
        self.init=mean(y); pred=[self.init]*len(y); self.history=[]
        for _ in range(self.rounds):
            res=[y[i]-pred[i] for i in range(len(y))]
            s=best_stump(X,res); self.stumps.append(s)
            pred=[pred[i]+self.lr*s.predict_one(X[i]) for i in range(len(y))]
            self.history.append(rmse(y,pred))
        return self
    def predict(self,X):
        return [self.init+self.lr*sum(s.predict_one(x) for s in self.stumps) for x in X]

def make_data(n=140):
    X,y=[],[]
    for _ in range(n):
        a,b,c=[random.uniform(-2,2) for _ in range(3)]
        X.append([a,b,c]); y.append(3*math.sin(a)+ (2 if b>0 else -1) +0.5*c*c+random.gauss(0,0.25))
    return X,y

def main():
    print("=== Gradient Boosting Stumps Lab ===")
    X,y=make_data(); Xtr,ytr,Xte,yte=X[:100],y[:100],X[100:],y[100:]
    for lr in (0.05,0.15,0.4):
        m=GradientBoosting(40,lr).fit(Xtr,ytr)
        print(f"lr={lr}: train RMSE={rmse(ytr,m.predict(Xtr)):.3f} test RMSE={rmse(yte,m.predict(Xte)):.3f}")
    m=GradientBoosting(60,0.15).fit(Xtr,ytr)
    print("RMSE by round:", [round(m.history[i],3) for i in (0,4,9,19,39,59)])
    usage=[0,0,0]
    for s in m.stumps: usage[s.feat]+=1
    print("Split usage per feature:",usage)
    print("Sample predictions:",fmt(m.predict(Xte[:5])))
    print("Sample actuals    :",fmt(yte[:5]))

if __name__=="__main__":
    main()
