"""SPA-RL dual reading: does the locked/escape verdict depend on the normalizing subset?"""
import itertools, math, json
EPS=1e-12
def zscore(v):
    n=len(v); m=sum(v)/n; var=sum((x-m)**2 for x in v)/n
    return [0.0]*n if var<=EPS else [(x-m)/math.sqrt(var) for x in v]
def opposes(a,b):
    return abs(a)>EPS and abs(b)>EPS and (a>0)!=(b>0)

def run(reading, profiles=('uniform','front','back'), Gs=(4,8)):
    tot=ev=0; wit=[]
    for G in Gs:
        for T in ([(3,)*G, tuple(range(1,G+1))] if G<=8 else []):
            for R in itertools.product([0,1],repeat=G):
                k=sum(R)
                A_E=zscore([float(x) for x in R])
                for prof in profiles:
                    contrib={}
                    for i in range(G):
                        n=T[i]
                        w=[1.0/n]*n if prof=='uniform' else \
                          ([(n-t) for t in range(n)] if prof=='front' else [(t+1) for t in range(n)])
                        s=sum(w); w=[x/s for x in w]
                        for t in range(n): contrib[(i,t)]=w[t]*float(R[i])
                    tot+=1
                    if reading=='global_z':
                        ks=list(contrib); zs=zscore([contrib[x] for x in ks])
                        adv=dict(zip(ks,zs))
                    elif reading=='per_rollout_z':
                        adv={}
                        for i in range(G):
                            ks=[(i,t) for t in range(T[i])]
                            for kk,z in zip(ks,zscore([contrib[x] for x in ks])): adv[kk]=z
                    elif reading=='additive_on_A_E':
                        # contributions ride on top of the episode advantage (non-negative shares)
                        adv={p:A_E[p[0]]*contrib[p]*T[p[0]] for p in contrib}
                    for p,v in adv.items():
                        if opposes(v,A_E[p[0]]):
                            ev+=1
                            if len(wit)<2: wit.append(dict(G=G,T=list(T),R=list(R),k=k,profile=prof,step=list(p),A_E=round(A_E[p[0]],4),val=round(v,4)))
    return dict(reading=reading,cells=tot,counter_verdict_events=ev,witnesses=wit)

out=[run(r) for r in ('global_z','per_rollout_z','additive_on_A_E')]
print(json.dumps(out,indent=1,ensure_ascii=False))
