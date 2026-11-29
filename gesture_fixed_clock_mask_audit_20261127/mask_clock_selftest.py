import collections, json, pathlib, random
def bins(events, start, end, n):
    if not (start < end and n > 0): raise ValueError('invalid observation interval')
    out=[0]*n
    for t in events:
        if not start <= t < end: raise ValueError('event outside half-open interval')
        out[(t-start)*n//(end-start)]+=1
    return out
def selftest():
    rng=random.Random(20261127); passed=0
    sample=list(range(0,150001,1000))
    fixed=90000*150//150000
    stretch=lambda t,a,b:(t-a)*150//(b-a)
    shifts=[stretch(90000,0,150000),stretch(90000,30000,150000),stretch(90000,0,120000)]
    assert shifts==[90,75,112] and fixed==90
    for _ in range(512):
        start=rng.randint(100,10000); d=50000; n=40; end=start+n*d
        events=sorted(rng.randint(start,end-1) for i in range(257))
        a=rng.randrange(30); w=rng.randrange(1,11)
        gap=[t for t in events if not start+a*d<=t<start+(a+w)*d]
        scattered=[events[i] for i in sorted(rng.sample(range(len(events)),len(gap)))]
        vg,vr=bins(gap,start,end,n),bins(scattered,start,end,n)
        assert len(vg)==len(vr)==n and sum(vg)==sum(vr)==len(gap)
        assert not any(vg[a:a+w])
        for masked,v in ((gap,vg),(scattered,vr)):
            # BG paced smoke formula, with its original anchor and 50 ms step.
            count=collections.Counter((t-start)//d for t in masked)
            assert v==[count[i] for i in range(n)]
        passed+=1
    assert bins([],0,40,40)==[0]*40
    for t in [-1,40]:
        try: bins([t],0,40,40)
        except ValueError: pass
        else: raise AssertionError('outside timestamp admitted')
    return {'status':'pass','paired_synthetic_cases':passed,'boundary_tests':3,
        'fixed_bin_for_90ms':fixed,'adaptive_example_original_lead_loss_trail_loss':shifts,
        'causal_guard':'Build frontier and eligible cutoff identities from the specified task observation protocol. Never fabricate arrivals or readiness in silence.',
        'not_run':['real stream or annotations','model','paced timing','accuracy','leaderboard submission']}
if __name__=='__main__':
    d=selftest()
    print(json.dumps(d,indent=2))
