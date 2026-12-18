"""The existing WSE comb/line routing generalized only in card count."""
from functools import lru_cache


@lru_cache(maxsize=65536)
def path(source, target):
    assert 0 <= source < 64*160 and 0 <= target < 64*160
    # Reuse the existing local/die routing exactly; inter-card line joins SU39.
    from wse_sim.engine.calendar import route
    result=[]
    if source//160 == target//160:
        base=source//160*160
        return tuple((a+base,b+base) for a,b in route(source-base,target-base))
    s,t=source//160,target//160
    base=s*160
    result.extend((a+base,b+base) for a,b in route(source-base,39))
    while s!=t:
        nxt=s+(1 if s<t else -1)
        result.append((s*160+39,nxt*160+39));s=nxt
    base=t*160
    result.extend((a+base,b+base) for a,b in route(39,target-base))
    return tuple(result)


def router(card,core):
    return card*160+(core//34)*40+core%34


def resources(s):
    s.resource('System',None,'system')
    s.resource('System/Cards','System','group')
    s.resource('System/Interconnect','System','fabric')
    for c in range(s.hw['cards']):
        base=f'System/Cards/Card {c}'
        s.resource(base,'System/Cards','card',card_id=c)
        s.resource(base+'/Interdie',base,'fabric',card_id=c)
        if not s.hw.get('no_hbm'):
            s.resource(base+'/HBM',base,'memory',card_id=c)
            s.resource(base+'/HBM/Aggregate port',base+'/HBM','hbm',card_id=c)
        for d in range(4):
            die=base+f'/Die {d}'
            s.resource(die,base,'die',card_id=c,die_id=d)
            s.resource(die+'/NoC',die,'noc',card_id=c,die_id=d)
            for local in range(34):
                core=d*34+local;k=die+f'/Core {core}'
                s.resource(k,die,'core',card_id=c,die_id=d,core_id=core)
                if s.hw.get('pe_model'):
                    from wse_sim.model.core import SHARED, PRIVATE
                    for pe in range(4):
                        base_pe = k+f'/PE {pe}'
                        s.resource(base_pe,k,'pe',card_id=c,die_id=d,core_id=core,pe_id=pe)
                        for unit in PRIVATE:
                            s.resource(base_pe+'/'+unit,base_pe,unit.lower(),card_id=c,die_id=d,
                                       core_id=core,pe_id=pe,unit_id=unit)
                    units=SHARED+('SRAM',)
                else:
                    units=('Cube','Vec','MEM','SRAM')
                for unit in units:
                    s.resource(k+'/'+unit,k,unit.lower(),card_id=c,die_id=d,core_id=core,unit_id=unit)
