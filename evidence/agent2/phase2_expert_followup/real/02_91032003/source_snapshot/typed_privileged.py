"""Opt-in expert decoder repair. Student observation layout remains unchanged.

Preserve the item type already present in Malmo's nearby entity packet instead
of losing log/log2 to generic item. Keep nearest_drop's historical MEAT meaning.
Only the dedicated expert-validation process installs this extension.
"""
def install():
    from mc_rl import privileged as p
    if getattr(p,'_agent2_log_types_installed',False):return
    if any(k in p.ENTITY_CODES for k in ('log','log2')):
        raise RuntimeError('unexpected existing log entity mapping')
    if any(v in p.ENTITY_NAMES for v in (17,18)):
        raise RuntimeError('reserved log codes conflict')
    p.ENTITY_CODES.update(log=17,log2=18)
    p.ENTITY_NAMES.update({17:'log',18:'log2'})
    original=p.summarize_privileged
    def summarize(raw):
        result=original(raw)
        logs=[e for e in raw.get('entities',[]) if e['name'] in ('log','log2')]
        result['nearest_log_drop']=min((e['dx']**2+e['dz']**2+.25*e['dy']**2)**.5 for e in logs) if logs else None
        return result
    p.summarize_privileged=summarize
    p._agent2_log_types_installed=True
