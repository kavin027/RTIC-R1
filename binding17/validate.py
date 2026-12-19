"""Check all displayed reassignment values and net-gain accounting."""
import csv,re
from pathlib import Path
from decimal import Decimal as D

ROOT=Path(__file__).resolve().parent
Z={(r['task'],r['budget'],r['score']):r for r in csv.DictReader((ROOT/'summary.csv').open())}
assert len(Z)==16*6
body=(ROOT.parent/'paper/binding.tex').read_text('utf8') if (ROOT.parent/'paper/binding.tex').exists() else ''
for (t,b,s),row in Z.items():
    f=lambda col:D(row[col])
    assert abs(f('ownAcc')-f('swappedAcc')-f('drop'))<D('.000002')
    assert abs(f('fix')-f('loss')-f('drop')*f('requests')/100)<D('.0001')
    assert abs(f('dropMR')-f('ownMR')+f('swappedMR'))<D('.000002')
    assert 0<=f('changedTriplePct')<=f('eligiblePct')<=100
    assert 0<=f('filledWinnerTripleChangedPct')<=100
    if s=='RT':
        near=Z[t,b,'NT']
        assert abs(f('drop')-D(near['drop'])-f('CESminusNearDrop'))<D('.000002')
        if t in ('Six','MICCS'):
            pair=Z[t,b,'pair-RT']
            vals=[D(near['drop']),f('drop'),f('CESminusNearDrop'),f('diff025'),f('diff975'),D(pair['drop'])]
            print(t,b,' '.join(format(v,'.2f') for v in vals))
            if body:
                rows=[l for l in body.splitlines() if '&' in l and ('Full &' in l or 'Cap-10 &' in l)]
                line=rows[(2 if t=='MICCS' else 0)+(b=='cap10')]
                assert re.findall(r'-?\d+\.\d+',line)==[format(v,'.2f') for v in vals]
if body:
    assert '0.30' in body and round(float(Z['MICCS','cap10','RT']['swappedAcc'])-float(Z['MICCS','cap10','NT']['swappedAcc']),2)==.30
    for t in ['Six','MICCS']:
        assert ('%.1f'%float(Z[t,'full','pair-RT']['filledWinnerTripleChangedPct'])) in body
print('PASS 96 aggregate rows and paired assignment contrasts')
