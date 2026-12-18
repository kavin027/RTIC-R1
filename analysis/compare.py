"""Read recorded accuracies. No timing ratios are computed across sessions."""
from pathlib import Path
import csv
from collections import defaultdict
D=defaultdict(dict)
with (Path(__file__).resolve().parents[1]/'evidence/external-readouts.csv').open() as f:
    for r in csv.DictReader(f):
        D[r['registry'],r['catalog']][r['method']]=float(r['accuracy_pct'])
n={'BANK':3080,'HWU':1076,'SNIPS':224,'QIC':345,'Cure':448,'SOF':248}
for budget in ['full','cap10']:
    total=0
    wins=0
    for c,size in n.items():
        r=D[budget,c]
        best=max(['SCA','InCA','DLNR'],key=r.get)
        wins+=r['RTIC-R1']>r[best]
        recovered=round(r['SCA']*size/100)
        assert abs(r['SCA']-recovered*100/size)<.0051
        total+=recovered
        print(budget,c,'RTIC-R1',r['RTIC-R1'],'highest external',best,r[best])
    assert wins=={'full':5,'cap10':4}[budget]
    if budget=='full':
        assert total==4261
    print('PASS. Wins over the best of three local systems:',wins,'of',len(n))
