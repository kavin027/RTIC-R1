"""Reconstruct the signed interaction ledger and the article's additive contrasts."""
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
read=lambda f:pd.read_csv(here/(f+'.csv'))
p=read('patterns')
cells=read('cells').set_index(['task','budget','method'])
ivs=read('effects').set_index(['task','budget','other','test'])
original=read('original_intervals').set_index(['task','budget','contrast'])
for (task,budget),z in p.groupby(['task','budget']):
    for x in ['N','F']:
        delta=(z.RT-z.RE)-(z[x+'T']-z[x+'E'])
        count=z.groupby(delta)['count'].sum().reindex(range(-2,3),fill_value=0).to_numpy()
        units=int(np.arange(-2,3)@count)
        t=lambda i: int(cells.loc[(task,budget,i),'correct'])
        a=t('RE')-t(x+'E')
        b=t('RS')-t(x+'S')-a
        c=(t('RT')-t('RS'))-(t(x+'T')-t(x+'S'))
        assert units==b+c==ivs.loc[(task,budget,x,'I'),'units']
        assert a+b+c==t('RT')-t(x+'T')
        if task=='MICCS' and x=='N':
            assert list(count)==([4,303,8067,417,9] if budget=='cap10' else [4,282,8085,416,13])
        print(task,budget,x,count,units,(a,b,c),a+b+c)
for (task,budget,k),row in original.iterrows():
    new=ivs.loc[(task,budget,'N','T' if k=='RT-NT' else 'I')]
    assert row.net==new.units and abs(row.acc-new.pp)<1e-7
    assert row.lo<=new.pp<=row.hi
print('PASS: original N estimates, triple decomposition and signed ledgers.')
