from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]; out=root/'m2_figures'; out.mkdir(exist_ok=True)
final=[]
for p in (root/'m2_weights').glob('*.csv'):
    if '_smoke' in p.name: continue
    df=pd.read_csv(p); train=df[df.stage!='best_checkpoint']; best=df[df.stage=='best_checkpoint'].copy(); best['run']=p.stem; final.append(best)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for w,g in train.groupby('w'): ax.plot(g.epoch,g.weight,label=f'w={w}')
    ax.set(xlabel='Epoch',ylabel='Softmax weight',ylim=(0,1)); ax.legend(); fig.tight_layout(); fig.savefig(out/(p.stem+'.png'),dpi=160); plt.close(fig)
if final: pd.concat(final).to_csv(out/'final_weights.csv',index=False)
df=pd.read_csv(root/'results.csv'); df=df[df.exp=='M2']; keys=['model','dataset','L','H','w','variant']; df=df.drop_duplicates(keys+['seed'],keep='last'); df.groupby(keys,dropna=False).agg(n=('seed','nunique'),mse_mean=('mse','mean'),mse_std=('mse','std'),mae_mean=('mae','mean'),mae_std=('mae','std'),params=('params','mean'),epoch_time_s=('epoch_time_s','mean')).reset_index().to_csv(out/'summary.csv',index=False)

# Compare with existing M1 baseline and auto_v2 rows from the supplied snapshot.
allrows=pd.read_csv(root/'results.csv'); base=allrows[(allrows.exp=='M1') & (allrows.variant.isin(['default','auto_v2']))].copy(); base=base[base.seed.isin([2023,2024,2025])]; base=base.drop_duplicates(keys+['seed'],keep='last'); base.groupby(keys,dropna=False).agg(n=('seed','nunique'),mse_mean=('mse','mean'),mse_std=('mse','std'),mae_mean=('mae','mean'),mae_std=('mae','std'),params=('params','mean'),epoch_time_s=('epoch_time_s','mean')).reset_index().to_csv(out/'m1_reference.csv',index=False)
