import argparse, csv, json, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
DATA={'ETTh1':('ETTh1.csv','ETTh1',7,256),'ETTh2':('ETTh2.csv','ETTh2',7,256),'electricity':('electricity.csv','custom',321,128),'ETTm1':('ETTm1.csv','ETTm1',7,256),'weather':('weather.csv','custom',21,256)}
p=argparse.ArgumentParser(); p.add_argument('--datasets',nargs='+',choices=DATA,default=['ETTh1']); p.add_argument('--horizons',nargs='+',type=int,default=[96,720]); p.add_argument('--seeds',nargs='+',type=int,default=[2023,2024,2025]); p.add_argument('--variants',nargs='+',choices=['fixed','m1','baseline','m1_single'],default=['fixed']); p.add_argument('--epochs',type=int,default=30); p.add_argument('--entropy',type=float,default=0); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
for ds in a.datasets:
    file,kind,c,bs=DATA[ds]
    if not (ROOT/'dataset'/file).exists(): raise SystemExit('Missing dataset/'+file)
    for v in a.variants:
        periods=[6,12,24,48,168]; w=24 if ds not in ['ETTm1','weather'] else 4
        if v in ['m1','m1_single']:
            if ds not in ['ETTm1','weather']: continue
            cache=json.loads((ROOT/'auto_period_cache'/f'{ds}_L720_k5_v2.json').read_text()); periods=cache['estimate']['final_candidates']; w=2
        for h in a.horizons:
            for seed in a.seeds:
                model='SparseTSF' if v in ['baseline','m1_single'] else 'SparseTSF_M2'
                variant=v+'_entropy'+str(a.entropy)
                cmd=[sys.executable,'-u','run_longExp.py','--is_training','1','--model_id',f'M2_{v}_{ds}_{h}'+('_smoke' if a.smoke else ''),'--model',model,'--data',kind,'--root_path','./dataset/','--data_path',file,'--features','M','--seq_len','720','--pred_len',str(h),'--period_len',str(w),'--period_list',','.join(map(str,periods)),'--model_type','linear','--enc_in',str(c),'--batch_size',str(bs),'--train_epochs',str(a.epochs),'--patience','5','--learning_rate','0.02','--num_workers','0','--seed',str(seed),'--itr','1','--exp_name','M2','--m2_variant',v,'--entropy_lambda',str(a.entropy)]
                if a.smoke: cmd+=['--no_results_csv']
                print('RUN',ds,v,h,seed,flush=True); subprocess.run(cmd,cwd=ROOT,check=True)
