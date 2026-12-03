import csv,json
import random # NEW
from policies import split_resources
from posttrain_sim import run_sync,run_async
with open('rollout_jobs.json') as f: jobs=json.load(f)
with open('config.json') as f: cfg=json.load(f)

# All NEW
def make_traces(j,seed=67):
    rng=random.Random(seed)
    n=len(j)
    # 1. Original Lab 3 trace (uniform/stationary baseline)
    uniform=[dict(i) for i in j]
    # 2. Heavy-tail reasoning trace (20% 360ms stragglers)
    heavy_tail=[{'duration_ms':(360 if rng.random() < 0.2 else rng.randint(80,130)),'tokens':rng.randint(50,140)} for i in range(n)]
    # 3. Bursty arrivals (waves of 12 prompts every 180ms)
    bursty=[{'duration_ms':rng.choice([70,90,210,250]),'tokens':rng.randint(50,120),'arrival_ms':(i//12)*180.0} for i in range(n) ]
    return {'uniform':uniform,'heavy_tail':heavy_tail,'bursty':bursty}

rows=[]
traces=make_traces(jobs,seed=67)
rr,tt=split_resources(cfg['total_workers'],0.75) # 6R_2T trainer-bound regime
# NEW: Three workload regimes x three policies (9 runs)
for trace_name,jobs in traces.items():
    for pol in ['fifo','lifo','student']:
        m=run_async(jobs,rr,tt,cfg['train_ms_per_trajectory'],cfg['update_every'],1,policy=pol,freshness_weight=150.0,wait_weight=1.0)
        rows.append({'experiment':'P2_WORKLOAD','trace':trace_name,'policy':pol,'freshness_weight':150.0 if pol=='student' else 0.0,'rollout_workers':rr,'trainer_workers':tt,'max_staleness':1,**m})
# NEW: Ablation: freshness_weight sensitivity on heavy_tail (4 runs)
for wf in [0,50,150,500]:
    m=run_async(traces['heavy_tail'],rr,tt,cfg['train_ms_per_trajectory'],cfg['update_every'],1,policy='student',freshness_weight=wf,wait_weight=1.0)
    rows.append({'experiment':'P2_ABLATION','trace':'heavy_tail','policy':f'student_wf{int(wf)}','freshness_weight':wf,'rollout_workers':rr,'trainer_workers':tt,'max_staleness':1,**m})
# NEW: 'configuration' -> 'trace','policy','freshness_weight'
fields=['experiment','trace','policy','freshness_weight','rollout_workers','trainer_workers','max_staleness','trajectories_s','generated_tokens_s','rollout_util','trainer_util','mean_queue_wait_ms','p95_rollout_ms','mean_policy_age','rejected_fraction']
with open('results.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
for x in rows: print(x)
print('wrote results.csv')