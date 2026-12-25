"""Small categorical PPO with explicit NumPy derivatives; no DP access in training."""
from dataclasses import dataclass
import numpy as np
from .market import transition, targets_for_indices, utility_increment
from .evaluation import certainty_equivalent

def feature(t,b,x):
    return np.column_stack((2*t-1+np.zeros_like(b), 2*b-1, 5*np.log(x))).astype(np.float32)

def softmax(logits):
    z=logits-logits.max(axis=1,keepdims=True)
    e=np.exp(z)
    return e/e.sum(axis=1,keepdims=True)

class MLP:
    def __init__(self,rng,out_dim,hidden=(32,32),out_scale=.1):
        dims=(3,*hidden,out_dim)
        self.params=[]
        for i,(d,n) in enumerate(zip(dims[:-1],dims[1:])):
            scale=(np.sqrt(2/(d+n)) if i<len(dims)-2 else out_scale/np.sqrt(d))
            self.params += [rng.normal(0,scale,(d,n)).astype(np.float32),np.zeros(n,np.float32)]
    def forward(self,x,cache=False):
        h=[x]
        for i in range(0,len(self.params),2):
            y=h[-1]@self.params[i]+self.params[i+1]
            h.append(np.tanh(y) if i+2<len(self.params) else y)
        return (h[-1],h) if cache else h[-1]
    def backward(self,h,dout):
        grads=[None]*len(self.params)
        for i in reversed(range(len(self.params)//2)):
            if i<len(self.params)//2-1: dout=dout*(1-h[i+1]**2)
            grads[2*i]=h[i].T@dout;grads[2*i+1]=dout.sum(axis=0)
            dout=dout@self.params[2*i].T
        return grads
    def state(self):
        return {str(i):a.copy() for i,a in enumerate(self.params)}
    def load(self,d):
        for i,p in enumerate(self.params):
            q=np.asarray(d[str(i)],dtype=np.float32)
            if q.shape!=p.shape or not np.all(np.isfinite(q)): raise ValueError('invalid weights')
            p[...] = q

class OrderedActor(MLP):
    """Categorical ordered-action logits; wealth-independent actor, wealth-aware critic.
    The three MLP outputs parameterize center, width, and explicit HOLD log-odds.
    No trading boundary or DP target is supplied.
    """
    def __init__(self,rng,actions,hidden=(32,32),width_min=.02,width_range=.30,initial_hold_probability=1/52):
        super().__init__(rng,3,hidden,out_scale=.1)
        self.grid=np.linspace(0,1,actions-1,dtype=np.float32)
        self.width_min=width_min;self.width_range=width_range
        self.hold_offset=np.log(initial_hold_probability/(1-initial_hold_probability))
    def forward(self,x,cache=False):
        x=x.copy();x[:,2]=0.
        raw,h=super().forward(x,cache=True)
        sig=1/(1+np.exp(-np.clip(raw[:,:2],-30,30)))
        center=sig[:,0:1];width=self.width_min+self.width_range*sig[:,1:2]
        delta=self.grid[None,:]-center
        z=-.5*(delta/width)**2
        zm=z.max(axis=1,keepdims=True)
        lcond=z-zm-np.log(np.exp(z-zm).sum(axis=1,keepdims=True))
        logits=np.concatenate([lcond,raw[:,2:3]+self.hold_offset],axis=1).astype(np.float32)
        return (logits,(h,sig,width,delta,np.exp(lcond))) if cache else logits
    def backward(self,cache,dout):
        h,sig,width,delta,cond=cache
        dg=dout[:,:-1]-cond*dout[:,:-1].sum(axis=1,keepdims=True)
        draw=np.empty_like(sig,shape=(len(sig),3))
        draw[:,0]=np.sum(dg*delta/width**2,axis=1)*sig[:,0]*(1-sig[:,0])
        draw[:,1]=np.sum(dg*delta**2/width**3,axis=1)*self.width_range*sig[:,1]*(1-sig[:,1])
        draw[:,2]=dout[:,-1]
        return super().backward(h,draw)

def build_actor(rng,actions,h):
    if h.get('actor_kind')=='ordered_homogeneous':
        return OrderedActor(rng,actions,tuple(h['actor_hidden']),h['conditional_target_width_min'],
            h['conditional_target_width_range'],h['initial_hold_probability'])
    return MLP(rng,actions,tuple(h['actor_hidden']))

class Adam:
    def __init__(self,params):
        self.params=params;self.m=[np.zeros_like(p) for p in params];self.v=[np.zeros_like(p) for p in params];self.t=0
    def step(self,grads,lr,maxnorm):
        norm=float(np.sqrt(sum(np.sum(g.astype(np.float64)**2) for g in grads)))
        if not np.isfinite(norm): raise FloatingPointError('nonfinite gradient')
        factor=min(1.,maxnorm/(norm+1e-12));self.t+=1
        for p,g,m,v in zip(self.params,grads,self.m,self.v):
            g=g*factor;m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
            p-=lr*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
        return norm

def ppo_loss_gradient(logits,actions,old_logp,advantages,clip,entropy_coef):
    """Negative clipped policy objective + negative entropy; analytic logit gradient."""
    p=softmax(logits); logp=np.log(np.maximum(p,1e-30)); row=np.arange(len(p))
    lp=logp[row,actions]; ratio=np.exp(np.clip(lp-old_logp,-30,30))
    clipped=np.clip(ratio,1-clip,1+clip)
    surrogate=np.minimum(ratio*advantages,clipped*advantages)
    entropy=-np.sum(p*logp,axis=1)
    active=~(((advantages>=0)&(ratio>1+clip))|((advantages<0)&(ratio<1-clip)))
    w=-active.astype(np.float32)*ratio*advantages/len(p)
    d=-p*w[:,None];d[row,actions]+=w
    d+=entropy_coef*p*(logp+entropy[:,None])/len(p)
    # Nonnegative sample estimate of KL(old||new), Schulman-style.
    kl=float(np.mean((ratio-1)-(lp-old_logp)))
    return float(-surrogate.mean()-entropy_coef*entropy.mean()),d.astype(np.float32),{
        'entropy':float(entropy.mean()),'approx_kl':kl,'clip_fraction':float(np.mean(abs(ratio-1)>clip))}

def gae(rewards,values,lam):
    """Full fixed-length episodes, discount=1, terminal continuation=0."""
    if rewards.shape!=values.shape: raise ValueError('shape mismatch')
    adv=np.empty_like(rewards); last=np.zeros(rewards.shape[1],dtype=rewards.dtype)
    for k in range(len(rewards)-1,-1,-1):
        nxt=values[k+1] if k+1<len(rewards) else 0.
        last=rewards[k]+nxt-values[k]+lam*last;adv[k]=last
    return adv,adv+values

def save_policy(path,actor,critic):
    np.savez_compressed(path,**{'actor_'+k:v for k,v in actor.state().items()},
                       **{'critic_'+k:v for k,v in critic.state().items()})

def load_policy(path,actions=52,actor_hidden=(32,32),critic_hidden=(32,32),settings=None):
    rng=np.random.default_rng(0)
    actor=build_actor(rng,actions,settings or {'actor_hidden':actor_hidden});critic=MLP(rng,1,critic_hidden)
    with np.load(path,allow_pickle=False) as z:
        actor.load({k[6:]:z[k] for k in z.files if k.startswith('actor_')})
        critic.load({k[7:]:z[k] for k in z.files if k.startswith('critic_')})
    return actor,critic

def greedy_policy(actor,cfg,k,b,x):
    return actor.forward(feature((cfg.steps-k)/cfg.steps,b,x)).argmax(axis=1)

def action_probabilities(actor,cfg,k,b,x):
    return softmax(actor.forward(feature((cfg.steps-k)/cfg.steps,b,x)))

def rollout_policy(cfg,shocks,policy,initial_weight=None):
    n=len(shocks)
    if shocks.shape!=(n,cfg.steps): raise ValueError('shock matrix shape mismatch')
    x=np.full(n,cfg.initial_wealth)
    b=np.full(n,cfg.initial_weight) if initial_weight is None else np.broadcast_to(initial_weight,(n,)).copy()
    fees=np.zeros(n);turnover=np.zeros(n);holds=np.zeros(n);peak=x.copy();drawdown=np.zeros(n)
    trace=np.empty((n,cfg.steps+1));trace[:,0]=x
    for k in range(cfg.steps):
        ids=policy(k,b,x)
        a=targets_for_indices(cfg,ids,b)
        t=transition(cfg,x,b,a,shocks[:,k]); fees+=t.fee_paid;turnover+=t.traded_notional/x;holds+=ids==cfg.hold_index
        x,b=t.wealth,t.risky_weight;trace[:,k+1]=x
        peak=np.maximum(peak,x);drawdown=np.maximum(drawdown,1-x/peak)
    ce,se=certainty_equivalent(x,cfg.gamma)
    return {'terminal_wealth':x,'wealth_trace':trace,'fees':fees,'turnover':turnover,'hold_fraction':holds/cfg.steps,
            'max_drawdown':drawdown,'cew':ce,'cew_se':se,'mean_turnover':float(turnover.mean()),
            'mean_hold_fraction':float(holds.mean()/cfg.steps),'mean_fees':float(fees.mean()/cfg.initial_wealth)}

def collect(cfg,actor,critic,n,rng,uniform_fraction,reward_scale):
    # All trajectories have the same finite horizon; no truncation or bootstrap past termination.
    b=np.where(rng.random(n)<uniform_fraction,rng.random(n),cfg.initial_weight)
    x=np.full(n,cfg.initial_wealth); kmax=cfg.steps
    obs=np.empty((kmax,n,3),np.float32);actions=np.empty((kmax,n),np.int64)
    logs=np.empty((kmax,n),np.float32);values=np.empty_like(logs);rewards=np.empty_like(logs)
    for k in range(kmax):
        o=feature((kmax-k)/kmax,b,x);obs[k]=o
        p=softmax(actor.forward(o)); probcum=np.cumsum(p,axis=1,dtype=np.float64)
        ids=np.minimum((probcum<rng.random(n)[:,None]).sum(axis=1),p.shape[1]-1)
        actions[k]=ids;logs[k]=np.log(np.maximum(p[np.arange(n),ids],1e-30))
        values[k]=critic.forward(o)[:,0]
        a=targets_for_indices(cfg,ids,b);t=transition(cfg,x,b,a,rng.standard_normal(n))
        rewards[k]=reward_scale*utility_increment(x,t.wealth,cfg.gamma);x,b=t.wealth,t.risky_weight
    return obs,actions,logs,values,rewards,x

def train(cfg,h,seed,validation_shocks,output,progress=None):
    output.mkdir(parents=True,exist_ok=True)
    # Explicit independent initialization, market/action stream, and shuffle stream.
    ss=np.random.SeedSequence(seed)
    init,experience,shuffle=[np.random.default_rng(s) for s in ss.spawn(3)]
    actor=build_actor(init,cfg.action_count+1,h);critic=MLP(init,1,tuple(h['critic_hidden']),out_scale=.1)
    oa=Adam(actor.params);oc=Adam(critic.params)
    u=int(h['updates']);logs=[];best=None;best_step=None
    for step in range(u+1):
        row={'update':step,'env_steps':step*cfg.steps*h['episodes_per_update']}
        if step:
            data=collect(cfg,actor,critic,h['episodes_per_update'],experience,h['train_uniform_initial_weight_fraction'],h['reward_scale'])
            obs,actions,old,values,rewards,terminal=data
            adv,ret=gae(rewards,values,h['gae_lambda'])
            o=obs.reshape(-1,3);a=actions.ravel();old=old.ravel();ret=ret.ravel();adv=adv.ravel()
            adv=(adv-adv.mean())/(adv.std()+1e-8)
            frac=(step-1)/max(1,u-1);lr_factor=1-frac*(1-h['lr_end_fraction'])
            ent=h['entropy_coef_start']+frac*(h['entropy_coef_end']-h['entropy_coef_start'])
            stats=[]
            for epoch in range(h['epochs_per_update']):
                perm=shuffle.permutation(len(a))
                for start in range(0,len(a),h['minibatch_size']):
                    j=perm[start:start+h['minibatch_size']]
                    logits,cache=actor.forward(o[j],cache=True)
                    loss,d,stat=ppo_loss_gradient(logits,a[j],old[j],adv[j],h['clip_epsilon'],ent)
                    oa.step(actor.backward(cache,d),h['actor_lr']*lr_factor,h['max_grad_norm'])
                    v,cache=critic.forward(o[j],cache=True);error=v[:,0]-ret[j]
                    oc.step(critic.backward(cache,(error/len(j))[:,None]),h['critic_lr']*lr_factor,h['max_grad_norm'])
                    stats.append([loss,np.mean(error**2)/2,stat['entropy'],stat['approx_kl'],stat['clip_fraction']])
            means=np.mean(stats,axis=0)
            row.update(dict(zip(['actor_loss','critic_loss','entropy','approx_kl','clip_fraction'],map(float,means))))
            row['train_cew']=certainty_equivalent(terminal,cfg.gamma)[0]
            row['train_utility_increment']=float(rewards.sum(axis=0).mean()/h['reward_scale'])
        if step%h['validation_interval_updates']==0 or step==u:
            val=rollout_policy(cfg,validation_shocks,lambda k,b,x:greedy_policy(actor,cfg,k,b,x))
            row.update({f'val_{k}':val[k] for k in ['cew','cew_se','mean_turnover','mean_hold_fraction','mean_fees']})
            if step>0 and (best is None or val['cew']>best):
                best=val['cew'];best_step=step;save_policy(output/'selected.npz',actor,critic)
            if progress: progress(step,val['cew'],best_step)
        logs.append(row)
    save_policy(output/'final.npz',actor,critic)
    return logs,best_step,best
