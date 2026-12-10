"""Deterministic training with complete optimizer/sampler/RNG recovery."""
from __future__ import annotations
import copy
import json
import os
import time
from pathlib import Path
import uuid
import numpy as np
import torch
from .runtime import capture_rng, restore_rng, atomic_json, sha256_file, RunStore, set_determinism


class StatefulSampler:
    def __init__(self, size, seed):
        if size < 1: raise ValueError('Empty training bank')
        self.size=int(size); self.rng=np.random.default_rng(seed)
        self.order=self.rng.permutation(self.size); self.cursor=0; self.epoch=0

    def next(self, count):
        if count < 1: raise ValueError('Batch size must be positive')
        result=[]
        while len(result)<count:
            if self.cursor == self.size:
                self.order=self.rng.permutation(self.size); self.cursor=0; self.epoch+=1
            take=min(count-len(result),self.size-self.cursor)
            result.extend(self.order[self.cursor:self.cursor+take].tolist()); self.cursor+=take
        return result

    def state_dict(self):
        return copy.deepcopy(dict(size=self.size,order=self.order,cursor=self.cursor,
                                  epoch=self.epoch,rng=self.rng.bit_generator.state))

    def load_state_dict(self,state):
        if state['size']!=self.size: raise ValueError('Sampler size changed')
        self.order=state['order'].copy();self.cursor=state['cursor'];self.epoch=state['epoch']
        self.rng.bit_generator.state=copy.deepcopy(state['rng'])


def compare_states(a,b):
    """Strict nested equality, including tensors, RNG and optimizer state."""
    mismatches=[]; max_delta=0.
    def visit(x,y,path):
        nonlocal max_delta
        if isinstance(x,torch.Tensor):
            equal=isinstance(y,torch.Tensor) and x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.cpu(),y.cpu())
            if isinstance(y,torch.Tensor) and x.shape==y.shape and x.numel():
                max_delta=max(max_delta,float((x.cpu().double()-y.cpu().double()).abs().max()))
        elif isinstance(x,np.ndarray): equal=isinstance(y,np.ndarray) and x.dtype==y.dtype and np.array_equal(x,y)
        elif isinstance(x,dict):
            if not isinstance(y,dict) or x.keys()!=y.keys(): mismatches.append(path+':keys');return
            for k in x: visit(x[k],y[k],path+'/'+str(k))
            return
        elif isinstance(x,(list,tuple)):
            if type(x)!=type(y) or len(x)!=len(y):mismatches.append(path+':length/type');return
            for i,(v,w) in enumerate(zip(x,y)):visit(v,w,path+'/'+str(i))
            return
        else: equal=type(x)==type(y) and x==y
        if not equal:mismatches.append(path)
    visit(a,b,'state')
    return dict(exact=not mismatches,max_tensor_absolute_difference=max_delta,mismatch_paths=mismatches[:50])


def _archive_uncommitted_tail(store,step):
    """Keep failed tail as evidence; never overwrite a committed checkpoint."""
    files=[]
    for p in (store.path/'checkpoints').glob('step_*'):
        try: n=int(p.name.split('_')[1].split('.')[0])
        except ValueError: continue
        if n>step:files.append(p)
    for p in (store.path/'metrics/events').glob('*.json'):
        if json.loads(p.read_text(encoding='utf-8')).get('step',0)>step:files.append(p)
    if files:
        dest=store.path/'attempts'/('discarded-tail-'+uuid.uuid4().hex)
        for p in files:
            target=dest/p.relative_to(store.path);target.parent.mkdir(parents=True,exist_ok=True)
            os.replace(p,target)
        atomic_json(dest/'reason.json',{'resumed_step':step,'reason':'Tail not supported by latest valid checkpoint; retained here before deterministic replay'})


def fit_steps(model,optimizer,x,targets,loss_fn,store,*,steps,batch_size,seed,
              stop_after=None,hard_exit=False,checkpoint_every=1):
    if steps<1 or batch_size<1 or checkpoint_every<1:raise ValueError('Positive steps/batch/checkpoint interval required')
    sampler=StatefulSampler(len(x),seed); history=[];start=0
    with store.lock():
        state,receipt=store.latest_checkpoint()
        if state is not None:
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
            sampler.load_state_dict(state['sampler']);restore_rng(state['rng'])
            history=state['history'];start=state['step']
        _archive_uncommitted_tail(store,start)
        # Replay only metrics represented by a validated checkpoint.
        for row in history:store.record_metric(f"step-{row['step']}",row)
        model.train(state['model_training'] if state is not None else model.training)
        store.status(execution='running',resumed_from_step=start)
        saved_at=time.monotonic()
        try:
            for step in range(start+1,steps+1):
                ids=sampler.next(batch_size)
                optimizer.zero_grad(set_to_none=True)
                loss=loss_fn(model,x[ids],targets[ids])
                if loss.ndim or not torch.isfinite(loss):raise RuntimeError('Loss is not a finite scalar')
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():raise RuntimeError('Nonfinite gradient')
                optimizer.step()
                row=dict(step=step,loss=float(loss.detach().cpu()),batch_indices=ids,epoch=sampler.epoch)
                history.append(row);store.record_metric(f'step-{step}',row)
                save=(step%checkpoint_every==0 or time.monotonic()-saved_at>=120 or step==steps or step==stop_after or step in {1,10,50,100})
                if save:
                    store.save_checkpoint(step,dict(step=step,model=model.state_dict(),optimizer=optimizer.state_dict(),
                        sampler=sampler.state_dict(),rng=capture_rng(),history=copy.deepcopy(history),
                        scheduler=None,amp_scaler=None,amp_enabled=False,model_training=model.training))
                    store.export_metrics()
                    saved_at=time.monotonic()
                    store.handoff(f'已完整保存第 {step}/{steps} 步。保持配置、代码、输入不变后可使用原 run_id 恢复。\n')
                if step==stop_after and step<steps:
                    store.status(execution='interrupted',interruption='intentional technical test')
                    if hard_exit:os._exit(75)
                    return
            store.export_metrics();store.status(execution='completed',acceptance='not_reviewed',completed_steps=steps)
        except Exception as exc:
            store.status(execution='failed',failure=str(exc));store.handoff(f'执行失败：{exc}\n从最新有效检查点恢复；不能据此宣布实验完成。\n')
            raise


def train_bank(root,run_id,config,*,stop_after=None,hard_exit=False):
    from .models import load_model,prepare_input,p_loss,trainable_parameters,model_contract
    root=Path(root).resolve();bank=(root/config['bank']).resolve()
    if not bank.is_relative_to(root):raise ValueError('Bank outside project')
    if config.get('purpose') not in {'technical_recovery','scientific_training'}:raise ValueError('Explicit training purpose required')
    if config['input_hashes'].get(config['bank'])!=sha256_file(bank):raise ValueError('Bank not pinned')
    technical=config['purpose']=='technical_recovery'
    if technical and config['steps']>10:raise ValueError('Technical demonstration limited to 10 steps')
    if not technical:
        gate=config.get('scientific_gate')
        if not gate:raise ValueError('Scientific training requires separately reviewed stage gate')
        gate_path=(root/gate).resolve()
        if not gate_path.is_relative_to(root) or config['input_hashes'].get(gate)!=sha256_file(gate_path):raise ValueError('Unpinned gate')
        receipt=json.loads(gate_path.read_text(encoding='utf-8'))
        if receipt.get('accepted') is not True or receipt.get('scope')!='scientific_training' or receipt.get('bank_sha256')!=sha256_file(bank):raise ValueError('Gate does not authorize this bank')
    with np.load(bank,allow_pickle=False) as d:
        waves=d['waveforms_enz'].copy();p=d['p_samples'].copy()
        if not np.all(d['split_roles']=='train'):raise ValueError('Training cannot access held-out records')
        if not technical and np.any(d['low_crop_diversity']):raise ValueError('Insufficient crop diversity; obtain longer context')
    contract=model_contract(root,config['model'])
    for k in ('weight_path','metadata_path'):
        if config['input_hashes'].get(contract[k])!=sha256_file(root/contract[k]):raise ValueError('Unpinned parent model')
    if waves.shape[1:]!=(3,contract['in_samples']):raise ValueError('Native model window mismatch')
    set_determinism(config['seed']);torch.set_num_threads(config.get('cpu_threads',4))
    model=load_model(root,config['model'],device=config['device']);model.eval()
    selected=trainable_parameters(model); selected_names={n for n,_ in selected}
    for n,param in model.named_parameters():param.requires_grad_(n in selected_names)
    x=prepare_input(model,torch.from_numpy(waves)).to(config['device']);targets=torch.from_numpy(p).to(config['device'])
    optimizer=torch.optim.Adam([p for _,p in selected],lr=config['learning_rate'])
    store=RunStore(root,run_id,config)
    # EQT recurrent backwards in eval mode uses native deterministic kernels.
    with torch.backends.cudnn.flags(enabled=False):
        fit_steps(model,optimizer,x,targets,p_loss,store,steps=config['steps'],batch_size=config['batch_size'],
            seed=config['seed'],stop_after=stop_after,hard_exit=hard_exit,checkpoint_every=config.get('checkpoint_every',1))
    return store
