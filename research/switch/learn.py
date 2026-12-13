"""Matched continual preference and policy gradients through Qwen itself."""

import argparse
import time
from pathlib import Path

import numpy as np

from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import restore, save, update
from clausewitz.llm.route_report import read
from clausewitz.llm.route_study import write
from research.intervention.skills import PROJECTOR, VLM, digest, inputs, signature
from research.midgame.games import cases, file
from research.qwenrl.board import margins, opening
from research.qwenrl.learn import distance
from research.selective.learn import LORA_SEED, model
from research.switch.games import OUT, PREVIOUS, estimate, path, records, split, subset

ARMS = ("preference", "advantage")
SEED = 20261214
OFFSET = 3.3125
LR, BETA = 3e-6, .04


def choose(pool, n, targets, rng):
    """Weighted sampling without replacement, balanced between the two directions."""
    ranked = sorted(pool, key=lambda i: rng.exponential()/abs(targets[i]))
    chosen = [i for sign in (-1,1) for i in [j for j in ranked if sign*targets[j]>0][:n//2]]
    chosen.extend([j for j in ranked if j not in chosen][:n-len(chosen)])
    if len(chosen) != n:
        raise ValueError("Insufficient nonzero advantages")
    rng.shuffle(chosen)
    return chosen


def plan(root, previous, stages=4):
    memory, targets, result = [], {}, []
    for st in range(stages):
        rng = np.random.default_rng([SEED,st])
        pool = []
        for k,_,_,q,_ in records(root,previous,st):
            if split(k//2) != "fit":
                continue
            m,_,w = estimate(q)
            if m:
                targets[k] = w*m
                pool.append(k)
        new = choose(pool,12 if st else 16,targets,rng)
        old = choose(memory,4,targets,rng) if st else []
        memory = (memory+new)[-48:]
        fresh = new.copy()
        pairs = [[fresh.pop(), old.pop() if st and j%2 else fresh.pop()] for j in range(8)]
        result.append(dict(fresh=new,pairs=pairs,memory=memory.copy()))
    return result, targets


def objective(arm, margin, reference, advantage, beta):
    """Positive margin favors keeping. The policy below is oriented toward switching."""
    import mlx.core as mx
    import mlx.nn as nn

    def policy(z):
        return nn.log_softmax(mx.stack([mx.zeros_like(z), z]))

    lp = policy(OFFSET-margin)
    base = policy(mx.array(OFFSET-reference, dtype=mx.float32))
    p = mx.exp(lp)
    kl = mx.sum(p*(lp-base))
    if arm == "preference":
        utility = abs(advantage)*lp[int(advantage>0)]
    elif arm == "advantage":
        utility = advantage*p[1]
    else:
        raise ValueError(arm)
    return beta*kl-utility, (utility,kl)


class MasterAdam:
    """Accumulate sub-BF16 changes before rounding to the forward representation."""

    def __init__(self, initial):
        import mlx.core as mx
        import mlx.optimizers as optim
        self.opt = optim.Adam(learning_rate=LR)
        self.state = self.opt.state
        self.master = {k:v.astype(mx.float32) for k,v in initial.items()}
        self.dtypes = {k:v.dtype for k,v in initial.items()}
        self.first = None

    def update(self, net, grads):
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten

        flat = dict(tree_flatten(grads))
        if flat.keys() != self.master.keys():
            raise ValueError("Trainable tensors changed")
        cast = {k:g.astype(mx.float32) for k,g in flat.items()}
        self.master = self.opt.apply_gradients(cast,self.master)
        self.state = self.opt.state
        forward = {k:v.astype(self.dtypes[k]) for k,v in self.master.items()}
        mx.eval(self.master,self.state,forward)
        if self.first is None:
            before = snapshot(net)
            direct = optim.Adam(learning_rate=LR).apply_gradients(flat,before)
            self.first = dict(direct=changes(before,direct), master=changes(before,self.master),
                              forward=changes(before,forward))
        restore(net,forward)


def changes(before, after):
    import mlx.core as mx
    return {g:int(sum(mx.sum(after[k]!=v) for k,v in before.items() if k.startswith(g)).item())
            for g in ("vision_tower","language_model")}


def settings():
    return dict(seed=SEED,model=VLM.name,projector=PROJECTOR,lora=LORA_SEED,
                rate=LR,beta=BETA,offset=OFFSET)


def stage_path(root, arm, stage):
    return root/arm/f"stage{stage}.safetensors"


def train(root, previous, follow=False):
    import mlx.core as mx

    policy, initial = model("joint")
    tasks = cases("train")
    refs, batches = {}, {}
    start = time.monotonic()
    for arm in ARMS:
        folder = root/arm
        folder.mkdir(exist_ok=True,parents=True)
        restore(policy.model,initial)
        policy.model.eval()
        opt = MasterAdam(initial)
        history, stages = [], []
        if (folder/"lock.json").exists():
            raise FileExistsError(f"Already trained {arm}. Use a fresh directory.")
        for st in range(4):
            while follow and any(not path(root,i).exists() for i,_ in subset(st)):
                time.sleep(3)
            plans,targets = plan(root,previous,st+1)
            stage = plans[st]
            for k in stage["fresh"]:
                if k not in batches:
                    board,_ = opening(previous,tasks[k//2],k%2)
                    b = inputs(policy,board)
                    batches[k] = b
                    refs[str(k)] = dict(inputs=signature(board),target=targets[k])
            if arm == ARMS[0]:
                current = snapshot(policy.model)
                restore(policy.model,initial)
                for k in stage["fresh"]:
                    refs[str(k)]["margins"] = margins(policy,batches[k])
                restore(policy.model,current)
                write(root/"reference.json",refs)
            print(arm,st+1,"ready",round(time.monotonic()-start,1),flush=True)
            for pair in stage["pairs"]:
                batch = []
                for k in pair:
                    a,b = refs[str(k)]["margins"]
                    batch.append((batches[k],(a-b)/2,targets[k]))
                stats = update(policy,opt,batch,BETA,loss_fn=lambda *x:objective(arm,*x))
                stats["utility"] = stats.pop("expected")
                history.append(dict(stage=st+1,pair=pair,**stats))
                write(folder/"steps.json",history)
                print(arm,len(history),round(stats["kl"],4),round(stats["vision_tower"],4),
                      round(stats["language_model"],4),round(time.monotonic()-start,1),flush=True)
            weights = snapshot(policy.model)
            dest = stage_path(root,arm,st+1)
            save(policy.model,dest)
            stages.append(dict(hash=digest(dest),delta=distance(initial,weights),
                               changed=changes(initial,weights)))
            write(folder/"progress.json",dict(stages=stages,precision=opt.first))
        write(folder/"lock.json",dict(arm=arm,settings=settings(),plan=plans,precision=opt.first,
                                      versions=runtime_versions(),steps=digest(folder/"steps.json"),
                                      reference=digest(root/"reference.json"),stages=stages,
                                      peak_bytes=mx.get_peak_memory()))
        del opt
    print("completed in",time.monotonic()-start)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=OUT)
    cli.add_argument("--previous",type=Path,default=PREVIOUS)
    cli.add_argument("--follow",action="store_true")
    args = cli.parse_args()
    train(args.root,args.previous,args.follow)
