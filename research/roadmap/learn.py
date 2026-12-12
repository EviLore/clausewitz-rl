"""Rivers-only comparison with independent procedural draws and bounded replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from clausewitz.llm.choice_probe import ChoiceModel
from clausewitz.llm.evaluation import runtime_versions
from clausewitz.llm.policy_gradient import snapshot
from clausewitz.llm.route_learning import attach, make_batch, restore, save, update
from clausewitz.llm.route_report import probability_correct, read
from clausewitz.llm.route_study import write
from clausewitz.llm.routes import assess, example, route_image, route_prompt
from research.roadmap.matches import OUT, VLM
from research.roadmap.panel import Rivers, panel, training

ARMS = ("frozen","balanced","ordinary","gray","uniform","fresh","priority","anchor",
        "mixed","seed43","reverse","merger","merger43","distill")
MERGERS = ("merger", "merger43")
MEMORY = ("uniform","fresh","priority","anchor","distill")
CAPACITY = 4


def fingerprint(t, rev):
    """Immutable descriptor sufficient for exact regeneration. No weights or future rollouts."""
    obs = []
    for i, env in enumerate(t.worlds()):
        img = route_image(env, t.side, "marked")
        obs.append(dict(rgb=hashlib.sha256(img.tobytes()).hexdigest(),
                        legal=np.flatnonzero(env.action_mask()).tolist(), rng=env.rng.bit_generator.state,
                        visible=np.flatnonzero(env.visible_units(t.side)).tolist(),
                        prompts=[route_prompt(t, flip, "marked", i) for flip in (rev, not rev)]))
    version = hashlib.sha256(Path(route_image.__code__.co_filename).read_bytes()).hexdigest()
    return dict(trial=asdict(t), observations=obs, renderer=version)


class Reservoir:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.slots = {}
        self.counts = {}
        self.used = set()

    def add(self, campaign, item):
        pool = self.slots.setdefault(campaign, [])
        seen = self.counts.get(campaign, 0) + 1
        self.counts[campaign] = seen
        if len(pool) < CAPACITY:
            pool.append(item)
        else:
            j = int(self.rng.integers(seen))
            if j < CAPACITY:
                pool[j] = item

    def draw(self, campaign, priority=None):
        pool = [r for r in self.slots[campaign] if r["seed"] not in self.used]
        if not pool:
            raise ValueError("Empty earlier campaign")
        pool = [pool[i] for i in self.rng.permutation(len(pool))]
        scores = [priority(r) if priority is not None else 0. for r in pool]
        picked = pool[int(np.argmax(scores))]
        self.used.add(picked["seed"])
        return picked, dict(zip((str(r["seed"]) for r in pool), scores))


def plan(name, seed):
    """Index current examples separately from reservoir randomness."""
    rng = np.random.default_rng(seed)
    campaigns = list(range(4))
    if name == "reverse":
        campaigns.reverse()
    indices = [8*c + int(j) for c in campaigns for j in rng.permutation(8)]
    if name == "mixed":
        rng.shuffle(indices)
    for step, idx in enumerate(indices):
        stage, local = divmod(step, 8)
        earlier = None
        if name in MEMORY and stage and local in (2,6):
            earlier = max(0, stage - (1 if local == 2 else 2))
        yield stage, idx, earlier


def probability(rows):
    return float(np.mean([probability_correct(r) for r in rows]))


def attach_merger(model):
    import mlx.core as mx
    model.freeze()
    model.vision_tower.merger.unfreeze()
    params = snapshot(model)
    if len(params) != 6 or any(not k.startswith("vision_tower.merger.") or v.dtype != mx.bfloat16
                               for k,v in params.items()):
        raise ValueError("Expected six BF16 merger tensors")
    mx.eval(params)
    return params


def references(policy, examples, style, known=None):
    """Use only frozen binary margins keyed by the exact prompt and pixel bytes."""
    values = {}
    known = known or {}
    policy.model.train()
    try:
        for t in examples:
            for member, env in enumerate(t.worlds()):
                for reverse in (False,True):
                    inp, k = example(policy,t,env,member,style,reverse)
                    if k in known:
                        values[k] = known[k]
                    elif k not in values:
                        values[k] = float(policy.margin(policy.model,inp).item())
    finally:
        policy.model.eval()
    return values


def flip(index):
    return bool((index//2 + index//4 + index%2)%2)


def epoch_step(policy, optimizer, t, reverse, reference, beta, style, initial, teacher=None):
    batch, records = make_batch(policy,t,[0,1],style,reverse,np.eye(2),reference)
    if style == "gray":
        if records[0]["key"] != records[1]["key"] or records[0]["swapped"] != records[1]["swapped"]:
            raise ValueError("Gray sibling mismatch")
        batch = [(x,None,[.5,.5]) for x,_,_ in batch]
    elif initial:
        batch = [(x,None,r) for x,_,r in batch]
    if teacher is not None:
        # For two Bernoulli forward KL penalties, the weighted geometric mean of
        # the references has the same student gradient. Log these steps separately.
        batch = [(x,(base + prev)/2,r) for (x,base,r),prev in zip(batch,teacher,strict=True)]
        beta *= 2
    stats = update(policy,optimizer,batch,beta)
    return dict(seed=t.seed, reverse=reverse, records=records, penalty=beta*stats["kl"],
                previous_reference=teacher is not None, **stats)


def tune_merger(policy, base, pairs, ref, folder):
    import mlx.optimizers as optim
    calibration = [Rivers(t.theater,t.side,"river",t.variant,95000+i)
                   for i,t in enumerate(pairs[::4])]
    trials = []
    for lr in (1e-6,1e-5):
        restore(policy.model,base)
        optimizer = optim.Adam(learning_rate=lr)
        steps = [epoch_step(policy,optimizer,pairs[idx],flip(idx),ref,.10,"marked",step==0)
                 for step,idx in enumerate((3,4,2,7))]
        rows = assess(policy,"dev",["marked"],calibration)
        trials.append(dict(lr=lr, steps=steps, rows=rows, p=probability(rows)))
        print("merger probe",lr,trials[-1]["p"],flush=True)
    restore(policy.model,base)
    write(folder/"rates.json",trials)
    return max(trials,key=lambda r:r["p"])["lr"]


def train(name, folder):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    folder.mkdir(exist_ok=False,parents=True)
    started = time.monotonic()
    policy = ChoiceModel(str(VLM))
    model = policy.model
    seed = 43 if name in ("seed43","merger43") else 42
    beta = .25 if name=="anchor" else .10
    style = "gray" if name=="gray" else "marked"
    meta = dict(name=name, seed=seed, beta=beta, style=style, versions=runtime_versions(),
                model=VLM.name, lr=4e-6)
    write(folder/"config.json",meta)
    held = panel()
    if name == "frozen":
        rows = assess(policy,"dev",["marked","gray","tint","positive"],held)
        write(folder/"stage0.json",rows)
        write(folder/"done.json",dict(seconds=time.monotonic()-started,peak=mx.get_peak_memory()))
        return
    params = attach_merger(model) if name in MERGERS else attach(model,"language",seed)
    frozen = {k:v for k,v in tree_flatten(model.parameters()) if k not in params}
    pairs = training(ordinary=name=="ordinary")
    fresh = training(fresh=True)
    known = {}
    base = folder.parent/"balanced"
    if (base/"done.json").exists() and name not in MERGERS and seed==42:
        cfg = read(base/"config.json")
        if cfg["model"]==meta["model"] and cfg["versions"]==meta["versions"]:
            # Reuse only final base logit differences, never mutable activations.
            # Recheck an entire pair in this process before trusting the cache.
            cache = read(base/"reference.json")
            probe = references(policy,pairs[:1],style)
            if all(cache.get(k)==v for k,v in probe.items()):
                known = cache
    ref = references(policy,pairs + (fresh if name=="fresh" else []),style,known)
    meta["cached_reference_margins"] = len(set(ref) & known.keys())
    write(folder/"config.json",meta)
    write(folder/"reference.json",ref)
    if name=="merger":
        meta["lr"] = tune_merger(policy,params,pairs,ref,folder)
        write(folder/"config.json",meta)
    elif name=="merger43":
        # Replicate with a different order while holding the calibrated rate fixed.
        selected = read(folder.parent/"merger"/"config.json")
        if any(selected[k]!=meta[k] for k in ("model","versions","beta","style")):
            raise ValueError("Cannot replicate with a different base or environment")
        meta["lr"] = selected["lr"]
        write(folder/"config.json",meta)
    optimizer = optim.Adam(learning_rate=meta["lr"])
    memory = Reservoir(seed+200)
    log = []
    teachers = {}
    for step,(stage,idx,earlier) in enumerate(plan(name,seed)):
        trial = pairs[idx]
        reverse = flip(idx)
        draw = None
        teacher = None
        if earlier is not None:
            def decline(item):
                rows = assess(policy,"dev",["marked"],[pairs[item["index"]]])
                return item["initial_p"]-probability(rows)
            item, scores = memory.draw(earlier, decline if name=="priority" else None)
            idx = item["index"]
            trial = fresh[idx] if name=="fresh" else pairs[idx]
            reverse = flip(idx)
            if name != "fresh" and fingerprint(trial,reverse) != item["snapshot"]:
                raise ValueError("Lost exact snapshot identity")
            draw = dict(earlier=earlier, selected=item["seed"], candidates=scores)
            if name == "distill":
                teacher = teachers[trial.seed]
        info = epoch_step(policy,optimizer,trial,reverse,ref,beta,style,step==0,teacher)
        info.update(stage=stage, step=step, draw=draw)
        log.append(info)
        write(folder/"history.json",log)
        if name in MEMORY and earlier is None:
            memory.add(stage, dict(seed=trial.seed,index=idx,snapshot=fingerprint(trial,reverse)))
        print(name,step,round(info["norm"],4),round(info["kl"],5),flush=True)
        if (step+1)%8 == 0:
            save(model,folder/f"stage{stage+1}.safetensors")
            if name in MEMORY:
                for item in memory.slots[stage]:
                    rows = assess(policy,"dev",["marked"],[pairs[item["index"]]])
                    item["initial_p"] = probability(rows)
                write(folder/f"memory{stage+1}.json",memory.slots)
                if name=="distill":
                    for group in memory.slots.values():
                        for entry in group:
                            j = entry["index"]
                            rows = assess(policy,"dev",["marked"],[pairs[j]])
                            teachers[pairs[j].seed] = [
                                (.5 if not flip(j) else -.5)*(r["margins"][0]-r["margins"][1])
                                for r in rows]
            styles = ["marked"] if stage < 3 else ["marked","gray","tint"]
            results = assess(policy,"dev",styles,held)
            write(folder/f"stage{stage+1}.json",results)
    last = snapshot(model)
    delta = {k:float(mx.linalg.norm(v.astype(mx.float32)-params[k].astype(mx.float32)).item())
             for k,v in last.items()}
    if bool(any(delta.values())) != (name!="gray"):
        raise ValueError("Unexpected update status")
    if any(v is not frozen[k] for k,v in tree_flatten(model.parameters()) if k not in last):
        raise ValueError("Frozen array changed")
    restore(model,params)
    restore(model,mx.load(str(folder/"stage4.safetensors")))
    first = assess(policy,"dev",styles,held[:1])
    if first != results[:len(first)]:
        raise ValueError("Reloaded logits diverged")
    write(folder/"done.json",dict(seconds=time.monotonic()-started, peak=mx.get_peak_memory(),
                                   delta=delta,frozen=len(frozen), reload=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm",choices=ARMS)
    parser.add_argument("--output",type=Path,default=OUT/"arms")
    args = parser.parse_args()
    train(args.arm,args.output/args.arm)
