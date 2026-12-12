# Local evidence behind the visual grounding study

**12 December 2026 · Repository `c7d156fa78283f5337e3da2a7452d01cf5876c02` · [Literature review and study design](visual-grounding.md)**

> This audit describes the original revision. Its code references and reproduction snippets refer to that version. See [Phase 0 results](phase0-results.md) for the subsequent fixes, new measurements and replay commands.

I inspected the local results, model weights and installed library source, ran an eight-generation offline probe with the pretrained checkpoint and performed a CPU rollout check. I repeated both checks using the snippets below and reproduced the hashes and scores. No training, model edits or changes to the trainer were made. The diagnostic controls existed only in the Python processes that ran them.

## 1. Two independent problems can mimic a learning signal

### The requested temperature did not reach the sampler

[The VLM wrapper](../clausewitz/llm/vision.py#L232) passes `temp=` to the public generation call. Locally, `mlx_vlm/generate/ar.py` accepts `temperature=` and passes it on to an internal sampler as `temp=`. The cached configuration resolved to temperature 0, top-p 1 and top-k 0. I wrapped the internal sampler factory to observe the value it actually received. Then I repeated the probe translating only the public keyword in memory.

| Same fixed input, MLX seeds 42–45 | Requested | Observed at sampler | Distinct replies | Distinct parsed choices | Valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repository wrapper | 0.70 | 0.00 | 1/4 | 1/4 | 4/4 |
| In-memory keyword correction | 0.70 | 0.70 | 4/4 | 4/4 | 4/4 |

The first four UTF-8 reply hashes all began `4e7b58e0901a18a5`. The second set began `f9b0924b37f18ddf`, `0308d8d836c79f7a`, `367abeaa2018dcb7`, and `3788c3ab3e87e596`, in seed order. These are observations for one input on one installation. The static illustration and the seeded briefing were held constant, with no assumption that they depict the same turn. This probe tests sampling only. It says nothing about decision quality.

**Scope.** The VLM's text-only mode also calls this wrapper. The separate Qwen3 text backend uses `mlx_lm` and was outside this test. The old run logs do not contain actual sampler settings, completions or dependency locks. We cannot reconstruct their precise diversity or conclude that every historical group was identical.

### The same choice can receive four different scores

[The rollout scorer](../clausewitz/llm/grpo_cl.py#L110) clones the environment and reseeds both the simulator and opponent. The [executor samples from its own generator](../clausewitz/llm/commander.py), which continues to advance across candidates. I repeated one identical valid reply four times with two rollouts per score and the same rollout seed, then restored the executor generator to the same initial state before every candidate.

| Executor random stream | Candidate 1 | Candidate 2 | Candidate 3 | Candidate 4 | Span |
| --- | ---: | ---: | ---: | ---: | ---: |
| As written | −1.433509 | −1.272760 | −1.335101 | −1.497142 | 0.224382 |
| Matched across candidates | −1.433509 | −1.433509 | −1.433509 | −1.433509 | 0 |

Independent noisy scores can be valid estimates of expected performance. The problem here is treating their spread as evidence that the model offered alternatives. In this example, noise alone passes the [0.10 reward-span check](../clausewitz/llm/vlm_grpo_cl.py#L279). The optional positive-outcome gate at 0.2 would still reject this particular example.

**Why the combination matters.** In [GRPO](https://arxiv.org/pdf/2402.03300), advantages are centered within the group. With exactly identical token sequences, identical contexts and deterministic scoring by the network, every candidate has the same policy gradient factor. Multiplying that common factor by advantages whose sum is zero cancels the policy contribution in exact arithmetic. Nonzero reported norms can reflect other terms, numerical effects or real candidate variation. Nonzero LoRA weights establish that parameters moved, not what the policy learned.

For the next study, compare actual parsed decisions, score each distinct decision once per common set of seeds and map that score back to the original samples. Preserve sample multiplicities in the estimator. Log separate format, environment and regularization terms. Count groups with fewer than two distinct valid choices as uninformative for learning preferences between valid choices. Separate the treatment of invalid replies from that count.

## 2. What the existing results establish

The local six-site file contains **19/60** text-only wins and **22/60** vision wins, no draws. The whole-sample difference is **+5.0 percentage points**. Removing Wagram gives the five-site result **13/50 versus 20/50**, a 14-point difference or 53.8% relative increase. The [README](../README.md#L214) distinguishes the subset. The [technical report](../REPORT.md#L110) labels the 100 games as six sites and quotes 25% versus 50% at Aspern-Essling. Those site numbers are not in this six-site file.

| Site | Text wins / 10 | Vision wins / 10 | Difference in wins |
| --- | ---: | ---: | ---: |
| Aspern-Essling | 2 | 4 | +2 |
| Friedland | 2 | 6 | +4 |
| Berezina | 3 | 3 | 0 |
| Jena-Auerstedt | 4 | 4 | 0 |
| Somosierra | 2 | 3 | +1 |
| Wagram | 6 | 2 | −4 |

This comparison covers one campaign. The two modes also use different instructions. The [ablation runner](../clausewitz/llm/vision.py#L315) matches world and opponent seeds but advances a shared executor stream within each condition. Aggregate counts cannot recover which pairs disagreed. Do not infer a paired confidence interval or a general map advantage from those totals.

| Saved continual run, seed 42 | Initial score | Final score | Groups with logged gradient norm above zero, by stage |
| --- | ---: | ---: | --- |
| Qwen3.5 text | 5/16 | 6/16 | 4, 3, 4, 2 |
| Qwen3.5 vision | 9/16 | 4/16 | 4, 4, 3, 3 |
| Qwen3.5 vision, grounded | 9/16 | 4/16 | 1, 4, 1, 1 |

Scores are in game-equivalent points, including half credit for draws. Denominators use the reported four games per campaign. The JSON stores rates, rounded norms and four attempted groups per stage. It omits game-level scores, evaluation count and full run configuration. A zero logged norm can be a skipped step or a rounded value. The [grounded adapter configuration](../clausewitz/llm/grpo_cl.py#L185) saved with the weights specifies rank 4, scale 4 and four language layers. Its saved `lora_b` arrays contain nonzero entries. The [CLI defaults](../clausewitz/llm/vlm_grpo_cl.py#L400) specify six attempted groups per campaign, so the report command alone does not reproduce this budget.

The 9/16 to 4/16 comparison used **different evaluation seeds** before and after training. A frozen model rescored at every stage on the same test bank would separate evaluation variability from drift. The [campaign trainer](../clausewitz/llm/vlm_grpo_cl.py#L85) defaults to Doctrine-FiLM PPO, whereas the [tournament](../clausewitz/elo.py#L136) prefers Champion PPO. The historical JSON does not identify the executor. Treat the 1010.3 Elo result for the unadapted VLM as a separate evaluation. It cannot establish how either trained adapter would rank.

## 3. Checks before spending another training run

| Check | Reason and acceptance evidence |
| --- | --- |
| Sampling and likelihood | Log the actual temperature, top-p, top-k, sampled token IDs, stop reason and sampled-token log probabilities. The trainer currently decodes and re-encodes strings. Check EOS, truncation and prompt parity. A simple on-policy starting point is temperature 1 with no truncation of the sampling distribution. Otherwise compare the actual sampling distribution with the one used in the loss and document any correction. |
| Objective name | [Group advantages](../clausewitz/llm/grpo_cl.py#L175) divide by a floored group standard deviation. The [VLM loss](../clausewitz/llm/vlm_grpo_cl.py#L296) averages tokens separately per reply. This differs from [Dr. GRPO](https://arxiv.org/pdf/2503.20783), which removes group standard-deviation scaling and response-specific length normalization. See also the [TRL formulations](https://huggingface.co/docs/trl/grpo_trainer). Label this implementation precisely. With one update against freshly computed old log probabilities, the initial ratio should be near one. Measure the clip fraction before crediting clipping for stability. |
| Signal and compute | Separate incomplete replies, duplicate choices, groups rejected by the positive gate and low-spread groups. [DAPO](https://arxiv.org/pdf/2503.14476) motivates tracking effective groups. The current highest-reward gate also discards informative comparisons among bad alternatives. Test that separately. |
| Time horizon | The [training scorer](../clausewitz/llm/grpo_cl.py#L141) repeats one decision throughout the rollout while [gameplay](../clausewitz/llm/commander.py) asks again each turn. Report the horizon and score both one-turn intervention and full games. Current training uses a shaped score and a bonus for explanation length. Use plain game score for the primary outcome. |
| Replay and references | [Current replay](../clausewitz/llm/vlm_grpo_cl.py#L231) draws new states from earlier campaigns. The [grounded preset](../clausewitz/llm/grpo_cl.py#L68) already sets replay to 0.35, base KL to 0.25 and previous-stage KL to 0.10. Record the actual sampled campaign, which may differ from the stage. Test exact snapshot replay separately. Check that the base and previous-stage weights stay immutable. |
| Input parity | Training renders at 100 dpi, live calls default to 110. Text includes site descriptions, coordinates and warnings. Image titles include global statistics. Use one renderer for controlled tests and remove identifying metadata. Compare a text encoding with the same visible facts to separate information access from presentation. |
| Projector | In the installed `mlx-vlm` version, `_cache_frozen_vision` skips caching when the tower has trainable parameters. Confirm nonzero merger gradients and weight changes on an informative batch, unchanged frozen weights, correct reference passes, and identical logits within numerical tolerance after reload. Never reuse post-merger features across different merger weights. Skip language adapter attachment entirely for projector-only experiments. The installed adapter helper slices `layers[-max(num_layers, 0):]`, so zero can select every layer. |
| Evaluation | Isolate evaluation RNGs from training, fix executor identities, save per-game records and all stage checkpoints. [Tournament scheduling](../clausewitz/elo.py#L215) currently advances campaign and side together. Play both sides on each scenario before advancing. Keep a separate final test bank. |

## 4. Reproduction notes

The commands below are diagnostic examples for the original checkout. They need no model downloads when the listed weights are cached. The GPU example needs local Metal access. The CPU example uses an untracked local checkpoint. Example checksums identify the files inspected and are not distribution links.

| Component | Version or SHA-256 prefix |
| --- | --- |
| Python / NumPy / PyTorch | 3.12.11 / 2.5.5 / 2.15.0 |
| MLX / mlx-vlm / mlx-lm / Transformers | 0.32.5 / 0.8.4 / 0.32.2 / 5.27.0 |
| MLX model snapshot revision | `32f3e8ecf65426fc3306969496342d504bfa13f3` |
| `docs/figures/aspern_essling_map.png` | `94a31bf4345ac413` |
| `results/checkpoints/doctrine_conditioned_ppo_seed42.pt` | `2adbf25a99ac3547` |
| `results/vision_ablation_6sites/vision_ablation.json` | `22b2ffeca81a1a7e` |
| `results/vlm_cl/` JSON files, text / vision / grounded | `5be6dfd3a678dec9` / `f8f2b361d6a807f5` / `32914ac5cd8cfd0a` |

### Sampling probe

Run from the project root. The two conditions use the same backend and reset the MLX seed for each call. The original measurements used a separate process per condition.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python - <<'PY'
import hashlib
import importlib
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import mlx_vlm
from clausewitz.game import WargameEnv
from clausewitz.llm.prompting import parse_operational_order, serialize_staff_briefing
from clausewitz.llm.vision import MLXVLMStaffBackend, VISION_SYSTEM_PROMPT

revision = "32f3e8ecf65426fc3306969496342d504bfa13f3"
snapshot = (Path.home() / ".cache/huggingface/hub" /
            "models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots" / revision)
backend = MLXVLMStaffBackend(model_id=str(snapshot))
brief = serialize_staff_briefing(WargameEnv(seed=42, board_shape="aspern_essling"))
image = Path("docs/figures/aspern_essling_map.png")
ar = importlib.import_module("mlx_vlm.generate.ar")
sampler = ar.make_sampler
generate = mlx_vlm.generate

def observed(*args, **kwargs):
    print("Sampler temperature", kwargs.get("temp", args[:1]))
    return sampler(*args, **kwargs)

def corrected(*args, **kwargs):
    kwargs["temperature"] = kwargs.pop("temp")
    return generate(*args, **kwargs)

for fn in (generate, corrected):
    decisions = set()
    with patch.object(ar, "make_sampler", observed), patch.object(mlx_vlm, "generate", fn):
        for seed in (42, 43, 44, 45):
            mx.random.seed(seed)
            out = backend.generate_with_image(
                VISION_SYSTEM_PROMPT, brief, image, max_tokens=160, temperature=0.70
            )
            p = parse_operational_order(out)
            decisions.add((p.posture, p.sector, p.priority))
            print(seed, hashlib.sha256(out.encode()).hexdigest()[:16], p.valid_format)
    print("Distinct decisions", len(decisions))
PY
```

### Duplicate-reward probe

```bash
.venv/bin/python - <<'PY'
from pathlib import Path

import numpy as np
import torch
from clausewitz.llm.commander import HierarchicalStaffAgent, RuleBasedStaffBackend
from clausewitz.llm.grpo_cl import sample_battle_snapshot, score_order_completion
from clausewitz.llm.prompting import SYSTEM_PROMPT, serialize_staff_briefing

torch.set_num_threads(1)
agent = HierarchicalStaffAgent(
    backend=RuleBasedStaffBackend(),
    corps_checkpoint=Path("results/checkpoints/doctrine_conditioned_ppo_seed42.pt"),
    seed=42,
)
rng = np.random.default_rng(42)
env, side = sample_battle_snapshot("schwerpunkt", "random", rng, agent)
raw = agent.backend.generate(SYSTEM_PROMPT, serialize_staff_briefing(env, side))
seed = int(rng.integers(1 << 30))
initial = agent._rng.bit_generator.state
for restore in (False, True):
    scores = []
    for _ in range(4):
        if restore:
            agent._rng.bit_generator.state = initial
        reward, _ = score_order_completion(
            env, side, raw, agent, seed=seed, lookahead_turns=0, n_rollouts=2
        )
        scores.append(round(reward, 6))
    print(env.layout.board_shape, side, seed, restore, scores)
PY
```
