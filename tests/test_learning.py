"""Guard the interactive course against drift from the published run."""

import base64
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def test_course_matches_qwen_game_and_training_log():
    page = (DOCS / "learn.html").read_text()
    raw = re.search(r'src="data:image/png;base64,([^"]+)"', page).group(1)
    image = Image.open(io.BytesIO(base64.b64decode(raw)))
    with zipfile.ZipFile(ROOT / "research/data/qwenrl.zip") as source:
        steps = json.loads(source.read("qwenrl/steps.json"))
        refs = json.loads(source.read("qwenrl/reference.json"))
        report = json.loads(source.read("qwenrl/summary.json"))
    with zipfile.ZipFile(ROOT / "research/data/midgame.zip") as source:
        game = json.loads(source.read("midgame/train/70009001.json"))
    row = game["rows"][1]
    assert hashlib.sha256(image.tobytes()).hexdigest() == row["image"]
    assert [[r["score"] for r in pair] for pair in row["pairs"]] == [[1,1],[0,0],[0,0],[0,1]]
    assert steps[0]["pair"][0] == 183
    assert refs["183"]["margins"] == [6.125, -.5]
    assert refs["183"]["returns"] == [.25, .5]
    assert report["details"]["switches"] == 0
    assert f'{report["summary"]["final"][0]:.2%}' in page
    trace = json.loads(re.search(r"const steps=(.*?);", page).group(1))
    assert trace == [[any(i//200 < r["stage"]-1 for i in r["pair"]),
                      round(r["vision_tower"], 5), round(r["language_model"], 5)] for r in steps]


def test_course_has_navigation_checks_and_offline_copy():
    page = (DOCS / "learn.html").read_text()
    lessons = re.findall(r'<section id="([^"]+)" data-name=', page)
    assert len(set(lessons)) == len(lessons) == 29
    bank = page.split("const questions=[")[1].split("];")[0]
    assert len(re.findall(r"^\['", bank, re.M)) == 2*len(lessons)
    for name in ("arena", "index", "benchmarks", "qwenrl"):
        assert 'learn.html"' in (DOCS / f"{name}.html").read_text()
    assert (DOCS / "qwen-learning.pdf").read_bytes().startswith(b"%PDF")


def test_switch_lessons_use_real_outcomes_and_locked_choices():
    page = (DOCS/"learn.html").read_text()
    data = json.loads(re.search(r"^const study=(.*?);$",page,re.M).group(1))
    with zipfile.ZipFile(ROOT/"research/data/switch.zip") as source:
        scores = json.loads(source.read("switch/summary.json"))
        record = json.loads(source.read("switch/trials/031.json"))
        assert data["rules"] == json.loads(source.read("switch/rules.json"))
        assert data["precision"] == json.loads(source.read("switch/preference/lock.json"))["precision"]
        assert data["calibration"] == len(json.loads(
            source.read("switch/answers/frozen-calibration.json"))["rows"])
    assert data["audit"] == scores["audit"]
    assert data["test"] == {k:scores["test"][k] for k in data["test"]}
    with zipfile.ZipFile(ROOT/"research/data/midgame.zip") as source:
        game = json.loads(source.read("midgame/train/70003001.json"))
    row = record["rows"][1]
    assert data["trials"] == [[r["score"] for r in p]
                              for p in game["rows"][1]["pairs"]+row["extra"]]
    assert data["fresh"] == [[r["score"] for r in p] for p in row["audit"]]
    assert len(data["trials"]) == 32 and len(data["fresh"]) == 4
    assert 'id="meter" max="58"' in page
    tree = data["tree"]
    assert tree["levels"] == [16,208,4816]
    assert [len(path) for path in tree["paths"]] == [39,15]
    for route,trial in zip(tree["paths"],game["rows"][1]["pairs"][0],strict=True):
        assert [s["pick"] for s in route[:3]] == trial["moves"][:3]
        assert all(s["pick"] in s["legal"] for s in route)
        assert trial["score"] == 1
    keep,swap = tree["paths"]
    assert keep[0] == swap[0] and keep[1]["pick"] != swap[1]["pick"]
    with zipfile.ZipFile(ROOT/"research/data/switch.zip") as source:
        trials = json.loads(source.read("switch/choices.json"))["plays"]
    assert len(trials) == 64 and data["half"] == 32
    assert data["choices"] == {str(i):[p[str(i)]["score"] for p in trials] for i in keep[0]["legal"]}
    assert data["coverage"] == dict(positions=303,same=262,legal=[5,15,24,32,53])
    assert sum(data["choices"]["65"][:32]) == 27
    assert sum(data["choices"]["65"][32:]) == 18


def test_direct_lessons_replay_published_moves_and_return_estimates():
    page = (DOCS/"learn.html").read_text()
    data = json.loads(re.search(r"^const direct=(.*?);$", page, re.M).group(1))
    assert 'id="meter" max="58"' in page
    with zipfile.ZipFile(ROOT/"research/data/direct.zip") as source:
        def record(name):
            return json.loads(source.read("direct/"+name+".json"))
        assert data["results"] == record("summary")
        fit = record("train/000")
        lesson = data["training"]
        assert len(lesson["cells"]) == 39
        for j,trials in enumerate(fit["trials"]):
            assert lesson["returns"][j] == sum(t["score"] for t in trials[:4])/4
            assert lesson["fresh"][j] == sum(t["score"] for t in trials[4:])/2
        for model,logits in lesson["logits"].items():
            assert logits == record("diagnostic/"+model)["rows"]["0"]["logits"]
        for name,frames in data["example"].items():
            rows = ([record("diagnostic/swap")["rows"]["0"]] if name=="swap"
                    else record(f"answers/{name}/000")["rows"])
            assert [f["logits"] for f in frames] == [r["logits"] for r in rows]
        assert len(data["matches"]) == 8
        for i,game in enumerate(data["matches"]):
            trial = record(f"exhibition/{i:03}")
            assert game["score"] == trial["score"]
            assert game["side"] == trial["side"]
            for frame,choice in zip(game["frames"],trial["choices"],strict=True):
                assert frame["logits"] == choice["logits"]
                assert len(set(frame["cells"])) == len(choice["actions"])
                assert frame["cells"][:-1] == [143-h if trial["side"] else h
                                               for h in choice["actions"][:-1]]
                assert Image.open(io.BytesIO(base64.b64decode(frame["image"]))).size == (384,384)


def test_grand_campaign_v2_lessons_match_published_json():
    page = (DOCS / "learn.html").read_text()
    data = json.loads(re.search(r"^const grandV2=(.*?);$", page, re.M).group(1))
    v1 = json.loads((ROOT / "research/independent/pilot_eval_51008.json").read_text())
    gppo = json.loads((ROOT / "research/grand_ppo/results.json").read_text())
    r4 = json.loads((ROOT / "research/independent_v2/round4_summary.json").read_text())
    r8 = json.loads((ROOT / "research/independent_v2/round8_summary.json").read_text())
    cl = json.loads((ROOT / "research/independent_v2/cl_summary.json").read_text())

    assert data["v1_eval"]["score"] == v1["paired_mean_score"]
    assert data["v1_eval"]["margin"] == v1["paired_mean_margin"]
    assert data["grand_ppo"]["episodes"] == gppo["total_episodes"]
    assert data["grand_ppo"]["final_overall"] == gppo["final_eval"]["overall_score"]
    assert len(data["v2_rounds"]) == len(r8["history"]) == 8
    assert data["v2_staff"]["r4_score"] == r4["eval_vs_staff"]["overall_paired_score"]
    assert data["v2_staff"]["r8_score"] == r8["eval_r8_vs_staff"]["overall_paired_score"]
    assert data["v2_staff"]["r8_margin"] == r8["eval_r8_vs_staff"]["overall_paired_margin"]
    assert data["v2_ablation"]["blank"]["aust_75001_2"] == r8["eval_r8_blank"]["by_site"]["austerlitz"]["paired_mean_score"]
    assert data["v2_ablation"]["shuffled"]["aust_75001_2"] == r8["eval_r8_shuffled"]["by_site"]["austerlitz"]["paired_mean_score"]
    assert data["cl"]["scores"] == cl["score_matrix"]
    assert data["cl"]["margins"] == cl["margin_matrix"]
    assert data["cl"]["metrics"] == cl["cl_metrics"]


def test_forgetting_fix_and_v21_lesson_matches_published_json():
    page = (DOCS / "learn.html").read_text()
    d = json.loads(re.search(r"^const grandV21=(.*?);$", page, re.M).group(1))
    ppo2 = json.loads((ROOT / "research/grand_ppo/results_v2.json").read_text())
    cl_p = json.loads((ROOT / "research/independent_v2/cl_prior_kl_summary.json").read_text())
    cl_r = json.loads((ROOT / "research/independent_v2/cl_replay_kl_summary.json").read_text())
    r14 = json.loads((ROOT / "research/independent_v2/round14_summary.json").read_text())
    ev4 = json.loads((ROOT / "research/independent_v2/final_eval_4seed.json").read_text())

    assert d["ppo_v2"]["episodes"] == ppo2["total_episodes"]
    assert d["ppo_v2"]["peak_overall"] == ppo2["peak_eval"]["overall_score"]
    assert d["ppo_v2"]["final_overall"] == ppo2["final_eval"]["overall_score"]
    assert d["cl_arms"]["prior_kl"]["scores"] == cl_p["score_matrix"]
    assert d["cl_arms"]["prior_kl"]["metrics"] == cl_p["cl_metrics"]
    assert d["cl_arms"]["replay_kl"]["scores"] == cl_r["score_matrix"]
    assert d["cl_arms"]["replay_kl"]["metrics"] == cl_r["cl_metrics"]
    for arm in ("naive", "prior_kl", "replay_kl"):
        assert d["cl_arms"][arm]["eval4_score"] == ev4["cl_arms"][arm]["vs_init_4seed"]["overall_paired_score"]
        assert d["cl_arms"][arm]["staff_score"] == ev4["cl_arms"][arm]["vs_staff_2seed"]["overall_paired_score"]
    assert d["v21_r14"]["games"] == r14["protocol"]["total_games"] == 42
    assert d["v21_r14"]["steps"] == r14["protocol"]["total_opt_steps"] == 156
    assert d["v21_r14"]["vs_init_score"] == r14["eval_r14_vs_init_4seed"]["overall_paired_score"]
    assert d["v21_r14"]["vs_staff_score"] == r14["eval_r14_vs_staff_4seed"]["overall_paired_score"]
    assert d["v21_r14"]["blank_score"] == r14["eval_r14_blank_2seed"]["overall_paired_score"]
    assert d["v21_r14"]["shuffled_score"] == r14["eval_r14_shuffled_2seed"]["overall_paired_score"]

    p2 = json.loads((ROOT / "research/independent_v2/phase2_dev_controls.json").read_text())["results"]
    assert d["phase2_dev"]["tempo05_vs_init"] == p2["ctrl_tempo05_vs_init"]["overall_paired_score"]
    assert d["phase2_dev"]["r14_intact_vs_init"] == p2["vlm_r14_intact_vs_init"]["overall_paired_score"]
    assert d["phase2_dev"]["r14_shuffled_vs_init"] == p2["vlm_r14_shuffled_vs_init"]["overall_paired_score"]
    assert d["phase2_dev"]["r14_blank_vs_init"] == p2["vlm_r14_blank_vs_init"]["overall_paired_score"]
    assert d["phase2_dev"]["tempo05_vs_staff"] == p2["ctrl_tempo05_vs_staff"]["overall_paired_score"]
    assert d["phase2_dev"]["uniform_vs_staff"] == p2["ctrl_uniform_vs_staff"]["overall_paired_score"]
    assert d["phase2_dev"]["ppo2_vs_staff"] == p2["grand_ppo_v2_u160_vs_staff"]["overall_score"]
    assert d["phase2_dev"]["cl_naive_vs_staff"] == p2["vlm_cl_naive_s3_vs_staff"]["overall_paired_score"]
    assert d["phase2_dev"]["r14_vs_staff"] == p2["vlm_r14_vs_staff"]["overall_paired_score"]

    ppo21 = json.loads((ROOT / "research/grand_ppo/results_v21.json").read_text())
    h21 = ppo21["holdout_82009_82016"]
    hh21 = ppo21["head_to_head_holdout"]
    assert d["ppo_v21"]["episodes"] == ppo21["total_episodes"]
    assert d["ppo_v21"]["steps"] == ppo21["total_steps"]
    assert d["ppo_v21"]["pbrs_coef"] == ppo21["pbrs_coef"]
    assert d["ppo_v21"]["best_val_update"] == ppo21["best_val_update"]
    assert d["ppo_v21"]["best_val_score"] == ppo21["best_val_score_on_val8"]
    assert d["ppo_v21"]["holdout_best_stoch"] == h21["grand_ppo_v21_best_val"]["overall_paired_score"]
    assert d["ppo_v21"]["holdout_best_det"] == h21["grand_ppo_v21_best_val_det"]["overall_paired_score"]
    assert d["ppo_v21"]["holdout_final_stoch"] == h21["grand_ppo_v21_final_u200"]["overall_paired_score"]
    assert d["ppo_v21"]["holdout_v2_stoch"] == h21["grand_ppo_v2_u160_legacy"]["overall_paired_score"]
    assert d["ppo_v21"]["holdout_ppo_rand"] == h21["ppo_uniform_random_4ord"]["overall_paired_score"]
    assert d["ppo_v21"]["holdout_tempo_matched"] == h21["ctrl_tempo_random_matched_4ord"]["overall_paired_score"]
    assert d["ppo_v21"]["holdout_best_det_lost_org"] == h21["grand_ppo_v21_best_val_det"]["challenger_collapse_rate"]
    assert d["ppo_v21"]["holdout_rand_lost_org"] == h21["ppo_uniform_random_4ord"]["challenger_collapse_rate"]
    assert d["ppo_v21"]["h2h_best_vs_rand"] == hh21["v21_best_vs_ppo_uniform_random_holdout"]["overall_paired_score"]
    assert d["ppo_v21"]["h2h_best_det_vs_v2_det"] == hh21["v21_best_det_vs_v2_u160_det_holdout"]["overall_paired_score"]


def test_lesson_26_controls_and_holdout_matches_published_json():
    page = (DOCS / "learn.html").read_text()
    a = json.loads(re.search(r"^const grandAudit=(.*?);$", page, re.M).group(1))
    p2 = json.loads((ROOT / "research/independent_v2/phase2_dev_controls.json").read_text())
    r21 = json.loads((ROOT / "research/grand_ppo/results_v21.json").read_text())

    assert a["r14_minus_tempo05_score"] == p2["paired_comparisons"]["r14_intact_minus_tempo05_vs_init"]["mean_score_diff"]
    assert a["r14_minus_tempo05_margin"] == p2["paired_comparisons"]["r14_intact_minus_tempo05_vs_init"]["mean_margin_diff"]
    assert a["tempo_rows"][0][1] == p2["results"]["ctrl_tempo05_vs_init"]["overall_paired_score"]
    assert a["tempo_rows"][1][1] == p2["results"]["vlm_r14_intact_vs_init"]["overall_paired_score"]
    assert a["holdout_rows"][0][2] == r21["holdout_82009_82016"]["grand_ppo_v21_final_u200"]["overall_paired_score"]
    assert a["holdout_rows"][1][2] == r21["holdout_82009_82016"]["grand_ppo_v21_best_val_det"]["overall_paired_score"]
    assert a["holdout_rows"][2][2] == r21["holdout_82009_82016"]["grand_ppo_v21_best_val"]["overall_paired_score"]
    assert a["h2h_rows"][0][1] == r21["head_to_head_holdout"]["v21_best_vs_ppo_uniform_random_holdout"]["overall_paired_score"]
    assert a["h2h_rows"][1][1] == r21["head_to_head_holdout"]["v21_best_det_vs_v2_u160_det_holdout"]["overall_paired_score"]
    assert a["v21_best_margin_over_v2"] == r21["paired_differences_holdout"]["v21_best_minus_v2_u160"]["mean_margin_diff"]


def test_lesson_27_v31_capacity_vs_exploration_matches_published_json():
    page = (DOCS / "learn.html").read_text()
    v31 = json.loads(re.search(r"^const grandV31=(.*?);$", page, re.M).group(1))
    r31 = json.loads((ROOT / "research/grand_ppo/results_v31.json").read_text())
    m = r31["models_holdout"]
    h = r31["h2h_vs_v21_holdout"]

    assert v31["params"] == m["bc_kl_ppo_best"]["params"] == 435728
    assert v31["staff_holdout"] == r31["baselines_holdout"]["staff_vs_staff"]["score"]
    assert v31["no_op_holdout"] == r31["baselines_holdout"]["no_op_vs_staff"]["score"]
    assert v31["bc_only_stoch"] == m["bc_only"]["holdout_stoch"]["score"]
    assert v31["bc_only_det"] == m["bc_only"]["holdout_det"]["score"]
    assert v31["bc_kl_best_stoch"] == m["bc_kl_ppo_best"]["holdout_stoch"]["score"]
    assert v31["bc_kl_best_det"] == m["bc_kl_ppo_best"]["holdout_det"]["score"]
    assert v31["bc_kl_final_stoch"] == m["bc_kl_ppo_final"]["holdout_stoch"]["score"]
    assert v31["bc_kl_final_det"] == m["bc_kl_ppo_final"]["holdout_det"]["score"]
    assert v31["bc_kl_best_det_austerlitz"] == m["bc_kl_ppo_best"]["holdout_det"]["by_site"]["austerlitz"]["score"]
    assert v31["bc_kl_best_det_austerlitz_s0"] == m["bc_kl_ppo_best"]["holdout_det"]["by_site"]["austerlitz"]["side_0"]["score"]
    assert v31["bc_kl_final_stoch_leipzig"] == m["bc_kl_ppo_final"]["holdout_stoch"]["by_site"]["leipzig"]["score"]
    assert v31["bc_kl_final_stoch_leipzig_s1"] == m["bc_kl_ppo_final"]["holdout_stoch"]["by_site"]["leipzig"]["side_1"]["score"]
    assert v31["h2h_bc_kl_vs_v21"] == h["bc_kl_ppo_best"]["score"]
    assert v31["h2h_bc_only_vs_v21"] == h["bc_only"]["score"]
    assert v31["h2h_pure_wp_s137_vs_v21"] == h["pure_waypoint_turn_s137_best"]["score"]
    assert v31["holdout_rows"][0][2] == m["bc_kl_ppo_best"]["holdout_det"]["score"]
    assert v31["holdout_rows"][2][5] == m["bc_kl_ppo_final"]["matched_controls"]["seed_29"]["random_score"]
    assert v31["holdout_rows"][5][2] == m["pure_flat_turn_best"]["holdout_stoch"]["score"]
    assert v31["holdout_rows"][6][2] == m["pure_waypoint_turn_s137_best"]["holdout_stoch"]["score"]
