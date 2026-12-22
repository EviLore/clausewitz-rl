"""Guard the interactive course against drift from the published run."""

import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import tempfile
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
    assert len(set(lessons)) == len(lessons) == 33
    assert lessons[-1] == "multitheater-generalization"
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
    assert 'id="meter" max="66"' in page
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
    assert 'id="meter" max="66"' in page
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

    # Validate every holdout row and map/H2H row in Lesson 27 against results_v31.json
    row_specs = [
        ("bc_kl_ppo_best", "holdout_det", None),
        ("bc_only", "holdout_det", None),
        ("bc_kl_ppo_final", "holdout_stoch", "seed_29"),
        ("bc_only", "holdout_stoch", "seed_29"),
        ("bc_kl_ppo_best", "holdout_stoch", "seed_29"),
        ("pure_flat_turn_best", "holdout_stoch", "seed_29"),
        ("pure_waypoint_turn_s137_best", "holdout_stoch", "seed_29"),
        ("pure_waypoint_turn_best", "holdout_stoch", "seed_29"),
        ("pure_waypoint_plan_final", "holdout_stoch", "seed_29"),
        ("pure_flat_plan_best", "holdout_stoch", "seed_29"),
    ]
    assert len(v31["holdout_rows"]) == len(row_specs)
    for row, (key, mode, ctrl_key) in zip(v31["holdout_rows"], row_specs, strict=True):
        ev = m[key][mode]
        assert row[2] == ev["score"]
        assert row[3] == ev["mean_margin"]
        assert row[4] == ev["lost_org_rate"]
        assert isinstance(row[6], str) and len(row[6]) > 0
        if ctrl_key is None:
            assert row[5] is None
        else:
            mc = m[key]["matched_controls"][ctrl_key]
            assert row[5] == mc["random_score"]

    assert len(v31["map_h2h_rows"]) == 5
    assert f"{m['bc_kl_ppo_best']['holdout_det']['by_site']['austerlitz']['score']*100:.1f}%" in v31["map_h2h_rows"][0][2]
    assert f"{m['bc_kl_ppo_final']['holdout_stoch']['by_site']['leipzig']['score']*100:.1f}%" in v31["map_h2h_rows"][1][2]
    assert f"{h['bc_kl_ppo_best']['score']*100:.1f}%" in v31["map_h2h_rows"][2][2]
    assert f"{h['bc_only']['score']*100:.1f}%" in v31["map_h2h_rows"][3][2]
    assert f"{h['pure_waypoint_turn_s137_best']['score']*100:.1f}%" in v31["map_h2h_rows"][4][2]

    # Guard against stale print footer, stale final CTA, and JS syntax errors
    assert "Try all 52 checks" not in page
    assert "Try all 58 checks" not in page
    assert "Try all 60 checks" not in page
    assert "Try all 62 checks" not in page
    assert "Try all 64 checks" not in page
    assert "Try all 66 checks" in page
    assert "research/grand_ppo/V8.md" in page.split("pages.forEach((page,i)=>{")[-1]
    if shutil.which("node"):
        script = page.split("<script>", 1)[1].rsplit("</script>", 1)[0]
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(script)
            tmp_js = Path(tf.name)
        try:
            chk = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
            assert chk.returncode == 0, chk.stderr
        finally:
            tmp_js.unlink(missing_ok=True)


def test_v3_and_v4_markdown_reports_match_published_json():
    r31 = json.loads((ROOT / "research/grand_ppo/results_v31.json").read_text())
    v3_md = (ROOT / "research/grand_ppo/V3.md").read_text()

    # Check staff_vs_staff fixed objective hit rate
    assert r31["baselines_holdout"]["staff_vs_staff"]["objective_hit_rate"] > 0.90
    assert "| `staff vs staff` (reference) | Ref | `0.5000` | `0.00` | `16.7%` | `96.2%` |" in v3_md

    # Verify every model row in V3.md matches results_v31.json exactly
    v3_rows = [
        ("bc_kl_ppo_best", "holdout_det", "| **`bc_kl_ppo` `best_val` (`u20`, det)** |"),
        ("bc_only", "holdout_det", "| **`bc_only` (`waypoint-turn`, det)** |"),
        ("bc_kl_ppo_final", "holdout_stoch", "| **`bc_kl_ppo` `final` (`u80`, stoch)** |"),
        ("bc_only", "holdout_stoch", "| `bc_only` (`waypoint-turn`, stoch) |"),
        ("bc_kl_ppo_best", "holdout_stoch", "| `bc_kl_ppo` `best_val` (`u20`, stoch) |"),
        ("bc_kl_ppo_v2_best", "holdout_stoch", "| `bc_kl_ppo_v2` `best_val` (stoch) |"),
        ("pure_flat_turn_best", "holdout_stoch", "| `pure_flat_turn` `best_val` (`s42`) |"),
        ("pure_waypoint_turn_s137_best", "holdout_stoch", "| `pure_waypoint_turn` `best_val` (`s137`) |"),
        ("pure_waypoint_turn_best", "holdout_stoch", "| `pure_waypoint_turn` `best_val` (`s42`) |"),
        ("pure_waypoint_plan_final", "holdout_stoch", "| `pure_waypoint_plan` `final` (`s42`) |"),
        ("pure_sp_waypoint_plan_best", "holdout_stoch", "| `pure_sp_waypoint_plan` `best_val` (`sp`) |"),
        ("pure_flat_turn_final", "holdout_stoch", "| `pure_flat_turn` `final` (`s42`) |"),
        ("pure_waypoint_turn_s137_final", "holdout_stoch", "| `pure_waypoint_turn` `final` (`s137`) |"),
        ("pure_waypoint_turn_final", "holdout_stoch", "| `pure_waypoint_turn` `final` (`s42`) |"),
        ("pure_flat_plan_best", "holdout_stoch", "| `pure_flat_plan` `best_val` (`s42`) |"),
        ("pure_waypoint_plan_best", "holdout_stoch", "| `pure_waypoint_plan` `best_val` (`s42`) |"),
        ("pure_flat_plan_final", "holdout_stoch", "| `pure_flat_plan` `final` (`s42`) |"),
    ]
    for key, mode, prefix in v3_rows:
        matches = [ln for ln in v3_md.splitlines() if ln.startswith(prefix)]
        assert len(matches) == 1, f"Missing or duplicate V3.md row for {key} ({mode})"
        line = matches[0]
        ev = r31["models_holdout"][key][mode]
        ci = ev["score_ci95_seed_clustered"]
        assert f"`{ev['score']:.4f}`" in line
        assert f"`[{ci[0]:.3f}, {ci[1]:.3f}]`" in line
        assert f"`{ev['mean_margin']:.2f}`" in line
        for site in ("waterloo", "austerlitz", "leipzig"):
            s0 = ev["by_site"][site]["side_0"]["score"]
            s1 = ev["by_site"][site]["side_1"]["score"]
            assert f"`{s0:.2f} / {s1:.2f}`" in line
        if mode == "holdout_stoch":
            mc = r31["models_holdout"][key]["matched_controls"]["seed_29"]
            dci = mc["score_diff_ci95_seed_clustered"]
            assert f"`{mc['random_score']:.4f}`" in line
            assert f"`{mc['score_diff']:+.4f}`" in line
            assert f"`[{dci[0]:+.3f}, {dci[1]:+.3f}]`" in line

    # Check V4.md exit_bc_clean rollout/turn counts and cum_searched_games
    r4 = json.loads((ROOT / "research/grand_ppo/results_v4.json").read_text())
    v4_md = (ROOT / "research/grand_ppo/V4.md").read_text()
    tm = r4["models_holdout"]["exit_bc_clean_best"]["train_meta"]
    assert tm["cum_searched_games"] == 52
    assert tm["cum_sims"] == 18364
    assert "`18,364` rollouts (`1.43M` sim turns)" in v4_md

    # Check Lesson 28 (grandV5) and V5.md match results_v5.json exactly
    page = (DOCS / "learn.html").read_text()
    v5 = json.loads(re.search(r"^const grandV5=(.*?);$", page, re.M).group(1))
    r5 = json.loads((ROOT / "research/grand_ppo/results_v5.json").read_text())
    v5_md = (ROOT / "research/grand_ppo/V5.md").read_text()
    m5 = r5["models_holdout"]
    h5 = r5["h2h_vs_v21_holdout"]
    p5 = r5["paired_contrasts_holdout"]

    assert r5["locked_test_seeds_untouched"] is True
    assert v5["v5_s42_ppo_det"] == m5["v5_s42_ppo_best"]["holdout_det"]["score"]
    assert v5["v5_s42_ppo_det_margin"] == m5["v5_s42_ppo_best"]["holdout_det"]["mean_margin"]
    assert v5["v5_s42_ppo_det_org"] == m5["v5_s42_ppo_best"]["holdout_det"]["lost_org_rate"]
    assert v5["v5_s42_ppo_stoch"] == m5["v5_s42_ppo_best"]["holdout_stoch"]["score"]
    assert v5["v5_s42_ppo_det_leipzig"] == m5["v5_s42_ppo_best"]["holdout_det"]["by_site"]["leipzig"]["score"]
    assert v5["v5_s137_ppo_det"] == m5["v5_s137_ppo_best"]["holdout_det"]["score"]
    assert v5["v5_s137_ppo_det_austerlitz_s0"] == m5["v5_s137_ppo_best"]["holdout_det"]["by_site"]["austerlitz"]["side_0"]["score"]
    assert v5["s42_ppo_lift_det"] == p5["v5_s42_ppo_best_det_vs_v5_s42_exit_best_stoch_det"]["diff"]
    assert v5["s137_ppo_lift_det"] == p5["v5_s137_ppo_best_det_vs_v5_s137_exit_best_stoch_det"]["diff"]
    assert v5["h2h_s42_exit_det"] == h5["v5_s42_exit_best_stoch"]["det_vs_det"]["score"]
    assert v5["h2h_s42_ppo_stoch"] == h5["v5_s42_ppo_best"]["stoch_vs_stoch"]["score"]
    assert v5["h2h_s137_ppo_det"] == h5["v5_s137_ppo_best"]["det_vs_det"]["score"]
    assert v5["h2h_s137_ppo_stoch"] == h5["v5_s137_ppo_best"]["stoch_vs_stoch"]["score"]
    assert len(v5["progression_rows"]) == 8
    assert len(v5["h2h_rows"]) == 5

    # Verify V5.md holdout table rows match results_v5.json
    v5_rows = [
        ("v5_s42_ppo_best", "holdout_det", "| **`v5_s42_ppo_best`** (`ExIt+KL-PPO`, `s42`) | **det** |"),
        ("v5_s137_ppo_best", "holdout_det", "| **`v5_s137_ppo_best`** (`ExIt+KL-PPO`, `s137`) | **det** |"),
        ("v5_s42_ppo_best", "holdout_stoch", "| **`v5_s42_ppo_best`** (`ExIt+KL-PPO`, `s42`) | stoch |"),
        ("v5_s42_exit_best_stoch", "holdout_stoch", "| `v5_s42_exit_best_stoch` (`ExIt-only`, `s42`) | stoch |"),
        ("v5_s137_ppo_best", "holdout_stoch", "| `v5_s137_ppo_best` (`ExIt+KL-PPO`, `s137`) | stoch |"),
        ("v5_s137_exit_best_det", "holdout_stoch", "| `v5_s137_exit_best_det` (`ExIt-only`, `s137`) | stoch |"),
        ("v5_s137_exit_best_det", "holdout_det", "| `v5_s137_exit_best_det` (`ExIt-only`, `s137`) | det |"),
        ("v5_s42_exit_best_stoch", "holdout_det", "| `v5_s42_exit_best_stoch` (`ExIt-only`, `s42`) | det |"),
        ("v5_s137_exit_best_stoch", "holdout_det", "| `v5_s137_exit_best_stoch` (`ExIt-only`, `s137`) | det |"),
    ]
    for key, mode, prefix in v5_rows:
        matches = [ln for ln in v5_md.splitlines() if ln.startswith(prefix)]
        assert len(matches) == 1, f"Missing V5.md row for {key} ({mode})"
        line = matches[0]
        ev = m5[key][mode]
        ci = ev["score_ci95_seed_clustered"]
        mc_k = "matched_controls_det" if mode == "holdout_det" else "matched_controls_stoch"
        mc = m5[key][mc_k]["seed_29"]
        dci = mc["score_diff_ci95_seed_clustered"]
        assert f"`{ev['score']:.4f}`" in line
        assert f"`[{ci[0]:.3f}, {ci[1]:.3f}]`" in line
        assert f"`{ev['mean_margin']:.2f}`" in line
        assert f"`{mc['random_score']:.4f}`" in line
        assert f"`{mc['score_diff']:+.4f}`" in line
        assert f"`[{dci[0]:+.3f}, {dci[1]:+.3f}]`" in line


def test_v6_lesson_and_markdown_match_published_json():
    page = (DOCS / "learn.html").read_text()
    v6 = json.loads(re.search(r"^const grandV6=(.*?);$", page, re.M).group(1))
    r6 = json.loads((ROOT / "research/grand_ppo/results_v6.json").read_text())
    v6_md = (ROOT / "research/grand_ppo/V6.md").read_text()
    m6 = r6["models_holdout"]
    s6 = r6["scramble_ablations_holdout"]
    h6 = r6["h2h_vs_v21_holdout"]
    p6 = r6["paired_contrasts_holdout"]

    assert r6["locked_test_seeds_untouched"] is True
    assert r6["locked_test_seed_range"] == [92001, 92016]
    assert v6["s42_mk_st"] == m6["v6_s42_markov_sharp_best"]["holdout_stoch"]["score"]
    assert v6["s42_cur_st"] == m6["v6_s42_current_only_best"]["holdout_stoch"]["score"]
    assert v6["s42_rec_st"] == m6["v6_s42_recurrent_best"]["holdout_stoch"]["score"]
    assert v6["s42_rec_st_margin"] == m6["v6_s42_recurrent_best"]["holdout_stoch"]["mean_margin"]
    assert v6["s42_rec_vs_mk_st"] == p6["v6_s42_recurrent_best_vs_v6_s42_markov_sharp_best_stoch"]["diff"]
    assert v6["s137_mk_st"] == m6["v6_s137_markov_sharp_best"]["holdout_stoch"]["score"]
    assert v6["s137_cur_st"] == m6["v6_s137_current_only_best"]["holdout_stoch"]["score"]
    assert v6["s137_rec_st"] == m6["v6_s137_recurrent_best"]["holdout_stoch"]["score"]
    assert v6["s137_rec_dt"] == m6["v6_s137_recurrent_best"]["holdout_det"]["score"]
    assert v6["wf_rec_dist_st"] == m6["v6_wf_recurrent_dist"]["holdout_stoch"]["score"]
    assert v6["wf_rec_dist_margin"] == m6["v6_wf_recurrent_dist"]["holdout_stoch"]["mean_margin"]
    assert v6["wf_rec_ppo_st"] == m6["v6_wf_recurrent_ppo_best"]["holdout_stoch"]["score"]
    assert v6["wf_rec_ppo_margin"] == m6["v6_wf_recurrent_ppo_best"]["holdout_stoch"]["mean_margin"]
    assert v6["wf_rec_ppo_org"] == m6["v6_wf_recurrent_ppo_best"]["holdout_stoch"]["lost_org_rate"]
    assert v6["wf_cur_ppo_dt"] == m6["v6_wf_current_only_ppo_det"]["holdout_det"]["score"]
    assert v6["wf_cur_best_ws0_dt"] == m6["v6_wf_current_only_ppo_best"]["holdout_det"]["by_site"]["waterloo"]["side_0"]["score"]
    assert v6["h2h_wf_rec_st"] == h6["v6_wf_recurrent_ppo_best"]["stoch_vs_stoch"]["score"]
    assert v6["h2h_wf_rec_dt"] == h6["v6_wf_recurrent_ppo_best"]["det_vs_det"]["score"]
    assert v6["h2h_s137_rec_st"] == h6["v6_s137_recurrent_best"]["stoch_vs_stoch"]["score"]
    assert v6["scr_s42_cur_st"] == s6["v6_s42_recurrent_best"]["intact_minus_current_only_stoch"]["diff"]
    assert v6["scr_s42_scr_st"] == s6["v6_s42_recurrent_best"]["intact_minus_scrambled_stoch"]["diff"]
    assert v6["scr_s137_cur_st"] == s6["v6_s137_recurrent_best"]["intact_minus_current_only_stoch"]["diff"]
    assert v6["scr_s137_scr_st"] == s6["v6_s137_recurrent_best"]["intact_minus_scrambled_stoch"]["diff"]
    assert v6["scr_wf_cur_st"] == s6["v6_wf_recurrent_ppo_best"]["intact_minus_current_only_stoch"]["diff"]
    assert v6["scr_wf_scr_st"] == s6["v6_wf_recurrent_ppo_best"]["intact_minus_scrambled_stoch"]["diff"]
    assert len(v6["track_a_rows"]) == 6
    assert len(v6["track_b_rows"]) == 5
    assert len(v6["scramble_rows"]) == 3

    # Verify key V6.md figures match results_v6.json
    assert f"{m6['v6_s42_recurrent_best']['holdout_stoch']['score']*100:.2f}%" in v6_md
    assert f"{m6['v6_wf_recurrent_ppo_best']['holdout_stoch']['score']*100:.2f}%" in v6_md
    assert f"{m6['v6_wf_current_only_ppo_det']['holdout_det']['score']*100:.2f}%" in v6_md
    assert f"{h6['v6_wf_recurrent_ppo_best']['stoch_vs_stoch']['score']*100:.2f}%" in v6_md
    assert "92001–92016" in v6_md


def test_v7_lesson_and_markdown_match_published_json():
    page = (DOCS / "learn.html").read_text()
    v7 = json.loads(re.search(r"^const grandV7=(.*?);$", page, re.M).group(1))
    r7 = json.loads((ROOT / "research/grand_ppo/results_v7.json").read_text())
    v7_md = (ROOT / "research/grand_ppo/V7.md").read_text()
    m7 = r7["models_holdout"]
    ns7 = r7["nonstationary_holdout"]
    ss7 = r7["scramble_ablations_staff_holdout"]
    sn7 = r7["scramble_ablations_ns_holdout"]
    pc7 = r7["paired_contrasts_holdout"]
    h7 = r7["h2h_vs_v21_holdout"]

    assert r7["locked_test_seeds_untouched"] is True
    assert r7["locked_test_seed_range"] == [92001, 92016]
    assert r7["unseen_pivot_turn"] == 29
    assert v7["s137_dt"] == m7["v7_s137_ppo_best"]["holdout_det"]["score"]
    assert v7["s137_dt_margin"] == m7["v7_s137_ppo_best"]["holdout_det"]["mean_margin"]
    assert v7["s137_dt_org"] == m7["v7_s137_ppo_best"]["holdout_det"]["lost_org_rate"]
    assert v7["s137_st"] == m7["v7_s137_ppo_best"]["holdout_stoch"]["score"]
    assert v7["s137_st_margin"] == m7["v7_s137_ppo_best"]["holdout_stoch"]["mean_margin"]
    assert v7["s42_st"] == m7["v7_s42_ppo_best"]["holdout_stoch"]["score"]
    assert v7["s42_st_margin"] == m7["v7_s42_ppo_best"]["holdout_stoch"]["mean_margin"]
    assert v7["s42_dt"] == m7["v7_s42_ppo_best"]["holdout_det"]["score"]
    assert v7["s42_dt_margin"] == m7["v7_s42_ppo_best"]["holdout_det"]["mean_margin"]
    assert v7["ns_rec_staff_dt"] == m7["v7_ns_recurrent_final"]["holdout_det"]["score"]
    assert v7["ns_cur_staff_dt"] == m7["v7_ns_current_only_final"]["holdout_det"]["score"]
    assert v7["ns_rec_ns_dt"] == ns7["v7_ns_recurrent_final"]["det"]["score"]
    assert v7["ns_cur_ns_dt"] == ns7["v7_ns_current_only_final"]["det"]["score"]
    assert v7["s137_ns_dt"] == ns7["v7_s137_ppo_best"]["det"]["score"]
    assert v7["s137_ns_dt_margin"] == ns7["v7_s137_ppo_best"]["det"]["mean_margin"]
    assert v7["scr_s137_staff_dt"] == ss7["v7_s137_ppo_best"]["intact_minus_scrambled_det"]["diff"]
    assert v7["cur_s137_staff_dt"] == ss7["v7_s137_ppo_best"]["intact_minus_current_only_det"]["diff"]
    assert v7["scr_ns_rec_ns_dt"] == sn7["v7_ns_recurrent_final"]["intact_minus_scrambled_det"]["diff"]
    assert v7["scr_v6_ns_dt"] == sn7["v6_s42_anchor"]["intact_minus_scrambled_det"]["diff"]
    assert v7["pc_ns_staff_dt"] == pc7["v7_ns_recurrent_vs_current_only_staff_det"]["diff"]
    assert v7["pc_ns_ns_dt"] == pc7["v7_ns_recurrent_vs_current_only_ns_det"]["diff"]
    assert v7["h2h_s137_det_dt"] == h7["v7_s137_ppo_det"]["det_vs_det"]["score"]
    assert v7["h2h_s42_best_dt"] == h7["v7_s42_ppo_best"]["det_vs_det"]["score"]
    assert v7["h2h_s137_best_st"] == h7["v7_s137_ppo_best"]["stoch_vs_stoch"]["score"]
    assert len(v7["c1_rows"]) == 5
    assert len(v7["c2_rows"]) == 3
    assert len(v7["order_rows"]) == 4

    assert f"{m7['v7_s137_ppo_best']['holdout_det']['score']*100:.2f}%" in v7_md
    assert f"{m7['v7_s137_ppo_best']['holdout_stoch']['score']*100:.2f}%" in v7_md
    assert f"{ns7['v7_s137_ppo_best']['det']['score']*100:.2f}%" in v7_md
    assert f"{h7['v7_s137_ppo_det']['det_vs_det']['score']*100:.2f}%" in v7_md
    assert "92001–92016" in v7_md


def test_v8_lesson_and_markdown_match_published_json():
    page = (DOCS / "learn.html").read_text()
    v8 = json.loads(re.search(r"^const grandV8=(.*?);$", page, re.M).group(1))
    r8 = json.loads((ROOT / "research/grand_ppo/results_v8.json").read_text())
    v8_md = (ROOT / "research/grand_ppo/V8.md").read_text()
    m8 = r8["models_holdout"]
    p8 = r8["proc_bench_dev_holdout"]
    ns8 = r8["nonstationary_holdout"]
    pc8 = r8["paired_contrasts_holdout"]
    h8 = r8["h2h_vs_v21_holdout"]
    w8 = r8["wf_discovered_schedule_holdout"]

    assert r8["locked_test_seeds_untouched"] is True
    assert r8["locked_test_seed_range"] == [92001, 92016]
    assert v8["wf_sched_train"] == w8["train_16g"]["score"]
    assert v8["wf_sched_val"] == w8["val_8g"]["score"]
    assert v8["wf_sched_hold"] == w8["holdout_8g"]["score"]
    assert v8["wf_sched_hold_coll"] == w8["holdout_8g"]["collapsed"]
    assert v8["dag_hist_st"] == m8["v8_wf_dagger_r2"]["holdout_stoch"]["score"]
    assert v8["dag_hist_st_margin"] == m8["v8_wf_dagger_r2"]["holdout_stoch"]["mean_margin"]
    assert v8["dag_hist_st_org"] == m8["v8_wf_dagger_r2"]["holdout_stoch"]["lost_org_rate"]
    assert v8["dag_hist_dt"] == m8["v8_wf_dagger_r2"]["holdout_det"]["score"]
    assert v8["dag_hist_dt_org"] == m8["v8_wf_dagger_r2"]["holdout_det"]["lost_org_rate"]
    assert v8["dag_proc_st"] == p8["v8_wf_dagger_r2"]["stoch"]["score"]
    assert v8["dag_proc_dt"] == p8["v8_wf_dagger_r2"]["det"]["score"]
    assert v8["dag_proc_dt_margin"] == p8["v8_wf_dagger_r2"]["det"]["mean_margin"]
    assert v8["dag_proc_dt_org"] == p8["v8_wf_dagger_r2"]["det"]["lost_org_rate"]
    assert v8["dag_ns_dt"] == ns8["v8_wf_dagger_r2"]["det"]["score"]
    assert v8["dag_ns_dt_margin"] == ns8["v8_wf_dagger_r2"]["det"]["mean_margin"]
    assert v8["dag_ns_st"] == ns8["v8_wf_dagger_r2"]["stoch"]["score"]
    assert v8["dag_ns_st_margin"] == ns8["v8_wf_dagger_r2"]["stoch"]["mean_margin"]
    assert v8["dag_h2h_st"] == h8["v8_wf_dagger_r2"]["stoch_vs_stoch"]["score"]
    assert v8["exit2_hist_dt"] == m8["v8_exit2_s137"]["holdout_det"]["score"]
    assert v8["exit2_hist_dt_margin"] == m8["v8_exit2_s137"]["holdout_det"]["mean_margin"]
    assert v8["exit2_hist_st"] == m8["v8_exit2_s137"]["holdout_stoch"]["score"]
    assert v8["exit2_proc_st"] == p8["v8_exit2_s137"]["stoch"]["score"]
    assert v8["exit2_proc_dt"] == p8["v8_exit2_s137"]["det"]["score"]
    assert v8["exit2_proc_dt_org"] == p8["v8_exit2_s137"]["det"]["lost_org_rate"]
    assert v8["exit2_ns_dt"] == ns8["v8_exit2_s137"]["det"]["score"]
    assert v8["exit2_h2h_dt"] == h8["v8_exit2_s137"]["det_vs_det"]["score"]
    assert v8["exit2_h2h_dt_margin"] == h8["v8_exit2_s137"]["det_vs_det"]["mean_margin"]
    assert v8["wf_ppo_det_proc_st"] == p8["v8_wf_ppo_det"]["stoch"]["score"]
    assert v8["wf_ppo_best_ns_st"] == ns8["v8_wf_ppo_best"]["stoch"]["score"]
    assert v8["pc_exit2_vs_v6_proc_st"] == pc8["v8_exit2_s137_vs_v6_s137_anchor_proc_stoch"]["diff"]
    assert v8["pc_exit2_vs_iter1_proc_st"] == pc8["v8_exit2_s137_vs_v8_multi_s137_comb_proc_stoch"]["diff"]
    assert v8["pc_wfppo_vs_v7_proc_st"] == pc8["v8_wf_ppo_det_vs_v7_s137_anchor_proc_stoch"]["diff"]
    assert v8["pc_dag_vs_v7_proc_dt"] == pc8["v8_wf_dagger_r2_vs_v7_s137_anchor_proc_det"]["diff"]
    assert len(v8["overview_rows"]) == 5
    assert len(v8["wf_rows"]) == 4
    assert len(v8["contrast_rows"]) == 4

    assert f"{m8['v8_wf_dagger_r2']['holdout_stoch']['score']*100:.2f}%" in v8_md
    assert f"{m8['v8_exit2_s137']['holdout_det']['score']*100:.2f}%" in v8_md
    assert f"{ns8['v8_wf_dagger_r2']['det']['score']*100:.2f}%" in v8_md
    assert f"{h8['v8_exit2_s137']['det_vs_det']['score']*100:.2f}%" in v8_md
    assert f"{w8['holdout_8g']['score']*100:.2f}%" in v8_md
    assert "92001–92016" in v8_md
