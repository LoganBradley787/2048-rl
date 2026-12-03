import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import evaluate_ntuple  # noqa: E402

from game2048 import ntuple as nt  # noqa: E402


def test_evaluate_script_covers_cool_mode_tree_and_beam(tmp_path, capsys):
    n = nt.NTupleNet()
    n.train_choose(games=50, threads=2, seed=1, max_moves=300)
    n.save(tmp_path / "w.bin", weights_only=True)
    n.close()
    evaluate_ntuple.main(["--weights", str(tmp_path / "w.bin"), "--choose", "--depths", "1", "--beam", "4:3,4:3:2:2",
                          "--games", "2", "--threads", "2", "--max-moves", "300", "--json", str(tmp_path / "e.json")])
    out = json.loads((tmp_path / "e.json").read_text())
    assert out["meta"]["mode"] == "choose"
    assert set(out["evals"]) == {"tree-1", "beam-4:3", "beam-4:3:2:2"}
    assert all(v["games"] == 2 and v["mean_score"] > 0 for v in out["evals"].values())
    assert "beam-4:3:2:2" in capsys.readouterr().out


def test_evaluate_games_resumes_and_shards_add_up_to_the_same_games(tmp_path, capsys):
    import evaluate_games

    n = nt.NTupleNet(patterns=[[0, 1, 2, 3], [4, 5, 6, 7]], tc=False)
    n.train(games=300, threads=2, seed=1, alpha_plain=0.1)
    n.save(tmp_path / "w.bin", weights_only=True)
    whole = n.play(games=6, depth=1, threads=2, seed=11)
    assert (n.play(games=2, depth=1, threads=1, seed=11, first=3)["scores"] == whole["scores"][3:5]).all()
    n.close()

    common = ["--weights", str(tmp_path / "w.bin"), "--depth", "1", "--seed", "11", "--threads", "2"]
    evaluate_games.main([*common, "--games", "6", "--shard", "0/2", "--out", str(tmp_path / "a.csv")])
    evaluate_games.main([*common, "--games", "4", "--shard", "1/2", "--out", str(tmp_path / "b.csv")])   # stopped early
    assert sorted(evaluate_games.read_games(tmp_path / "b.csv")) == [1, 3]
    evaluate_games.main([*common, "--games", "6", "--shard", "1/2", "--out", str(tmp_path / "b.csv")])   # resumed
    assert sorted(evaluate_games.read_games(tmp_path / "b.csv")) == [1, 3, 5]

    stats = evaluate_games.summarize([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert stats["games"] == 6 and stats["mean_score"] == whole["scores"].mean()
    evaluate_games.main(["--summary", str(tmp_path / "a.csv"), str(tmp_path / "b.csv")])
    assert "6 games" in capsys.readouterr().out

    with pytest.raises(SystemExit):                              # other settings do not mix into a file
        evaluate_games.main([*common[:2], "--depth", "2", "--seed", "11", "--games", "6", "--out", str(tmp_path / "a.csv")])


def test_evaluate_games_heuristic_and_block_flags(tmp_path):
    """--heuristic, --heuristic-prune, --heuristic-depth and --block-dir play and are part of the settings
    (in a process of their own: block tables load once per process)."""
    import os
    import subprocess

    import evaluate_games
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    script = [sys.executable, str(root / "examples" / "evaluate_games.py")]
    usage = subprocess.run([*script, "--help"], capture_output=True, text=True, env=env, check=True).stdout
    for flag in ("--heuristic {off,turn,own,sticky}", "--heuristic-prune", "--heuristic-depth", "--block-dir"):
        assert flag in usage
    subprocess.run([sys.executable, str(root / "examples" / "build_endgame.py"), "--block", "b6", "--anchors", "4,5",
                    "--threads", "2", "--out", str(tmp_path / "b6")], check=True, capture_output=True, env=env)
    n = nt.NTupleNet(patterns=[[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5]], tc=False)
    n.train(200, threads=1, seed=1, alpha_plain=0.1)
    n.save(tmp_path / "w.bin", weights_only=True)
    n.close()
    common = [*script, "--weights", str(tmp_path / "w.bin"), "--games", "2", "--depth", "1", "--threads", "2",
              "--out", str(tmp_path / "e.csv")]
    flags = ["--heuristic", "sticky", "--heuristic-prune", "--heuristic-depth", "2", "--block-dir", str(tmp_path / "b6")]
    r = subprocess.run([*common, *flags], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert "2 games" in r.stdout and "block tier:" in r.stdout and "block tier: 0 moves" not in r.stdout
    s = json.loads((tmp_path / "e.json").read_text())
    assert (s["heuristic"], s["heuristic_prune"], s["heuristic_depth"]) == ("sticky", True, 2)
    assert s["block_tables"].startswith("b6 4,5 ")
    r = subprocess.run([*common, *flags[:2]], capture_output=True, text=True, env=env)   # other settings, same file
    assert r.returncode != 0 and "other settings" in r.stderr
    r = subprocess.run([*common[:-1], str(tmp_path / "f.csv"), "--heuristic-prune"], capture_output=True, text=True,
                       env=env)
    assert r.returncode != 0 and "need --heuristic" in r.stderr
    scores = {}                                   # tables from 32768 + 16384 on: this small network's games unchanged
    for name, extra in (("plain", []), ("late", ["--block-dir", str(tmp_path / "b6"), "--block-from", "49152"])):
        r = subprocess.run([*common[:-1], str(tmp_path / f"{name}.csv"), *extra], capture_output=True, text=True,
                           env=env)
        assert r.returncode == 0, r.stderr
        scores[name] = [g["score"] for _, g in sorted(evaluate_games.read_games(tmp_path / f"{name}.csv").items())]
    assert "block tier: 0 moves" in r.stdout and scores["late"] == scores["plain"]
    assert json.loads((tmp_path / "late.json").read_text())["block_from"] == 49152
    r = subprocess.run([*common[:-1], str(tmp_path / "step.csv"), *flags, "--block-step", "0.001"], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stderr
    s = json.loads((tmp_path / "step.json").read_text())
    assert s["block_step"] == 0.001 and "--block-step" in evaluate_games.args_from_settings(s)
    assert "--block-step" not in evaluate_games.args_from_settings(json.loads((tmp_path / "e.json").read_text()))
    r = subprocess.run([*common[:-1], str(tmp_path / "g.csv"), "--block-step", "0.001"], capture_output=True,
                       text=True, env=env)
    assert r.returncode != 0 and "need --block-dir" in r.stderr


def test_evaluate_games_heuristic_cutoff_and_schedule_flags(tmp_path):
    """--heuristic-cutoff and --heuristic-schedule are set on the network, recorded in the
    settings (absent when off, so older files still match) and given back by args_from_settings."""
    import evaluate_games

    n = nt.NTupleNet(patterns=[[0, 1, 2, 3], [4, 5, 6, 7]], tc=False)
    n.train(games=200, threads=1, seed=1, alpha_plain=0.1)
    n.save(tmp_path / "w.bin", weights_only=True)
    n.close()
    common = ["--weights", str(tmp_path / "w.bin"), "--depth", "1", "--seed", "5", "--threads", "2", "--games", "2"]
    evaluate_games.main([*common, "--heuristic", "sticky", "--out", str(tmp_path / "a.csv")])
    s = json.loads((tmp_path / "a.json").read_text())
    assert (s["heuristic_cutoff"], s["heuristic_schedule"]) == (None, None)
    flags = ["--heuristic", "sticky", "--heuristic-cutoff", "0.0078125", "--heuristic-schedule", "49152:3,65536:4"]
    evaluate_games.main([*common, *flags, "--out", str(tmp_path / "b.csv")])
    s = json.loads((tmp_path / "b.json").read_text())
    assert (s["heuristic_cutoff"], s["heuristic_schedule"]) == (0.0078125, "49152:3,65536:4")
    assert "heuristic_canon" not in s
    argv = evaluate_games.args_from_settings(s)
    for f in flags[2:]:
        assert f in argv
    p = evaluate_games.argparse.ArgumentParser()
    evaluate_games.add_play_args(p)
    a = p.parse_args(argv)
    net = evaluate_games.load_net(a, Path(a.weights), evaluate_games.check_args(p, a))
    assert net.heuristic_cutoff == 0.0078125
    assert net.heuristic_schedule == [(49152, 3, None), (65536, 4, None)]
    net.close()
    for bad in (["--heuristic-schedule", "49152"], ["--heuristic-cutoff", "0.01"]):
        with pytest.raises(SystemExit):           # a bad schedule; a heuristic option without --heuristic
            evaluate_games.main([*common, *(["--heuristic", "own"] if bad[0].endswith("schedule") else []), *bad,
                                 "--out", str(tmp_path / "c.csv")])


def test_average_weights_is_the_mean_of_the_files(tmp_path):
    import average_weights

    pats = [[0, 1, 2, 3], [4, 5, 6]]
    boards = [nt.spawn(nt.spawn(0, s), s + 1) for s in range(6)]
    values = []
    for i, v in enumerate((100.0, 400.0, 1000.0)):
        n = nt.NTupleNet(patterns=pats, tc=False, v_init=v)
        n.train(games=30, threads=1, seed=i, alpha_plain=0.1)
        n.save(tmp_path / f"w{i}.bin", weights_only=True)
        values.append([n.value(b) for b in boards])
        if i == 0:
            n.save(tmp_path / "state.bin")
            nt.NTupleNet(patterns=[[0, 1, 2, 3]], tc=False).save(tmp_path / "other.bin", weights_only=True)
        n.close()
    files = [str(tmp_path / f"w{i}.bin") for i in range(3)]
    average_weights.main(["--weights", *files, "--out", str(tmp_path / "avg" / "weights.bin")])
    avg = nt.NTupleNet.load(tmp_path / "avg" / "weights.bin")
    assert avg.patterns == pats and avg.tc is False
    assert [avg.value(b) for b in boards] == pytest.approx(np.mean(values, axis=0), rel=1e-5)
    avg.close()
    with pytest.raises(SystemExit):                              # a different shape
        average_weights.main(["--weights", files[0], str(tmp_path / "other.bin"), "--out", str(tmp_path / "x.bin")])
    n = nt.NTupleNet(patterns=pats)                              # learning state is not something to average
    n.save(tmp_path / "tc.bin")
    n.close()
    with pytest.raises(SystemExit):
        average_weights.main(["--weights", str(tmp_path / "tc.bin"), files[0], "--out", str(tmp_path / "x.bin")])


def _small_weights(path):
    """A small network's weights at `path`; returns the scores of games 0-5 of seed 11 at depth 0."""
    n = nt.NTupleNet(patterns=[[0, 1, 2, 3], [4, 5, 6, 7]], tc=False)
    n.train(games=300, threads=2, seed=1, alpha_plain=0.1)
    n.save(path, weights_only=True)
    scores = n.play(games=6, depth=0, threads=2, seed=11)["scores"]
    n.close()
    return [int(x) for x in scores]


def _games_in(path):
    with open(path, newline="") as f:
        return sorted(int(r["game"]) for r in csv.DictReader(f))


def test_trace_min_score_keeps_the_high_games_and_verify_game_replays_them(tmp_path, capsys):
    import evaluate_games
    import verify_game

    scores = _small_weights(tmp_path / "w.bin")
    S = sorted(scores)[3]
    high = {g for g, s in enumerate(scores) if s >= S}
    assert 0 < len(high) < 6
    out, td = tmp_path / "e.csv", tmp_path / "traces"
    common = ["--weights", str(tmp_path / "w.bin"), "--depth", "0", "--seed", "11", "--threads", "2", "--games", "6",
              "--out", str(out), "--trace-dir", str(td)]
    evaluate_games.main([*common, "--trace-min-score", str(S), "--report-min-score", str(S)])
    assert {int(p.stem.split("_")[1]) for p in td.glob("game_*.npz")} == high
    assert not list(td.glob("*.part"))
    printed = capsys.readouterr().out
    assert all(f"game {g}: score {scores[g]}," in printed for g in high)
    assert not any(f"game {g}: score" in printed for g in set(range(6)) - high)
    assert json.loads(out.with_suffix(".json").read_text())["trace_min_score"] == S
    rows = evaluate_games.read_games(out)
    assert [int(rows[g]["score"]) for g in range(6)] == scores     # traced play is the same play

    settings = str(out.with_suffix(".json"))
    g = min(high)
    t = np.load(td / f"game_{g}.npz")
    assert (int(t["score"]), int(t["game"]), int(t["seed"])) == (scores[g], g, 11)
    assert evaluate_games.check_rules(t["boards"], t["dirs"], int(t["score"])) is None
    assert verify_game.main([settings, str(g)]) == 0
    assert capsys.readouterr().out.startswith("OK ")
    mid = len(t["boards"]) // 2
    for name, (key, index, tamper) in {"board": ("boards", (mid, 0, 0), lambda v: v ^ 1),
                                       "move": ("dirs", 3, lambda v: (v + 1) % 4),
                                       "score": ("score", (), lambda v: v + 4)}.items():
        d = {k: t[k].copy() for k in t.files}
        d[key][index] = tamper(d[key][index])
        np.savez_compressed(tmp_path / f"{name}.npz", **d)
        assert verify_game.main([settings, str(g), "--trace", str(tmp_path / f"{name}.npz")]) == 1, name
        assert capsys.readouterr().out.startswith("FAIL "), name

    with pytest.raises(SystemExit):                              # the traces a file promises do not change
        evaluate_games.main([*common, "--trace-min-score", str(S + 1)])
    with pytest.raises(SystemExit):                              # --trace-min-score needs --trace-dir
        evaluate_games.main([*common[:-2], "--trace-min-score", str(S)])


def test_record_hunt_resumes_writes_records_and_notifies(tmp_path, capsys):
    import itertools

    import record_hunt
    import verify_game

    scores = _small_weights(tmp_path / "w.bin")
    assert list(record_hunt.game_order({0, 1, 3}, 6)) == [2, 4, 5]   # an interrupted run's gaps first
    assert list(itertools.islice(record_hunt.game_order({0, 1}, 0), 3)) == [2, 3, 4]
    R = sorted(scores[:5])[2]                                    # a low "record" that some of the games beat
    records = {g for g in range(5) if scores[g] >= R}
    notify = tmp_path / "notify.sh"
    notify.write_text('#!/bin/sh\necho "$1|$2" >> "$(dirname "$0")/notified.txt"\n')
    notify.chmod(0o755)
    out = tmp_path / "hunt" / "h.csv"
    common = ["--weights", str(tmp_path / "w.bin"), "--depth", "0", "--seed", "11", "--threads", "2", "--out", str(out),
              "--record-score", str(R), "--trace-min-score", str(R), "--notify-cmd", str(notify), "--summary-every", "2"]
    assert record_hunt.main([*common, "--games", "3"]) == 0
    assert _games_in(out) == [0, 1, 2]
    capsys.readouterr()
    assert record_hunt.main([*common, "--games", "5"]) == 0      # started again: from game 3 on
    printed = capsys.readouterr().out
    assert "playing from game 3" in printed and "games/hour" in printed
    assert _games_in(out) == [0, 1, 2, 3, 4]

    found = {int(p.stem.split("game")[1]) for p in out.parent.glob("RECORD_seed11_game*.json")}
    assert found == records
    g = min(records)
    record = out.parent / f"RECORD_seed11_game{g}.json"
    doc = json.loads(record.read_text())
    assert (doc["game"], doc["seed"], doc["score"], doc["replay_check"]) == (g, 11, scores[g], "OK")
    assert doc["settings"]["seed"] == 11 and doc["settings"]["trace_min_score"] == R and doc["engine_md5"]
    assert doc["trace_sha256"] == record_hunt.file_hash(Path(doc["trace"]))
    lines = (tmp_path / "notified.txt").read_text().splitlines()
    assert sum(x.startswith("RECORD? game") and x.endswith("|2048 RECORD") for x in lines) == len(records)
    assert sum("replay check OK" in x for x in lines) == len(records)
    assert verify_game.main([str(record)]) == 0

    with pytest.raises(SystemExit):                              # a record must keep its moves
        record_hunt.main([*common, "--games", "5", "--trace-min-score", str(R + 1)])


def _same_as_play_trace(net, ids, depth, cutoff=0.0, threads=2, seed=11):
    """play_games of `ids` against play_trace of each game on its own (a fresh search context per game)."""
    r = net.play_games(ids, depth=depth, cutoff=cutoff, threads=threads, seed=seed)
    assert len(r["scores"]) == len(ids) and (r["seconds"] >= 0).all()
    for i, g in enumerate(ids):
        s = net.play_trace(g, depth=depth, cutoff=cutoff, seed=seed)
        assert (s["score"], s["max_tile"], s["moves"]) == \
            (int(r["scores"][i]), int(r["max_tiles"][i]), int(r["moves"][i])), (g, depth, cutoff, threads)
    return r


def test_play_games_plays_any_game_numbers_exactly_as_play_trace(tmp_path):
    """Batched play (one search context a thread, its table kept from game to game) is the same games, bit for
    bit, as play_trace and play: in any order, on any threads, with a cutoff (table cleared per game) and with
    the sticky heuristic (its orientation chosen afresh per game)."""
    _small_weights(tmp_path / "w.bin")
    net = nt.NTupleNet.load(tmp_path / "w.bin", keep_tc=False)
    ids = [9, 0, 4, 2, 7, 13, 1]
    for depth in (0, 1, 2):
        for threads in (1, 2):
            r = _same_as_play_trace(net, ids, depth, threads=threads)
        for i, g in enumerate(ids):                      # and play, game by game
            assert int(net.play(1, depth=depth, threads=1, seed=11, first=g)["scores"][0]) == int(r["scores"][i])
    _same_as_play_trace(net, ids[:4], 2, cutoff=0.002, threads=1)
    assert net.play_games([], depth=0)["scores"].shape == (0,)
    net.close()

    sticky = nt.NTupleNet(patterns=[[0, 1, 2, 3], [4, 5, 6, 7]], tc=False)   # the heuristic alone, from early on
    sticky.heuristic_orientation, sticky.heuristic_late, sticky.heuristic_from = "sticky", True, 64
    r = _same_as_play_trace(sticky, [3, 0, 5, 1], 1, threads=1)
    sticky.heuristic_orientation = "turn"                # (sticky plays these games differently)
    assert sticky.play_games([3, 0, 5, 1], depth=1)["moves"].tolist() != r["moves"].tolist()
    # the heuristic's own cutoff and depth tiers with the game's cutoff 0: the table is kept from game to game,
    # and its values (tagged by cutoff, stored with their probability) change no move
    sticky.heuristic_orientation, sticky.heuristic_cutoff = "sticky", 0.01
    sticky.heuristic_schedule = "256:1,1024:2:0.02"
    _same_as_play_trace(sticky, [3, 0, 5, 1, 2], 1, threads=2)
    sticky.close()


def test_play_games_with_block_tables_and_sticky_heuristic_is_play_trace(tmp_path):
    """The same with block-tier tables and the sticky heuristic (in a process of its own: tables load once)."""
    import os
    import subprocess

    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    subprocess.run([sys.executable, str(root / "examples" / "build_endgame.py"), "--block", "b6", "--anchors", "4,5",
                    "--threads", "2", "--out", str(tmp_path / "b6")], check=True, capture_output=True, env=env)
    _small_weights(tmp_path / "w.bin")
    script = f"""
from game2048 import ntuple as nt
net = nt.NTupleNet.load({str(tmp_path / "w.bin")!r}, keep_tc=False)
nt.load_block_tables({str(tmp_path / "b6")!r})
net.block_tier = True
net.heuristic_orientation, net.heuristic_late, net.heuristic_from = "sticky", True, 2048
ids = [5, 0, 3, 8, 1, 6]
r = net.play_games(ids, depth=1, threads=2, seed=11)
for i, g in enumerate(ids):
    s = net.play_trace(g, depth=1, seed=11)
    assert (s["score"], s["max_tile"], s["moves"]) == (r["scores"][i], r["max_tiles"][i], r["moves"][i]), g
assert nt.block_tier_moves() > 0
print("same", r["scores"].tolist())
"""
    p = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    assert p.stdout.startswith("same")


def test_record_hunt_batches_are_evaluate_games_games_and_trace_only_the_high_ones(tmp_path, capsys, monkeypatch):
    import evaluate_games
    import record_hunt
    import verify_game

    _small_weights(tmp_path / "w.bin")
    play = ["--weights", str(tmp_path / "w.bin"), "--depth", "1", "--seed", "11", "--threads", "2", "--games", "9"]
    evaluate_games.main([*play, "--out", str(tmp_path / "e.csv"), "--trace-dir", str(tmp_path / "et")])  # every game traced
    old = {g: (int(r["score"]), int(r["max_tile"]), int(r["moves"]))
           for g, r in evaluate_games.read_games(tmp_path / "e.csv").items()}
    T = sorted(s for s, _, _ in old.values())[6]
    high = {g for g, (s, _, _) in old.items() if s >= T}
    traced = []
    real = nt.NTupleNet.play_trace
    monkeypatch.setattr(nt.NTupleNet, "play_trace", lambda self, g, *a, **k: traced.append(g) or real(self, g, *a, **k))
    out = tmp_path / "hunt" / "h.csv"
    capsys.readouterr()
    assert record_hunt.main([*play, "--out", str(out), "--batch-size", "2", "--trace-min-score", str(T),
                             "--record-score", str(T), "--report-min-score", str(T), "--summary-every", "4"]) == 0
    printed = capsys.readouterr().out
    rows = evaluate_games.read_games(out)
    assert {g: (int(r["score"]), int(r["max_tile"]), int(r["moves"])) for g, r in rows.items()} == old
    # only the games kept were played again: once for the trace, once for the record's replay check
    assert sorted(traced) == sorted(2 * list(high))
    assert {int(p.stem.split("_")[1]) for p in (tmp_path / "hunt" / "h_traces").glob("game_*.npz")} == high
    assert {int(p.stem.split("game")[1]) for p in out.parent.glob("RECORD_seed11_game*.json")} == high
    for g in high:
        doc = json.loads((out.parent / f"RECORD_seed11_game{g}.json").read_text())
        assert doc["replay_check"] == "OK" and doc["score"] == old[g][0]
        assert verify_game.main([str(out.parent / f"RECORD_seed11_game{g}.json")]) == 0
        assert f"game {g}: score {old[g][0]:,}" in printed
    assert "TRACE REFUSED" not in printed and printed.count("games/hour") >= 3   # every 4 games, and at the end
    stats = evaluate_games.summarize([out])
    assert stats["games"] == 9 and stats["max_score"] == max(s for s, _, _ in old.values())


def test_record_hunt_fills_the_holes_an_interrupted_run_left_once(tmp_path, capsys):
    import evaluate_games
    import record_hunt

    _small_weights(tmp_path / "w.bin")
    out = tmp_path / "h.csv"
    common = ["--weights", str(tmp_path / "w.bin"), "--depth", "0", "--seed", "11", "--threads", "2",
              "--out", str(out), "--batch-size", "3"]
    assert record_hunt.main([*common, "--games", "8"]) == 0
    full = evaluate_games.read_games(out)
    with open(out, newline="") as f:                            # as if killed with only games 0, 2 and 5 written
        lines = f.read().splitlines()
    out.write_text("\n".join([lines[0]] + [x for x in lines[1:] if int(x.split(",")[0]) in (0, 2, 5)]) + "\n")
    capsys.readouterr()
    assert record_hunt.main([*common, "--games", "10"]) == 0
    assert "3 games done, 3 unfinished below the last" in capsys.readouterr().out
    assert _games_in(out) == list(range(10))                    # each once, no duplicates
    again = evaluate_games.read_games(out)
    for g in range(8):
        assert (again[g]["score"], again[g]["max_tile"], again[g]["moves"]) == \
            (full[g]["score"], full[g]["max_tile"], full[g]["moves"])
