"""Blind two-alternative study: does sound-shaped noise make motion follow *its* track?

Every trial is a pair of silent-identical videos played with the SAME audio, the
clip's own track. They differ only in which track shaped the starting noise:

    generated   the clip's latent actions (read from the real AIST++ test clip),
                same seed; noise shaped by the own track vs by a swapped track
    real        calibration: the real dance with its own track vs with the
                swapped track's audio. If raters cannot pick these, they cannot
                pick the generated ones either.

The swapped track is always another genre and at least 20 BPM away (AIST++
names end in a tempo index, 80 + 10 * i BPM). Left/right order is random and
recorded only in key.json; the page shows "A" and "B".

    python experiments/listening_study.py plan  --out results/study
    python experiments/listening_study.py build --out results/study     # CPU, ~1 min per clip
    python experiments/listening_study.py page  --out results/study
    python experiments/listening_study.py score --out results/study responses/*.json
"""
import argparse, json, os, random, subprocess, sys

import numpy as np

SECONDS = 5.0
MIX = 0.2                      # the share of beat noise that matched real dance
WAV = "data/raw/aist_music/wav/wav"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bpm(track):
    return 80 + 10 * int(track[-1])


def plan(args):
    seqs = json.load(open(os.path.join(ROOT, "data/processed/unified/packed/index.json")))["sequences"]
    aist = [k for k, e in enumerate(seqs) if e["dataset"] == "aistpp"]
    tests = [(aist.index(k), seqs[k]) for k in aist
             if seqs[k]["split"] == "test" and seqs[k]["length"] >= 172]     # three generator windows
    tracks = sorted({e["music"] for _, e in tests})
    rng = random.Random(2026)
    trials = []
    for local, e in tests:
        own = e["music"]
        options = [t for t in tracks if t[1:3] != own[1:3] and abs(bpm(t) - bpm(own)) >= 20]
        swap = rng.choice(options)
        for kind in ("generated", "real"):
            trials.append(dict(sequence=e["name"], index=local, own=own, swap=swap, kind=kind,
                               own_left=rng.random() < 0.5))
    # every generated pair, plus one real calibration pair per track (10)
    real = {}
    for t in trials:
        if t["kind"] == "real":
            real.setdefault(t["own"], t)
    trials = [t for t in trials if t["kind"] == "generated"] + list(real.values())
    rng.shuffle(trials)
    for i, t in enumerate(trials):
        t["id"] = f"t{i:02d}"
    os.makedirs(args.out, exist_ok=True)
    json.dump(dict(seconds=SECONDS, beat_mix=MIX, trials=trials), open(f"{args.out}/key.json", "w"), indent=1)
    print(f"{len(trials)} trials ({sum(t['kind'] == 'generated' for t in trials)} generated, "
          f"{sum(t['kind'] == 'real' for t in trials)} real) -> {args.out}/key.json")


def run(cmd):
    print("  $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def build(args):
    key = json.load(open(f"{args.out}/key.json"))
    py, out = sys.executable, os.path.abspath(args.out)
    os.makedirs(f"{out}/clips", exist_ok=True)
    os.makedirs(f"{out}/videos", exist_ok=True)
    for t in key["trials"]:
        silent = {}
        for side in ("own", "swap"):
            v = f"{out}/clips/{t['id']}_{side}.mp4"
            if t["kind"] == "generated":
                npz = f"{out}/clips/{t['id']}_{side}.npz"
                if not os.path.exists(npz):
                    run([py, "-I", "src/generate.py", "--reference", f"aistpp:{t['index']}", "--seconds",
                         str(SECONDS), "--music", f"aistpp:{t[side]}", "--beat-mix", str(MIX),
                         "--seed", "0", "--out", npz])
                render = [npz]
            else:
                render = ["--real", f"aistpp:{t['index']}:0"]
            if not os.path.exists(v) and (t["kind"] == "generated" or side == "own"):
                run([py, "-I", "src/render.py", *render, "--labels", " ", "--seconds", str(SECONDS),
                     "--fps", "30", "--out", v])
            silent[side] = v if t["kind"] == "generated" else f"{out}/clips/{t['id']}_own.mp4"
        # both videos carry the OWN track's audio, so only the motion differs
        audio = f"{ROOT}/{WAV}/{t['own']}.wav"
        for side, label in ((("own", "A"), ("swap", "B")) if t["own_left"] else (("swap", "A"), ("own", "B"))):
            final = f"{out}/videos/{t['id']}_{label}.mp4"
            if t["kind"] == "real" and side == "swap":       # real motion, the other track's audio
                track = f"{ROOT}/{WAV}/{t['swap']}.wav"
            else:
                track = audio
            if not os.path.exists(final):
                run(["ffmpeg", "-loglevel", "error", "-y", "-i", silent[side], "-i", track, "-map", "0:v",
                     "-map", "1:a", "-t", str(SECONDS), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                     "-c:a", "aac", "-shortest", final])


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Dance and music study</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#222}
.trial{border-top:1px solid #ccc;padding:1.2rem 0}.pair{display:flex;gap:1rem}.pair div{flex:1}
video{width:100%;background:#f4f4f4}label{margin-right:1.5rem}button{font-size:1rem;padding:.5rem 1rem}
</style></head><body>
<h1>Which dancer moves with the music?</h1>
<p>Each question shows two short clips, A and B. Play both with sound on. Pick the one whose movement
fits the music better, for example by bouncing, stepping or accenting on the beat. If you cannot tell,
pick your best guess. There are no right answers you can look up, and it takes about 15 minutes.</p>
<p><label>Your initials or an ID: <input id="who"></label></p>
%TRIALS%
<p><button onclick="save()">Download my answers</button> and send the file back.</p>
<script>
function save(){
  const out={who:document.getElementById('who').value,answers:{}};
  document.querySelectorAll('.trial').forEach(t=>{
    const c=t.querySelector('input[type=radio]:checked');
    out.answers[t.id]=c?c.value:null;});
  const missing=Object.values(out.answers).filter(v=>v===null).length;
  if(missing&&!confirm(missing+' questions unanswered. Download anyway?'))return;
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,1)],{type:'application/json'}));
  a.download='answers_'+(out.who||'anon')+'.json';a.click();}
</script></body></html>
"""


def page(args):
    key = json.load(open(f"{args.out}/key.json"))
    blocks = []
    for n, t in enumerate(key["trials"], 1):
        blocks.append(
            f'<div class="trial" id="{t["id"]}"><h3>Question {n}</h3><div class="pair">'
            f'<div><video controls preload="none" src="videos/{t["id"]}_A.mp4"></video><p>A</p></div>'
            f'<div><video controls preload="none" src="videos/{t["id"]}_B.mp4"></video><p>B</p></div></div>'
            f'<label><input type="radio" name="{t["id"]}" value="A"> A fits the music better</label>'
            f'<label><input type="radio" name="{t["id"]}" value="B"> B fits the music better</label></div>')
    open(f"{args.out}/index.html", "w").write(PAGE.replace("%TRIALS%", "\n".join(blocks)))
    print(f"wrote {args.out}/index.html ({len(blocks)} questions)")


def score(args):
    from scipy.stats import binomtest
    key = {t["id"]: t for t in json.load(open(f"{args.out}/key.json"))["trials"]}
    hits = {"generated": [], "real": []}
    for path in args.responses:
        r = json.load(open(path))
        for tid, choice in r["answers"].items():
            if choice is None:
                continue
            t = key[tid]
            hits[t["kind"]].append(choice == ("A" if t["own_left"] else "B"))
    for kind, h in hits.items():
        if h:
            k, n = int(np.sum(h)), len(h)
            ci = binomtest(k, n).proportion_ci()
            print(f"{kind:10s} own track picked {k}/{n} = {k / n:.2f} [95% CI {ci.low:.2f}, {ci.high:.2f}], "
                  f"p = {binomtest(k, n, 0.5).pvalue:.3g} against chance (0.5). Raters: {len(args.responses)}")
    print("Responses are not independent across one rater's trials; with several raters, "
          "a mixed model or a per-rater bootstrap is the safer interval.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("step", choices=("plan", "build", "page", "score"))
    p.add_argument("--out", default="results/study")
    p.add_argument("responses", nargs="*")
    a = p.parse_args()
    {"plan": plan, "build": build, "page": page, "score": score}[a.step](a)
