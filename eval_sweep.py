import glob, subprocess, statistics as stats

MODELS = sorted(glob.glob("checkpoints/20251029-231850/dqn_treechop_ep*.pt"))
EPS = [0.00, 0.05, 0.10, 0.20]

def run(model, eps):
    out = subprocess.run(
        ["python3", "eval_agent.py", "--model", model, "--episodes", "8", "--epsilon", str(eps)],
        capture_output=True, text=True
    ).stdout
    lines = [ln for ln in out.splitlines() if ln.startswith("[eval] ep ")]
    rets = []
    for ln in lines:
        # format: [eval] ep X: return=Y length=Z
        y = float(ln.split("return=")[1].split()[0])
        rets.append(y)
    avg = stats.mean(rets) if rets else 0.0
    print(f"{model} | eps={eps:.2f} | avg={avg:.3f}")
    return avg

scores = []
for m in MODELS:
    for e in EPS:
        scores.append((run(m, e), m, e))
scores.sort(reverse=True)
print("\nTOP RESULTS:")
for s,m,e in scores[:5]:
    print(f"{s:.3f}  {m}  eps={e:.2f}")