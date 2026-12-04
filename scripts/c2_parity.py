#!/usr/bin/env python3
# C2 gate checker: patched strata-q36 (qwen3moe family) vs the llama.cpp oracle.
# Prompt tokenization comes from the C0 driver (already proven token-identical to llama):
# its --tokens-out blob supplies the prompt ids, fed to strata-q36 --tokens.
# Reports: greedy id parity over n steps + mean/per-step full-vocab KLD(ref || engine).
# Usage ON the ROCm box: python3 c2_parity.py --prompt-file P [--n 32] [--ctx 4096]
import argparse, json, math, os, signal, struct, subprocess, sys, time
import urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--n", type=int, default=32)
ap.add_argument("--ctx", type=int, default=4096)
ap.add_argument("--driver", default="WORKDIR/qwen3moe-ggml")
ap.add_argument("--engine", default="WORKDIR/strata-engine/build/hip/strata-q36")
ap.add_argument("--gguf", default="MODELDIR/qwen3-30b-a3b-IQ4_XS.gguf")
ap.add_argument("--bin", default="LLAMA_CPP_BUILD/bin/llama-server")
ap.add_argument("--vocab", type=int, default=151936)
a = ap.parse_args()
text = open(a.prompt_file).read()
PORT = 18085

# 1. prompt ids via the C0 driver (tokenizer already proven identical to llama's)
subprocess.run([a.driver, "--model", a.gguf, "--prompt-text", text, "--n-predict", "1",
                "--tokens-out", "/tmp/strata-q3m/c2p-ids.bin"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
blob = open("/tmp/strata-q3m/c2p-ids.bin", "rb").read()
plen = struct.unpack("<I", blob[:4])[0]
pids = struct.unpack(f"<{plen}I", blob[4:4 + 4 * plen])
print(f"[ids]  prompt {plen} tokens")

# 2. engine: greedy continuation + full-vocab logits per step
env = dict(os.environ)
out = subprocess.run([a.engine, "--model", a.gguf, "--tokens", ",".join(map(str, pids)),
                      "--n", str(a.n), "--ctx", str(a.ctx),
                      "--dump-full-logits", "/tmp/strata-q3m/c2p-eng.f32"],
                     capture_output=True, text=True, env=env, timeout=7200)
sys.stderr.write(out.stderr)
if out.returncode != 0:
    sys.exit(f"engine exited {out.returncode}")
line = [l for l in out.stdout.splitlines() if l.startswith("gen:")]
if not line:
    sys.exit("engine printed no gen: line\n" + out.stdout)
eng_ids = [int(x) for x in line[0][4:].split()]
print(f"[eng]  {len(eng_ids)} tok")

# 3. oracle: llama-server, temp 0, full-vocab logprobs (identical to the C0 gate)
srv = subprocess.Popen([a.bin, "-m", a.gguf, "--port", str(PORT), "-ngl", "99",
                        "-c", str(a.ctx), "--flash-attn", "on", "-ctk", "f16", "-ctv", "f16", "-np", "1"],
                       stdout=open("/tmp/strata-q3m/c2p-ref-server.log", "w"), stderr=subprocess.STDOUT,
                       preexec_fn=os.setsid)
try:
    ready = False
    for _ in range(180):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if json.load(r).get("status") == "ok":
                    ready = True; break
        except Exception:
            pass
        time.sleep(2)
    if not ready:
        sys.exit("server never became ready")
    req = json.dumps({"prompt": text, "temperature": 0.0, "n_predict": a.n,
                      "cache_prompt": False, "logprobs": True,
                      "n_probs": a.vocab, "seed": 42}).encode()
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/completion", req, timeout=3600) as r:
        ref = json.load(r)
finally:
    os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
    srv.wait()

ref_ids = [d["id"] for d in ref["completion_probabilities"]]
full = [d["top_logprobs"] for d in ref["completion_probabilities"]]
print(f"[ref]  {len(ref_ids)} tok, per-step vocab lists: {len(full[0])}")
json.dump({"ids": ref_ids, "full": full}, open("/tmp/strata-q3m/c2p-ref.json", "w"))

# 4. compare
m = min(len(ref_ids), len(eng_ids))
div = next((i for i in range(m) if ref_ids[i] != eng_ids[i]), None)
print(f"[cmp]  greedy {'MATCH ' + str(m) + '/' + str(a.n) if div is None else 'DIVERGES at step ' + str(div) + ' (ref ' + str(ref_ids[div]) + ' vs eng ' + str(eng_ids[div]) + ')'}")
for i in range(m if div is None else div + 1):
    print(f"  {i:3d}  ref {ref_ids[i]:7d}   eng {eng_ids[i]:7d}")

# KLD(ref || eng): ref full distribution (logprobs) vs engine's dumped f32 logits row per step.
# Rows up to and including the divergence step share the same context on both sides (inputs 0..div-1 agree), so their
# KLD is the numerical difference; later rows compare different contexts (noise, reported separately).
V = a.vocab
data = open("/tmp/strata-q3m/c2p-eng.f32", "rb").read()
assert len(data) == 4 * V * len(eng_ids), f"logits file {len(data)} bytes, expected {4 * V * len(eng_ids)}"
import array
kl = []
for i in range(m):
    row = array.array("f")
    row.frombytes(bytes(data[4 * V * i: 4 * V * (i + 1)]))
    mx = max(row)
    lse = mx + math.log(sum(math.exp(x - mx) for x in row))
    s = 0.0
    for d in full[i]:
        lp = d["logprob"]
        if lp == float("-inf"):
            continue
        q = math.exp(row[d["id"]] - lse)
        if q > 0.0:
            s += math.exp(lp) * (lp - math.log(q))
    kl.append(s)
vk = m if div is None else div + 1
print(f"[kld]  valid-context steps 0..{vk - 1}: mean {sum(kl[:vk])/vk:.6f}  max {max(kl[:vk]):.6f}  (gate: mean <= 0.01)")
print("[kld]  per-step: " + " ".join(f"{x:.4f}" for x in kl))
if div is not None:
    # near-tie check at the divergence step: ref's logprob of its pick vs of the engine's pick, and engine's logits of both
    row = array.array("f"); row.frombytes(bytes(data[4 * V * div: 4 * V * (div + 1)]))
    rl = {d["id"]: d["logprob"] for d in full[div]}
    rp, ep = ref_ids[div], eng_ids[div]
    print(f"[tie]  step {div}: ref lp({rp})={rl.get(rp, float('nan')):.6f} lp({ep})={rl.get(ep, float('nan')):.6f} "
          f"margin {rl.get(rp, 0) - rl.get(ep, 0):.6f}   eng lg({rp})={row[rp]:.4f} lg({ep})={row[ep]:.4f} "
          f"margin {row[rp] - row[ep]:.4f}")
