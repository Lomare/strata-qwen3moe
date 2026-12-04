#!/usr/bin/env python3
# Prefix-progressive comparison: per-position full-vocab logits of the driver
# (--dump-prefix) vs llama-server (n_predict=1 on each prompt prefix).
# Finds the FIRST position where the forward diverges (and whether the prompt
# ids themselves ever diverge from the server-side tokenization implicitly).
import argparse, json, math, os, signal, struct, subprocess, sys, time, urllib.request
import array

ap = argparse.ArgumentParser()
ap.add_argument("--prompt-file", required=True)
ap.add_argument("--driver", default="WORKDIR/qwen3moe-ggml")
ap.add_argument("--gguf", default="MODELDIR/qwen3-30b-a3b-IQ4_XS.gguf")
ap.add_argument("--bin", default="LLAMA_CPP_BUILD/bin/llama-server")
ap.add_argument("--vocab", type=int, default=151936)
a = ap.parse_args()
text = open(a.prompt_file).read()
PORT = 18089

# driver first (frees GPU before server loads)
subprocess.run([a.driver, "--model", a.gguf, "--prompt-text", text,
                "--dump-prefix", "9999",
                "--logits-out", "/tmp/strata-q3m/pfx-lg.f32"], check=True)
raw = open("/tmp/strata-q3m/pfx-lg.f32", "rb").read()
V = a.vocab
npos = len(raw) // (V * 4)

# get prompt ids from driver tokens.bin-style dump: rerun tokenize-only quickly
out = subprocess.run([a.driver, "--model", a.gguf, "--prompt-text", text, "--tokenize-only"],
                     capture_output=True, text=True)
ids = [int(x) for x in out.stdout.split()[1:]]
assert len(ids) == npos, f"ids {len(ids)} vs logit rows {npos}"

srv = subprocess.Popen([a.bin, "-m", a.gguf, "--port", str(PORT), "-ngl", "99",
                        "-c", "4096", "--flash-attn", "on", "-ctk", "f16", "-ctv", "f16",
                        "-np", "1"],
                       stdout=open("/tmp/strata-q3m/pfx-srv.log", "w"), stderr=subprocess.STDOUT,
                       preexec_fn=os.setsid)

def softmax(arr):
    m = max(arr); e = [math.exp(x - m) for x in arr]; z = sum(e)
    return [x / z for x in e]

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
        sys.exit("server not ready: " + open("/tmp/strata-q3m/pfx-srv.log").read()[-300:])
    print(f"{'pos':>4} {'ref1':>7} {'drv1':>7} {'KLD':>9} {'p_ref1':>9} {'p_drv1':>9}")
    first_bad = None
    for L in range(1, npos + 1):
        pref = "".join(chr(i) for i in [])  # placeholder unused
        # rebuild prefix text is lossy; instead send token ids directly:
        body = json.dumps({"prompt": ids[:L], "temperature": 0.0, "n_predict": 1,
                           "cache_prompt": False, "logprobs": True,
                           "n_probs": V}).encode()
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/completion", body, timeout=600) as r:
            d = json.load(r)
        top = d["completion_probabilities"][0]["top_logprobs"]
        rids = [p["id"] for p in top]
        rlp = [p["logprob"] for p in top]
        m = max(rlp); e = [math.exp(x - m) for x in rlp]; z = sum(e)
        rp = {t: x / z for t, x in zip(rids, e)}
        drv = array.array("f", raw[(L - 1) * V * 4:L * V * 4])
        dp = softmax(drv)
        d1 = max(range(V), key=lambda k: drv[k])
        kld = sum(rp[t] * (math.log(rp[t]) - math.log(dp[t])) for t in rids if rp[t] > 0 and dp[t] > 0)
        bad = (kld > 0.02) or (rids[0] != d1)
        mark = "" if not bad else ("  <-- DIVERGE" if first_bad is None else "  <-- bad")
        if bad and first_bad is None:
            first_bad = L - 1
        print(f"{L-1:>4} {rids[0]:>7} {d1:>7} {kld:>9.5f} {rp[rids[0]]:>9.5f} {dp[d1]:>9.5f}{mark}")
    print("first bad position:", first_bad)
finally:
    os.killpg(os.getpgid(srv.pid), signal.SIGTERM); srv.wait()
