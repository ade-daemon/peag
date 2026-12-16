"""
Ask PEAG's tiers the sampled cases, to see which level each model really answers at.

Run it on a machine with PEAG, then grade the answers by hand (see README.md):

    python3 tests/levels/measure.py --key "$(peag key)" --tiers tiny,fast,smart --out answers/

Each tier answers every case in sample.json in turn. With --one-at-a-time the other
tiers' models are stopped first, so a small machine has the memory for each. Answers
are saved after every one, so a run that stops can be started again.
"""
import argparse
import json
import os
import pathlib
import subprocess
import time
import urllib.request

HERE = pathlib.Path(__file__).parent


def ask(gateway, key, tier, messages, max_tokens):
    body = json.dumps({"model": tier, "messages": messages, "max_tokens": max_tokens, "temperature": 0}).encode()
    request = urllib.request.Request(f"{gateway}/v1/chat/completions", body,
                                     {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(request, timeout=1200))["choices"][0]
    return reply["message"]["content"], reply.get("finish_reason")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gateway", default="http://localhost:30800")
    parser.add_argument("--key", required=True, help="a PEAG API key: peag key")
    parser.add_argument("--tiers", required=True, help="comma separated, e.g. tiny,fast,smart")
    parser.add_argument("--out", default="answers", help="a folder for <tier>.json")
    parser.add_argument("--max-tokens", type=int, default=600)
    parser.add_argument("--one-at-a-time", action="store_true", help="stop the other tiers' models first")
    parser.add_argument("--namespace", default="ai")
    args = parser.parse_args()

    cases = json.loads((HERE / "sample.json").read_text())
    tiers = args.tiers.split(",")
    os.makedirs(args.out, exist_ok=True)
    for tier in tiers:
        path = pathlib.Path(args.out) / f"{tier}.json"
        done = json.loads(path.read_text()) if path.exists() else {}
        if args.one_at_a_time:
            for other in set(tiers) - {tier}:
                subprocess.run(["kubectl", "-n", args.namespace, "delete", "deployment", f"peag-{other}",
                                "--ignore-not-found", "--wait=true"], capture_output=True)
        for case in cases:
            if case["id"] in done:
                continue
            start = time.time()
            for attempt in range(3):
                try:
                    answer, finish = ask(args.gateway, args.key, tier, case["messages"], args.max_tokens)
                    break
                except Exception as e:     # a model starting, or stopped to make room: try again
                    answer, finish = f"ERROR {e}", "error"
                    time.sleep(30)
            done[case["id"]] = {"answer": answer, "finish": finish, "seconds": round(time.time() - start, 1)}
            path.write_text(json.dumps(done, indent=1, ensure_ascii=False))
            print(f"{tier} {len(done)}/{len(cases)} {case['id']} {finish} {done[case['id']]['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
