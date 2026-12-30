"""Run the remaining experiment jobs 4 at a time (same jobs, same prompts, same results file)."""
import json, os, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv
from openai import OpenAI
import experiment as ex

WORKERS = 4
load_dotenv(".env")
client = OpenAI(base_url=ex.BASE_URL, api_key=os.environ["NVIDIA_API_KEY"])
data = {ds: ex.load(ds) for ds in ex.DATASETS}
ex.RESULTS.mkdir(exist_ok=True)
done = {ex.key(json.loads(l)) for l in ex.RAW.open() if l.strip()} if ex.RAW.exists() else set()
todo = [j for j in ex.jobs() if ex.key(j) not in done]
lock = threading.Lock()
print(f"{len(done)} done, running {len(todo)} now with {WORKERS} workers")

def run(j):
    msgs = ex.messages_for(j, data[j["dataset"]])
    text, tokens, model = ex.call(client, msgs)
    rec = dict(j, model=model, draft=None, final=text, tokens=tokens)
    if ex.CONDITIONS[j["condition"]].get("selfcheck"):
        msgs2 = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": ex.SELF_CHECK}]
        text2, tokens2, _ = ex.call(client, msgs2)
        rec.update(draft=text, final=text2, tokens=tokens + tokens2)
    rec["parsed"] = ex.parse(rec["final"])
    with lock:
        with ex.RAW.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec

with ThreadPoolExecutor(WORKERS) as pool:
    futures = [pool.submit(run, j) for j in todo]
    for i, fut in enumerate(as_completed(futures), 1):
        rec = fut.result()
        p = rec["parsed"] or {}
        print(f"[{i}/{len(todo)}] {ex.key(rec)} -> risk={p.get('overall_risk')} "
              f"codes={len(p.get('risky_codes', []))} tokens={rec['tokens']}", flush=True)
