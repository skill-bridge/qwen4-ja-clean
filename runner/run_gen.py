"""vLLM の OpenAI 互換の口へ、ベンチの問題を流して回答を保存する。

サンプリングの条件（設計 5.D）:
- official_think: 公式の思考ありの推奨値（温度 1.0・top_p 0.95・top_k 20・presence 0）
- official_nothink_pp15: 公式の思考なしの推奨値（温度 0.7・top_p 0.8・top_k 20・presence 1.5）
- official_nothink_pp0: 上の presence を 0 にしたもの（presence を高くすると言語の混在が起きることがある、と公式のカードにあるため）
- v3card: akkikiki v3 のモデルカードの条件（温度 0.8・top_p 0.95・思考の強さ low）。
  カードの最大 1,024 トークンは再現しない。途中で切れた回答を完了した回答と同じに数えると、
  長い回答ほど後半の混入が数えられず、手法どうしの比較が崩れるため。
出力の長さは縛らず、サーバ側の文脈長（setup_remote.sh の --max-model-len）だけが上限になる。

途中で止まっても、出力ファイルにある分は飛ばして続きから回す。
使い方:
  python3 run_gen.py --prompts prompts.jsonl --model-label base --config official_think --out out.jsonl [--samples 1] [--categories a,b]
"""
import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

from openai import AsyncOpenAI

CONFIGS = {
    "official_think": dict(temperature=1.0, top_p=0.95, extra_body={"top_k": 20}, presence_penalty=0.0, reasoning_effort="high"),
    "official_nothink_pp15": dict(temperature=0.7, top_p=0.8, extra_body={"top_k": 20}, presence_penalty=1.5, reasoning_effort="none"),
    "official_nothink_pp0": dict(temperature=0.7, top_p=0.8, extra_body={"top_k": 20}, presence_penalty=0.0, reasoning_effort="none"),
    "v3card": dict(temperature=0.8, top_p=0.95, reasoning_effort="low"),
    "greedy_nothink": dict(temperature=0.0, reasoning_effort="none"),
}


def seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def prompt_text(messages) -> str:
    return "\n".join(m["content"] for m in messages if isinstance(m.get("content"), str))


async def one(client, sem, label, served, p, config, k, out_f, lock, stats):
    params = dict(CONFIGS[config])
    extra = dict(params.pop("extra_body", {}))
    effort = params.pop("reasoning_effort", None)
    if effort is not None:
        extra["reasoning_effort"] = effort
        extra["chat_template_kwargs"] = {"reasoning_effort": effort, "enable_thinking": effort != "none"}
    seed = seed_of(p["id"], config, k)
    kwargs = dict(model=served, messages=p["messages"], seed=seed, extra_body=extra, **params)
    if p.get("tools"):
        kwargs["tools"] = p["tools"]
    if p.get("response_format"):
        kwargs["response_format"] = p["response_format"]
    # 精度評価（compact/acc_build.py）の問題は種類ごとに上限を持つ。温度 0 で繰り返しに入った回答が文脈長いっぱいまで伸びないようにする
    if p.get("max_tokens"):
        kwargs["max_tokens"] = p["max_tokens"]
    key = f"{p['id']}|{config}|{k}"
    async with sem:
        t0 = time.time()
        err = None
        for attempt in range(5):
            try:
                r = await client.chat.completions.create(**kwargs)
                break
            except Exception as e:  # 一時的な失敗はやり直す
                err = repr(e)
                await asyncio.sleep(2 * (attempt + 1))
        else:
            async with lock:
                out_f.write(json.dumps({"key": key, "model": label, "error": err}, ensure_ascii=False) + "\n")
                out_f.flush()
            stats["errors"] += 1
            return
        dt = time.time() - t0
    msg = r.choices[0].message
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or ""
    tool_calls = [tc.model_dump() for tc in (msg.tool_calls or [])]
    answer = msg.content or ""
    if tool_calls and not answer:
        answer = "\n".join(tc["function"]["arguments"] for tc in tool_calls)
    row = {
        "key": key,
        "model": label,
        "prompt_id": p["id"],
        "category": p["category"],
        "expect": p["expect"],
        "holdout": p.get("holdout", False),
        "config": config,
        "sample": k,
        "seed": seed,
        "prompt": prompt_text(p["messages"]),
        "answer": answer,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": r.choices[0].finish_reason,
        "usage": r.usage.model_dump() if r.usage else None,
        "latency_s": round(dt, 2),
    }
    stats["tokens"] += r.usage.completion_tokens if r.usage else 0
    stats["done"] += 1
    async with lock:
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--served-model", default="m")
    ap.add_argument("--config", required=True, choices=list(CONFIGS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--categories", default="")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    a = ap.parse_args()

    prompts = [json.loads(l) for l in open(a.prompts, encoding="utf-8") if l.strip()]
    if a.categories:
        cats = set(a.categories.split(","))
        prompts = [p for p in prompts if p["category"] in cats]
    done = set()
    out = Path(a.out)
    if out.exists():
        for l in out.open(encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add(r["key"])
    todo = [(p, k) for p in prompts for k in range(a.samples) if f"{p['id']}|{a.config}|{k}" not in done]
    print(f"{a.model_label} {a.config}: 残り {len(todo)} 件（済み {len(done)} 件）", flush=True)
    client = AsyncOpenAI(base_url=a.base_url, api_key="x", timeout=7200)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    stats = {"tokens": 0, "done": 0, "errors": 0}
    t0 = time.time()

    async def report():
        while True:
            await asyncio.sleep(60)
            el = time.time() - t0
            print(f"{a.model_label} {a.config}: {stats['done']}/{len(todo)} 件、失敗 {stats['errors']} 件、毎秒 {stats['tokens'] / el:.0f} トークン", flush=True)

    rep = asyncio.create_task(report())
    with out.open("a", encoding="utf-8") as f:
        await asyncio.gather(*(one(client, sem, a.model_label, a.served_model, p, a.config, k, f, lock, stats) for p, k in todo))
    rep.cancel()
    el = time.time() - t0
    print(f"{a.model_label} {a.config}: 完了 {stats['done']} 件、失敗 {stats['errors']} 件、{el / 60:.1f} 分、毎秒 {stats['tokens'] / max(el, 1):.0f} トークン", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
