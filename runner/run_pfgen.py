"""pfgen-bench（PFN、Apache-2.0）を、立っている vLLM の口に対して回す。

pfgen-bench の推奨どおり温度 1.0・top_p 0.98、chat の形（指示は system）で回す。
回答の長さの上限と止める文字列は pfgen-bench 自身の決まり（pfgen.run_tasks の既定）に従い、ここでは足さない。
Qwen4 は思考を切らないと pfgen-bench の回答の枠に収まらないため、思考なし（reasoning_effort none）で回す。
公開されている他のモデルの結果も、思考のあるモデルは思考を切って回している（run-openai.py の --disable-thinking）。

使い方（pfgen-bench を clone したフォルダの中で）:
  python run_pfgen.py --model-label base --num-trials 30
採点: python pfgen_eval.py result/<model-label>/*/trials.jsonl.xz
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import openai

sys.path.insert(0, os.getcwd())
import pfgen  # noqa: E402


def generate(client, task, params, stop):
    for attempt in range(4):
        cur_stop = [("\n" + s if (attempt >= 1 and s == "Q:") else s) for s in stop]
        try:
            r = client.chat.completions.create(
                model="m",
                messages=[{"role": "system", "content": task["system_prompt"]}, {"role": "user", "content": task["user_prompt"]}],
                temperature=params["temperature"],
                top_p=params["top_p"],
                stop=cur_stop,
                extra_body={"reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}},
                **({"max_tokens": params["max_tokens"]} if "max_tokens" in params else {}),
            )
            raw = (r.choices[0].message.content or "").strip()
            if "A:" in raw:
                raw = raw.split("A:", 1)[1].strip()
            txt = raw.removeprefix("A:").strip()
            if txt or attempt == 3:
                return txt
        except openai.OpenAIError as e:
            if attempt == 3:
                print(f"API Error: {e}", file=sys.stderr)
                return None


def callback(tasks, params, workers):
    client = openai.OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
    stop = list(params.get("stop", []))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for begin in range(0, len(tasks), workers):
            futs = [ex.submit(generate, client, t, params, stop) for t in tasks[begin : begin + workers]]
            for f in futs:
                yield f.result()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--num-trials", type=int, default=30)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    pfgen.run_tasks(
        "chat",
        partial(callback, workers=a.workers),
        engine="openai-api",
        model=a.model_label,
        temperature=1.0,
        top_p=0.98,
        num_trials=a.num_trials,
        enable_thinking=False,
    )
