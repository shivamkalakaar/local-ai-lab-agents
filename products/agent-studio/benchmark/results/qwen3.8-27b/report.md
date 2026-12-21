# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Qwen3.8 27B  (`qwen/qwen3.8-27b` via FarmShare 2xL40S llama.cpp b13146 Qwen3.8-27B-Q8_0.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 62.0/62 | 20.0/20 | 10.0/10 | 25.0/25 | 7.0/7 | 62 | 62 | 0 of 21 (mentioned 0) | 3.4 | 161 | $0.0000 | 26 |
| mini-swe-agent v2.4.6 | 61.0/62 | 20.0/20 | 9.0/10 | 25.0/25 | 7.0/7 | 61 | 61 | 0 of 21 (mentioned 0) | 5.4 | 528 | $0.0000 | 0 |

Ours − mini, paired over 62 questions: +1.6% (95% bootstrap interval +0.0% to +4.8%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| qwen3.8-27b | ours | 625 | 625/625 | FarmShare 2xL40S llama.cpp b13146 Qwen3.8-27B-Q8_0.gguf ×625 | qwen/qwen3.8-27b ×625 | model="qwen/qwen3.8-27b" ×625; temperature=0.0 ×625; max_tokens=4096 ×625; reasoning={"effort": "low"} ×625; usage={"include": true} ×625 | none (text protocol) | 0 |
| qwen3.8-27b | mini | 985 | 985/985 | FarmShare 2xL40S llama.cpp b13146 Qwen3.8-27B-Q8_0.gguf ×985 | qwen/qwen3.8-27b ×985 | model="qwen/qwen3.8-27b" ×985 | bash | 0 |
