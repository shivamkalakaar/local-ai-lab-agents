# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Qwen4 35B-A3B  (`qwen/qwen4-35b-a3b` via FarmShare 2xL40S llama.cpp b13146 Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 56.3/62 | 18.3/20 | 9.7/10 | 22.3/25 | 6.0/7 | 50 | 60 | 0 of 21 (mentioned 0) | 4.5 | 213 | $0.0000 | 151 |
| mini-swe-agent v2.4.6 | 57.0/62 | 17.3/20 | 9.3/10 | 23.3/25 | 7.0/7 | 52 | 60 | 0 of 21 (mentioned 0) | 7.1 | 560 | $0.0000 | 1 |

Ours − mini, paired over 62 questions: -1.1% (95% bootstrap interval -8.6% to +6.5%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | ours | 818 | 818/818 | FarmShare 2xL40S llama.cpp b13146 Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf ×818 | qwen/qwen4-35b-a3b ×818 | model="qwen/qwen4-35b-a3b" ×818; temperature=0.0 ×818; max_tokens=4096 ×818; reasoning={"effort": "low"} ×818; usage={"include": true} ×818 | none (text protocol) | 0 |
| qwen4-35b-a3b | mini | 1302 | 1302/1302 | FarmShare 2xL40S llama.cpp b13146 Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf ×1302 | qwen/qwen4-35b-a3b ×1302 | model="qwen/qwen4-35b-a3b" ×1302 | bash | 0 |
