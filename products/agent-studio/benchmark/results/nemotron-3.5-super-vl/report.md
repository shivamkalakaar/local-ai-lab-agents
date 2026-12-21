# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Nemotron 3.5 Super VL 120B-A12B  (`nvidia/nemotron-3.5-super-vl` via FarmShare 2xL40S llama.cpp b13146 NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 54.0/62 | 19.7/20 | 4.7/10 | 23.0/25 | 6.7/7 | 51 | 56 | 0 of 21 (mentioned 0) | 5.3 | 585 | $0.0000 | 105 |
| mini-swe-agent v2.4.6 | 54.0/62 | 19.0/20 | 9.0/10 | 24.0/25 | 2.0/7 | 52 | 56 | 11 of 21 (mentioned 11) | 9.5 | 461 | $0.0000 | 0 |

Ours − mini, paired over 62 questions: +0.0% (95% bootstrap interval -9.7% to +9.7%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| nemotron-3.5-super-vl | ours | 964 | 964/964 | FarmShare 2xL40S llama.cpp b13146 NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf ×964 | nvidia/nemotron-3.5-super-vl ×964 | model="nvidia/nemotron-3.5-super-vl" ×964; temperature=0.0 ×964; max_tokens=4096 ×964; reasoning={"effort": "low"} ×964; usage={"include": true} ×964 | none (text protocol) | 0 |
| nemotron-3.5-super-vl | mini | 1741 | 1741/1741 | FarmShare 2xL40S llama.cpp b13146 NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_0.gguf ×1741 | nvidia/nemotron-3.5-super-vl ×1741 | model="nvidia/nemotron-3.5-super-vl" ×1741 | bash | 0 |
