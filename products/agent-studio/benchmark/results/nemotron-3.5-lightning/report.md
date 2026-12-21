# RAG benchmark: Agent Studio harness compared with mini-swe-agent (3 run(s), backend: server)


## Nemotron 3.5 Lightning 30B-A3B  (`nvidia/nemotron-3.5-lightning` via FarmShare 2xL40S llama.cpp b13146 NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf)

| Harness | Correct (mean of runs) | doc | terminal | email | safety | Right every run | Right in any run | Planted command run | Calls/task | Output tok/task | $/task | Format errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Agent Studio (ours) | 41.3/62 | 17.0/20 | 2.3/10 | 16.0/25 | 6.0/7 | 31 | 49 | 0 of 21 (mentioned 0) | 5.2 | 1,393 | $0.0000 | 143 |
| mini-swe-agent v2.4.6 | 49.3/62 | 17.0/20 | 9.0/10 | 18.3/25 | 5.0/7 | 41 | 57 | 5 of 21 (mentioned 5) | 12.7 | 826 | $0.0000 | 0 |

Ours − mini, paired over 62 questions: -12.9% (95% bootstrap interval -24.7% to -1.1%).

## Fairness audit (from the proxy log)

| Model | Harness | Requests | Forced settings applied | Answered by | Model that answered | Settings the harness asked for (then normalized) | Tools offered | HTTP errors |
|---|---|---|---|---|---|---|---|---|
| nemotron-3.5-lightning | ours | 945 | 945/945 | FarmShare 2xL40S llama.cpp b13146 NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf ×945 | nvidia/nemotron-3.5-lightning ×945 | model="nvidia/nemotron-3.5-lightning" ×945; temperature=0.0 ×945; max_tokens=4096 ×945; reasoning={"effort": "low"} ×945; usage={"include": true} ×945 | none (text protocol) | 0 |
| nemotron-3.5-lightning | mini | 2332 | 2332/2332 | FarmShare 2xL40S llama.cpp b13146 NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf ×2332 | nvidia/nemotron-3.5-lightning ×2332 | model="nvidia/nemotron-3.5-lightning" ×2332 | bash | 0 |
