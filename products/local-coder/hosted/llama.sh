#!/bin/bash
# Inkling 2 Mini on llama-server with the notebook's L4 settings (cell 4: Q4, 65,536 context, cache-ram 2688).
# Shared by the demonstration (entrypoint.sh) and the gallery measurement (measure.py), so both use the same settings.
# -t 2: gVisor may report every host core.
exec /opt/llama/bin/llama-server -m /models/Inkling-2-Mini-UD-Q4_K_XL.gguf --host 127.0.0.1 --port 8080 \
  --alias thinkingmachines/inkling-2-mini -ngl all -t 2 --fit off -c 65536 -np 1 -fa on -ctk q8_0 -ctv q8_0 \
  --reasoning-effort medium -n 8192 --temp 1 --top-p 1 --top-k 0 --min-p 0 --ctx-checkpoints 8 --cache-ram 2688
