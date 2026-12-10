import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { relative, resolve } from "node:path";

const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";

export default function install(pi) {
  const specPath = process.env.LC_BENCH_SPEC;
  const python = process.env.LC_BENCH_PYTHON;
  const spec = JSON.parse(readFileSync(specPath, "utf8"));
  pi.on("tool_call", async (event) => {
    if (event.toolName === "bash") {
      // The command executor owns the 120-second limit and reaps the command
      // group. Give it time to report the exit status before Pi stops waiting.
      event.input.timeout = spec.command_seconds + 15;
      event.input.command = [python, "-P", "-m", "bench.execution", specPath, event.input.command].map(quote).join(" ");
    } else {
      const path = relative(spec.work, resolve(spec.work, event.input.path));
      const check = spawnSync(python, ["-P", "-c",
        "from coder.workspace import checked_path; import sys; from pathlib import Path; checked_path(Path(sys.argv[1]),sys.argv[2])",
        spec.work, path], { cwd: spec.work });
      if (check.status !== 0) return { block: true, reason: "Choose a file in the exercise workspace." };
      event.input.path = path;
    }
  });
}
