"""LC3-b smoke: scripted replies that look around, apply the gold patch with `run`, and check the build offline."""
import json, os, sys
iid, check, out = sys.argv[1:4]
gold = open(f"/scratch/users/{os.environ['USER']}/lc3/swe/tasks/{iid}/solution/gold.patch").read()
def call(i, cmd):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "type": "function",
            "function": {"name": "run", "arguments": json.dumps({"cmd": cmd})}}]}, "finish": "tool_calls"}
replies = [call(1, "pwd; id -u; echo HOME=$HOME; git status --short | head -5; git log --oneline -1"),
           call(2, "cat > /tmp/fix.diff <<PATCH_EOF\n" + gold + "PATCH_EOF\ngit apply --verbose /tmp/fix.diff"),
           call(3, check),
           call(4, "(getent hosts pypi.org || curl -sS -m 5 https://pypi.org >/dev/null) && echo NET-OPEN || echo NET-BLOCKED"),
           {"message": {"role": "assistant", "content": "Applied the fix."}, "finish": "stop"},
           {"message": {"role": "assistant", "content": "Applied the fix; done."}, "finish": "stop"},
           {"message": {"role": "assistant", "content": "Done."}, "finish": "stop"}]
json.dump(replies, open(out, "w"))
