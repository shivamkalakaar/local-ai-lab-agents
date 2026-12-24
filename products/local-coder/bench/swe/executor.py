"""Bridge from a TaskEnv to Local Coder's command-executor hook (coder.tools.shell, lane LC3-a).

Session(..., executor=executor_for(env)) sends `run` and `run_tests` into the task container. Shell.run still calls
the guard before the executor; the executor itself refuses any root other than the task's repository.
"""
from coder.tools.shell import register_executor

NAME = "swe-task"


def executor_for(env):
    def execute(root, cmd, output, timeout, stopped):
        return env.execute(root, cmd, output, timeout, stopped)

    execute.task = env.task["instance_id"]
    return execute


def register(env, name=NAME):
    """Register the env's executor under a name, for code that selects executors by name."""
    return register_executor(name, executor_for(env))
