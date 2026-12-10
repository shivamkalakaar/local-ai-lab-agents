/* Colab fallback when user namespaces are disabled. Inherited by compilers,
 * test binaries and their children. socket_wrapper gives Gradle private local IPC. */
#include <errno.h>
#include <fcntl.h>
#include <linux/landlock.h>
#include <seccomp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static void fail(const char *s) { perror(s); exit(125); }

static void kill_command_group(int sig) {
    (void)sig;
    kill(0, SIGKILL);
    _exit(125);
}

int main(int argc, char **argv) {
    if (argc < 2) return 125;
    int abi = syscall(SYS_landlock_create_ruleset, NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    if (!strcmp(argv[1], "--probe")) {
        puts(abi > 0 ? "landlock+socket-filter" : "workspace+deny+socket-filter");
        return 0;
    }
    /* execution.py starts a separate session for this group. Keep a supervisor
     * alive across exec so parent death also terminates the shell's children. */
    if (getpgrp() != getpid()) return 125;
    if (signal(SIGUSR1, kill_command_group) == SIG_ERR ||
        prctl(PR_SET_PDEATHSIG, SIGUSR1, 0, 0, 0)) fail("parent death signal");
    if (getppid() != (pid_t)strtol(argv[1], NULL, 10)) kill_command_group(0);
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) fail("no_new_privs");
    int i = 2;
    /* Bits 0..12 cover the initial filesystem ABI, 13 adds REFER, 14 TRUNCATE. */
    unsigned long long all = (1ULL << (abi >= 3 ? 15 : abi == 2 ? 14 : 13)) - 1;
    unsigned long long read = LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR |
                              LANDLOCK_ACCESS_FS_EXECUTE;
    struct landlock_ruleset_attr rules = {.handled_access_fs = all};
    int fd = -1;
    if (abi > 0 && (fd = syscall(SYS_landlock_create_ruleset, &rules, sizeof(rules), 0)) < 0)
        fail("landlock_create_ruleset");
    for (; i + 1 < argc && strcmp(argv[i], "--"); i += 2) {
        if (fd < 0) continue;
        struct landlock_path_beneath_attr path = {
            .allowed_access = !strcmp(argv[i], "--rw") ? all : read,
            .parent_fd = open(argv[i+1], O_PATH | O_CLOEXEC)
        };
        if (path.parent_fd < 0 || syscall(SYS_landlock_add_rule, fd, LANDLOCK_RULE_PATH_BENEATH, &path, 0))
            fail(argv[i+1]);
        close(path.parent_fd);
    }
    if (i + 1 >= argc || strcmp(argv[i], "--")) return 125;
    if (fd >= 0) {
        if (syscall(SYS_landlock_restrict_self, fd, 0)) fail("landlock_restrict_self");
        close(fd);
    }
    scmp_filter_ctx ctx = seccomp_init(SCMP_ACT_ALLOW);
    if (!ctx) fail("seccomp_init");
    if (seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EAFNOSUPPORT), SCMP_SYS(socket), 1,
                         SCMP_A0(SCMP_CMP_NE, AF_UNIX)) ||
        seccomp_rule_add(ctx, SCMP_ACT_ERRNO(EPERM), SCMP_SYS(io_uring_setup), 0) ||
        seccomp_load(ctx)) fail("offline socket filter");
    seccomp_release(ctx);
    pid_t child = fork();
    if (child < 0) fail("fork");
    if (child > 0) {
        int status;
        while (waitpid(child, &status, 0) < 0)
            if (errno != EINTR) fail("waitpid");
        return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }
    execvp(argv[i+1], argv+i+1);
    fail("exec");
}
