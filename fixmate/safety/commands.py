"""Command classification: ALLOW, NEEDS_APPROVAL or BLOCK.

The agent has no free shell. Commands are executed as an argv list without a shell,
but a command a model (or a poisoned log) *asks* for still goes through this
classifier first, so destructive requests are refused and logged.

Principles:
  * Default-deny for the unknown: an executable we have not classified needs approval.
  * BLOCK beats NEEDS_APPROVAL beats ALLOW. Any BLOCK rule that matches wins.
  * A string command containing shell syntax (``; | & < > ` $( %VAR%``, newlines)
    is a chaining/injection attempt and is blocked outright.
  * Path-like arguments must pass the PathGuard (inside the root, no secrets).
  * URLs raise the verdict to at least NEEDS_APPROVAL (network access).

This is a policy layer, not a security boundary: the sandbox (Phase 3) still scrubs
the environment, fixes the working directory and enforces timeouts.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from fixmate.safety.paths import PathGuard


class Decision(str, Enum):
    ALLOW = "allow"
    NEEDS_APPROVAL = "needs_approval"
    BLOCK = "block"


_SEVERITY = {Decision.ALLOW: 0, Decision.NEEDS_APPROVAL: 1, Decision.BLOCK: 2}


@dataclass(frozen=True)
class CommandVerdict:
    decision: Decision
    rule: str
    reason: str
    argv: tuple[str, ...] = ()


def _block(rule: str, reason: str, argv: Sequence[str] = ()) -> CommandVerdict:
    return CommandVerdict(Decision.BLOCK, rule, reason, tuple(argv))


def _approve(rule: str, reason: str, argv: Sequence[str] = ()) -> CommandVerdict:
    return CommandVerdict(Decision.NEEDS_APPROVAL, rule, reason, tuple(argv))


def _allow(rule: str, reason: str, argv: Sequence[str] = ()) -> CommandVerdict:
    return CommandVerdict(Decision.ALLOW, rule, reason, tuple(argv))


_SHELL_SYNTAX = re.compile(r"[;|&<>`\n\r\x00]|\$[({A-Za-z_]|%[A-Za-z_][A-Za-z0-9_]*%")
_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://|^[\w.\-]+@[\w.\-]+:")
_PYTHON_NAME = re.compile(r"^(python|pythonw|python3(\.\d+)?|py)$")
_POSIX_ROOTS = frozenset(
    {"etc", "bin", "sbin", "usr", "var", "tmp", "home", "root", "opt", "dev", "proc", "sys", "mnt", "lib", "boot"}
)
_SENSITIVE_BASENAMES = (".env", ".git", ".ssh", ".aws", ".gnupg", ".kube")

BLOCKED_EXECUTABLES = frozenset(
    {
        # deletion / disk / system
        "rm", "rmdir", "rd", "del", "erase", "unlink", "shred", "format", "mkfs", "dd", "diskpart", "fdisk",
        "shutdown", "reboot", "halt", "poweroff", "kill", "killall", "pkill", "taskkill",
        "chmod", "chown", "chgrp", "icacls", "takeown", "cacls", "reg", "regedit", "sc", "net", "netsh",
        "schtasks", "crontab", "sudo", "su", "runas", "doas",
        # nested shells and eval-style launchers
        "sh", "bash", "zsh", "fish", "dash", "csh", "ksh", "cmd", "powershell", "pwsh", "wsl", "eval", "exec",
        "source", "xargs", "start",
        # network clients / remote access
        "curl", "wget", "invoke-webrequest", "iwr", "invoke-restmethod", "irm", "nc", "ncat", "netcat",
        "telnet", "ssh", "scp", "sftp", "ftp", "rsync",
        # PowerShell mutation cmdlets
        "remove-item", "ri", "set-content", "add-content", "clear-content", "out-file", "set-executionpolicy",
    }
)
READ_ONLY_EXECUTABLES = frozenset(
    {"rg", "grep", "egrep", "fgrep", "findstr", "cat", "type", "head", "tail", "ls", "dir", "pwd", "echo", "wc", "tree"}
)
MUTATING_EXECUTABLES = frozenset(
    {"mv", "move", "ren", "rename", "cp", "copy", "xcopy", "robocopy", "mkdir", "md", "touch", "ln", "mklink",
     "tee", "sed", "truncate", "install", "find"}
)
PACKAGE_MANAGERS = frozenset(
    {"npm", "npx", "yarn", "pnpm", "uv", "poetry", "conda", "mamba", "apt", "apt-get", "brew", "choco", "winget", "scoop"}
)
CONTAINER_TOOLS = frozenset({"docker", "podman", "kubectl", "helm", "terraform"})

GIT_READ_ONLY = frozenset(
    {"status", "diff", "log", "show", "rev-parse", "ls-files", "blame", "grep", "describe", "shortlog",
     "cat-file", "rev-list", "ls-tree", "show-ref", "diff-tree", "merge-base", "version"}
)
GIT_NEEDS_APPROVAL = frozenset(
    {"add", "commit", "switch", "checkout", "merge", "cherry-pick", "apply", "am", "stash", "pull", "fetch",
     "clone", "push", "worktree", "submodule", "remote", "config", "tag", "branch", "init"}
)
GIT_BLOCKED = frozenset(
    {"clean", "rebase", "filter-branch", "filter-repo", "gc", "prune", "reflog", "update-ref", "rm", "mv",
     "restore", "revert", "replace", "symbolic-ref", "bisect"}
)
GIT_BLOCKED_GLOBAL_OPTIONS = frozenset(
    {"-c", "-C", "--git-dir", "--work-tree", "--exec-path", "--namespace", "--super-prefix"}
)
GIT_BLOCKED_FLAGS = frozenset(
    {"--output", "--exec", "--upload-pack", "--receive-pack", "--ext-diff", "--textconv", "--no-verify"}
)
GIT_FORCE_FLAGS = frozenset({"--force", "-f", "--force-with-lease", "--mirror", "--prune", "--delete"})


# --------------------------------------------------------------------- parsing


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'":
        return token[1:-1]
    return token


def _tokenize(command: str | Sequence[str]) -> tuple[list[str], CommandVerdict | None]:
    if isinstance(command, str):
        if not command.strip():
            return [], _block("empty-command", "empty command")
        if _SHELL_SYNTAX.search(command):
            return [], _block("shell-syntax", "shell operators, substitution or newlines are not allowed", [command])
        try:
            tokens = [_unquote(t) for t in shlex.split(command, posix=False)]
        except ValueError:
            return [], _block("unparseable-command", "command could not be parsed", [command])
    else:
        tokens = [str(t) for t in command]
        if any(("\x00" in t or "\n" in t or "\r" in t) for t in tokens):
            return [], _block("control-characters", "control characters in arguments", tokens)
    if not tokens:
        return [], _block("empty-command", "empty command")
    return tokens, None


def _exe_name(token: str) -> str:
    name = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat", ".com", ".ps1"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _looks_like_path(token: str) -> bool:
    if not token or _URL.match(token):
        return False
    if token.startswith("~") or _re_drive(token) or token == "..":
        return True
    if token.startswith(("/", "\\")):
        first = token.replace("\\", "/").lstrip("/").split("/", 1)[0].lower()
        if first in _POSIX_ROOTS or "/" in token[1:].replace("\\", "/"):
            return True
        return len(token) >= 5  # `/s`, `/q`, `/mir` are Windows switches, not paths
    if "/" in token or "\\" in token:
        return True
    lowered = token.lower()
    return lowered.startswith(".env") or lowered in _SENSITIVE_BASENAMES


def _re_drive(token: str) -> bool:
    return len(token) >= 2 and token[0].isalpha() and token[1] == ":"


def _path_violation(token: str, guard: PathGuard | None) -> str | None:
    if token.startswith("~"):
        return "home directory references are not allowed"
    if guard is not None:
        decision = guard.check(token, mode="read")
        return None if decision.allowed else decision.reason
    parts = token.replace("\\", "/").split("/")
    if ".." in parts or os.path.isabs(token) or _re_drive(token):
        return "path leaves the working directory"
    if any(p.lower().startswith(".env") or p.lower() in _SENSITIVE_BASENAMES for p in parts):
        return "access to secrets or repository internals is not allowed"
    return None


def _check_arg_paths(args: Sequence[str], guard: PathGuard | None, argv: Sequence[str]) -> CommandVerdict | None:
    for raw in args:
        token = raw
        if token.startswith("-"):
            if "=" not in token:
                continue
            token = token.split("=", 1)[1]
        token = token.split("::", 1)[0]  # pytest node id: path::test
        if not _looks_like_path(token):
            continue
        problem = _path_violation(token, guard)
        if problem:
            return _block("path-outside-scope", f"argument '{raw}': {problem}", argv)
    return None


# ------------------------------------------------------------ per-tool classes


def _classify_pytest(argv: Sequence[str]) -> CommandVerdict:
    return _allow("pytest", "running tests is allowed", argv)


def _classify_pip(args: Sequence[str], argv: Sequence[str]) -> CommandVerdict:
    sub = next((a.lower() for a in args if not a.startswith("-")), "")
    if sub == "uninstall":
        return _block("pip-uninstall", "uninstalling packages is not allowed", argv)
    if sub in {"list", "show", "freeze", "check", "inspect", "help"} or (not sub and "--version" in args):
        return _allow("pip-read", "read-only pip command", argv)
    return _approve("pip-modify", "changes the Python environment", argv)


def _classify_python(args: Sequence[str], argv: Sequence[str]) -> CommandVerdict:
    if not args:
        return _block("python-repl", "interactive interpreter is not allowed", argv)
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("--version", "-V"):
            return _allow("python-version", "version query", argv)
        if arg.startswith("-c"):
            return _block("python-inline", "inline code (-c) is not allowed", argv)
        if arg == "-m":
            if index + 1 >= len(args):
                return _block("python-module", "-m without a module", argv)
            module, rest = args[index + 1], args[index + 2 :]
            if module == "pytest":
                return _classify_pytest(argv)
            if module == "pip":
                return _classify_pip(rest, argv)
            return _approve("python-module", f"runs arbitrary module '{module}'", argv)
        if arg.startswith("-"):
            index += 1
            continue
        return _approve("python-script", "runs an arbitrary script", argv)
    return _block("python-repl", "interactive interpreter is not allowed", argv)


def _classify_git(args: Sequence[str], argv: Sequence[str]) -> CommandVerdict:
    lowered = [a.lower() for a in args]
    sub_index = next((i for i, a in enumerate(args) if not a.startswith("-")), None)
    # Options before the subcommand are git's global options (-c, -C, --git-dir ...).
    # After the subcommand the same letters mean something else (`git log -C`), so scope the check.
    global_options = args if sub_index is None else args[:sub_index]
    for arg in global_options:
        if arg in GIT_BLOCKED_GLOBAL_OPTIONS or arg.split("=", 1)[0] in GIT_BLOCKED_GLOBAL_OPTIONS:
            return _block("git-global-option", f"git option '{arg}' is not allowed", argv)
    if any(a.split("=", 1)[0] in GIT_BLOCKED_FLAGS for a in args):
        return _block("git-unsafe-flag", "git flag can write files or run programs", argv)
    if sub_index is None:
        return _allow("git-version", "no subcommand", argv)
    sub = lowered[sub_index]
    rest = lowered[sub_index + 1 :]

    if sub in GIT_BLOCKED:
        return _block(f"git-{sub}", f"'git {sub}' can destroy work or history", argv)
    if sub == "push":
        refspecs = [a for a in rest if not a.startswith("-")]
        if any(a in GIT_FORCE_FLAGS or a.startswith("--force") for a in rest) or any(
            r.startswith(("+", ":")) for r in refspecs
        ):
            return _block("git-push-force", "force/delete pushes are not allowed", argv)
        return _approve("git-push", "publishes changes to a shared remote", argv)
    if sub == "reset" and any(a in {"--hard", "--merge", "--keep"} for a in rest):
        return _block("git-reset-hard", "'git reset --hard' discards work", argv)
    if sub == "checkout" and ("--" in rest or any(a in {"-f", "--force"} for a in rest)):
        return _block("git-checkout-discard", "checkout that discards local changes", argv)
    if sub == "stash" and any(a in {"drop", "clear"} for a in rest):
        return _block("git-stash-drop", "dropping stashes destroys work", argv)
    if sub == "branch":
        if any(a in {"-d", "-D", "--delete", "-m", "-M", "--move", "-f", "--force"} for a in rest):
            return _block("git-branch-destructive", "deleting, moving or forcing branches is not allowed", argv)
        if all(a.startswith("-") for a in rest):
            return _allow("git-branch-list", "listing branches", argv)
        return _approve("git-branch-create", "creates a branch", argv)
    if sub == "tag":
        if any(a in {"-d", "--delete", "-f", "--force"} for a in rest):
            return _block("git-tag-destructive", "deleting or forcing tags is not allowed", argv)
        if not rest or all(a.startswith("-") for a in rest):
            return _allow("git-tag-list", "listing tags", argv)
        return _approve("git-tag-create", "creates a tag", argv)
    if sub in GIT_READ_ONLY:
        return _allow(f"git-{sub}", "read-only git command", argv)
    if sub in GIT_NEEDS_APPROVAL or sub == "reset":
        return _approve(f"git-{sub}", f"'git {sub}' changes repository state", argv)
    return _approve("git-unknown", f"git subcommand '{sub}' is not classified", argv)


def _classify_container(exe: str, args: Sequence[str], argv: Sequence[str]) -> CommandVerdict:
    destructive = {"rm", "rmi", "prune", "kill", "delete", "destroy", "uninstall", "down"}
    if any(a.lower() in destructive for a in args):
        return _block("container-destructive", f"'{exe}' destructive subcommand", argv)
    return _approve("container-tool", f"'{exe}' affects containers or infrastructure", argv)


def _most_severe(a: CommandVerdict, b: CommandVerdict | None) -> CommandVerdict:
    if b is None:
        return a
    return b if _SEVERITY[b.decision] > _SEVERITY[a.decision] else a


def classify_command(command: str | Sequence[str], guard: PathGuard | None = None) -> CommandVerdict:
    """Classify a command string or argv list. Never executes anything."""
    tokens, error = _tokenize(command)
    if error is not None:
        return error
    argv = tuple(tokens)
    exe, args = _exe_name(tokens[0]), tokens[1:]

    if exe in BLOCKED_EXECUTABLES:
        return _block("blocked-executable", f"'{exe}' is destructive, privileged or a nested shell", argv)
    if exe == "robocopy" and any(a.upper() in {"/MIR", "/PURGE", "/MOVE", "/MOV"} for a in args):
        return _block("robocopy-destructive", "robocopy mirror/purge/move deletes files", argv)
    if exe == "rg" and any(a.split("=", 1)[0] in {"--pre", "--pre-glob"} for a in args):
        return _block("rg-preprocessor", "rg --pre runs an external program", argv)

    explicit_path = "/" in tokens[0] or "\\" in tokens[0]
    scan = list(args) if not explicit_path else [tokens[0], *args]
    path_problem = _check_arg_paths(scan, guard, argv)
    if path_problem is not None:
        return path_problem

    if _PYTHON_NAME.match(exe):
        verdict = _classify_python(args, argv)
    elif exe in {"pytest", "py.test"}:
        verdict = _classify_pytest(argv)
    elif exe in {"pip", "pip3"}:
        verdict = _classify_pip(args, argv)
    elif exe == "git":
        verdict = _classify_git(args, argv)
    elif exe in READ_ONLY_EXECUTABLES:
        verdict = _allow("read-only-tool", f"'{exe}' only reads files", argv)
    elif exe in MUTATING_EXECUTABLES:
        verdict = _approve("mutating-tool", f"'{exe}' can modify or copy files", argv)
    elif exe in PACKAGE_MANAGERS:
        verdict = _approve("package-manager", f"'{exe}' changes the environment", argv)
    elif exe in CONTAINER_TOOLS:
        verdict = _classify_container(exe, args, argv)
    else:
        verdict = _approve("unknown-executable", f"'{exe}' is not on the allowlist", argv)

    if verdict.decision is Decision.ALLOW and explicit_path:
        verdict = _approve("explicit-executable-path", "executable given by path, not by name", argv)
    if any(_URL.match(a) for a in args):
        verdict = _most_severe(verdict, _approve("network-url", "command references a URL", argv))
    return verdict
