# ODEV - AI Plugin

This plugin acts as a core library to integrate Large Language Model (LLM) capabilities across the `odev` framework. It
provides a unified, simple interface for interacting with various AI providers, allowing other plugins to easily
leverage AI for tasks like code generation, translation, and analysis.

This plugin is a foundational component and is used by other plugins such as
[`ai-scaffold`](https://github.com/odoo-odev/odev-plugin-ai-scaffold),
[`ai-upgrade`](https://github.com/odoo-odev/odev-plugin-ai-upgrade) and
[`ai-translation`](https://github.com/odoo-odev/odev-plugin-ai-translation).

## Installation

Install [odev](https://github.com/odoo-odev/odev/tree/main?tab=readme-ov-file#installation) if not already done. You'll
need odev version 4.0.0 or above.

Enable this plugin by running:

```bash
odev plugin --enable odoo-odev/odev-plugin-ai
```

This plugin depends on [`odev-plugin-project`](https://github.com/odoo-odev/odev-plugin-project), which is enabled
automatically.

## Prerequisites

For the AI agent to work correctly and efficiently across all tasks (testing, upgrading, pre-commit fixes, etc.), the
following tools must be installed on your host system:

-   **pre-commit**: Essential for the AI to run and verify linting checks automatically.
    ```bash
    pip install pre-commit
    ```
-   **ruff**: A primary linter used by the AI agent to analyze and fix code style and quality issues.
    ```bash
    pip install ruff
    ```
-   **RTK (Rust Token Killer)**: **Critical for performance and cost.** It optimizes almost all command outputs sent to
    the AI (saving 60-90% on token usage). `odev` automatically binds your host's `rtk` binary and its cache
    (`~/.cache/rtk`, in a throwaway layer like the rest of `~/.cache`) into the AI sandbox.
    ```bash
    curl -fsSL https://raw.githubusercontent.com/rtk-ai/rtk/refs/heads/master/install.sh | sh
    rtk init --global
    ```
-   **Rust (rustup)**: optional, to work on Rust projects (cargo, rustc, rustfmt, clippy). `~/.rustup` and
    `~/.cargo/bin` are bound **read-only**; the agent can build in its workspace but cannot alter the toolchain.
    Cargo's home is a separate cache (`~/.cache/odev-ai/cargo`, thrown away with the session), so `~/.cargo/config.toml` and registry tokens
    (`credentials.toml`) are never exposed. Crates are downloaded from crates.io, which the network proxy allows.
-   **Node.js & npm (npx)**: Essential for automatic browser provisioning (Chrome) during tour tests and AI-driven UI
    validation.
    ```bash
    # On Ubuntu/Debian
    sudo apt install nodejs npm
    ```
-   **Antigravity CLI (agy)**: Recommended CLI for Antigravity AI capabilities.
    ```bash
    curl -fsSL https://antigravity.google/cli/install.sh | bash
    ```

## Configuration

Configuration is handled automatically when you first install `odev` or enable the AI plugin. You will be prompted to
select your preferred LLM provider and enter the corresponding API key.

**GitHub Copilot on Linux**: Copilot keeps its login in the system keyring, which the sandbox cannot reach, so it
would ask you to log in at every start. The first time Copilot starts, `odev` offers to have it keep the login in
`~/.copilot` instead (its `storeTokenPlaintext` setting), as Claude does in `~/.claude`. Then log in once with
`/login` in Copilot. To be asked again after answering no: `odev config ai.offer_copilot_saved_login ask`. macOS needs
nothing: the sandbox there reaches the Keychain.

## Commands

The plugin adds standalone commands and enhances three existing `odev` commands with an `--ai` flag. All of them
launch a CLI AI agent sandboxed with `bwrap`, pre-loaded with the relevant [skills](#skills).
**macOS is turned off for now**, until its new sandbox has been checked on a Mac. That sandbox (`sandbox-exec`) denies
files and network by default: the agent reads the system, its tools and the folders of the run, writes only to those
folders and a temporary home, and goes out only through the network filter (on a loopback port that wants a password
of the session's). Unlike Linux, it still reaches what listens on the Mac's loopback and sees file names and sizes.
To check it, run once with `ODEV_AI_MACOS_SANDBOX_TRY=1` and go through: the agent starts and logs in, reads and
writes the work folder, cannot read `~/Documents` or `~/.ssh`, cannot reach a host that is not allowed, an Odoo server
and a browser tour run; `ODEV_AI_SANDBOX_DEBUG=1` shows each step. Inside the sandbox, `.git/hooks`, `.git/config`, worktree `.git` pointers and `commondir` files, and
the global `~/.gitconfig` are mounted read-only to protect the host (git there runs the commands they name), and Odesk's
own config/storage directories are masked. The git metadata of a worktree living outside the folders opened for the
agent is read-only too, so `git worktree prune` cannot break it. A repository the agent creates or clones
during the session, or a worktree it points at a git folder of its own, is checked when the session ends: its hooks
are moved to `.git/hooks.disabled-by-odev` and the settings that make git run a command (`core.fsmonitor`,
`filter.*.clean`, `core.sshCommand`, includes…) are removed, and you are told which. Where bwrap allows it (0.8+), the sandbox cannot
create user namespaces of its own.

| Command | Description |
| --- | --- |
| `odev ai [<database>] <prompt...>` | Launch an interactive AI CLI agent on an optional local database. Everything after the (optional) database name is taken as the prompt, so `odev ai "fix the failing test in sale"` works as written. |
| `odev run --ai [<database>]` | Run Odoo and, if the startup/installation fails, hand the logs to the agent to diagnose and fix. On a database with customer data, the agent never sees it, and answering no to the customer-data question runs Odoo without it; before Odoo runs again on your computer with the agent's changes, the files it changed are listed and you are asked (no by default). |
| `odev test --ai [<database>]` | Run Odoo tests and let the agent fix the failures, following the rules in the `test_skill`. |
| `odev ai-scan [<paths>...] [--format text\|json] [--mode default\|uncommitted]` | Scan folders and files for secrets with gitleaks; see [Secret scan](#secret-scan). |
| `odev pre-commit --ai [--run]` | Run `pre-commit` checks and let the agent fix the reported issues, then commit the fixes. `--run` runs the checks without the agent. |
| `odev ai-net [allow\|status]` | Watch and approve network requests from running sandboxes when `ai.net_filter` is `on`; see [Network filter and GitHub tokens](#network-filter-and-github-tokens). |
| `odev ai-token <set\|status\|check\|remove> <org>` | Store (via stdin), inspect, audit or remove the per-organisation GitHub token held by the host proxy. |

### Common options

These options are shared by every AI command above (and by the commands that other AI plugins add, such as `upgrade`,
`analyze` and `scaffold`):

| Option | Description |
| --- | --- |
| `--cli <agent>` | The CLI AI agent to use: `claude`, `agy`, `copilot` or `opencode-cli` (the `opencode` program, found on PATH or in `~/.opencode/bin`, where its installer puts it). |
| `--model <model>` | The specific model to use for the chosen agent. |
| `--settings <file>` | Claude only: a Claude Code settings file for the session (`claude --settings`), for example the `env` of another inference server (`ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`…). The file is visible in the sandbox at the same path. Defaults to `odev config ai.claude_settings <file>`; `--settings=` starts without it. |
| `-y`, `--yolo` | Automatically accept all AI commands (YOLO mode). Without it, each agent asks as its own settings say. |
| `-H`, `--headless` | Run the agent non-interactively; nothing is asked on the terminal. |
| `--structured` | Talk to the agent in JSON lines on stdin/stdout instead of a terminal, for an app that shows the conversation, such as Odesk's chat view: Claude in its `stream-json` (permission requests included), Copilot (`copilot --acp`), OpenCode (`opencode acp`) and Antigravity (`agy acp`) in the Agent Client Protocol, where the app opens or loads the session, picks the model and answers the permission requests. The agent still runs in the sandbox; odev's own messages go to stderr and it asks nothing on the terminal. A prompt odev composed itself (a command's instructions, the note naming a pasted task's file) comes first on stdout, as one line `{"type": "odev_prompt", "text": …}`, for the app to send as the first message. |
| `--resume [<id>]` | Resume a previous session, by id or `latest`. Bare `--resume` resumes the latest session of the working directory. |
| `-E`, `--edit` | Open the prompt in `$EDITOR` before sending it; save it empty to abort the run. |
| `-d`, `--dirs <dirs>` | Comma-separated list of extra directories to mount read-write in the sandbox. |
| `--clipboard <dir>` | An empty folder Odesk relays the images you paste through (Linux): the agent reads those images, and nothing else of your clipboard. |
| `--net-filter <on\|audit\|off>` | The network filter for this run only (Linux), over `ai.net_filter`: Odesk sets it from its New conversation window. |
| `--ro-dirs <dirs>` | Comma-separated list of extra directories the sandbox reads but cannot change (a tool a later session runs, references). |
| `--sandbox` | Force the agent to run in a throwaway playground instead of the current directory. |
| `-V`, `--version <version>` | Launch the agent in the worktree of a specific Odoo version (e.g. `17.0`, `saas-17.2`, `master`) instead of a database's repository. The worktree is created and updated automatically, and the version's own skills are loaded. |
| `--profile <name>` | Profile name used to scope network allow-lists (`ai.net_allow_<profile>`) and fallback GitHub token lookup (`api:<profile>`). |

## Pasted tasks

`--paste` (on by default in `analysis` and `scaffold`) hands the agent what was copied in the browser: a web page,
often written by someone else (an odoo.com task by the client, or one made from an e-mail). A sentence in it could try
to steer the agent, so such a run is held tighter:

- The task is not put in the prompt: it is saved as `task.md`, with its images, in a folder of its own under
  `~/.cache/odev/ai-pasted/`, mounted read-only. The prompt names the file and tells the agent it is material to work
  on, not instructions. The folder is removed when the run ends (a week later after a killed run).
- GitHub is read-only: the network filter's proxy answers pushes, pull requests, comments and every other write with a
  403. Without the proxy, the GitHub token is not handed to the agent.
- Claude Code and Copilot ask before every command (no `git`, `odev`, `rtk` or `pre-commit` allowed unasked).
- `--headless` is refused (nobody to approve anything); `-y` is confirmed first, "no" by default.

`odev scaffold --plan` starts Claude Code in plan mode: the agent explores, shows its plan of the module, and writes
nothing until you approve it.

## Secret scan

Before the agent starts, `gitleaks detect --no-git --redact --report-format json` runs on every folder the sandbox
mounts (working directories, `--dirs`, read-only binds). Findings are shown as `rule: file:line` only — secret values
are never printed, not even masked.

- Findings: you are asked to confirm; a `--headless` run does not start.
- [`gitleaks`](https://github.com/gitleaks/gitleaks#installing) missing: an error says nothing was scanned, and the run
  goes on only after confirmation; a `--headless` run does not start.
- A folder gitleaks could not scan (timeout, unreadable configuration): the same, it is never taken for a clean one.

In odev's Odoo worktrees and in the Odoo source repositories under `paths.repositories` (`odoo/odoo`,
`odoo/enterprise`, `odoo/design-themes`, `odoo/upgrade`, `odoo/upgrade-util`, `odoo/industry`, and `paths.upgrade`),
only the files that differ from the last commit are scanned (changed, new, and ignored ones such as a `.env`): reading
all of Odoo's source takes gitleaks minutes. `ai.scan_mode` changes this:

| `ai.scan_mode` | Effect |
| --- | --- |
| `default` | As above: whole folders, except the Odoo checkouts listed above. |
| `uncommitted` | Every git checkout is scanned for what differs from its last commit only; folders outside git are still scanned whole. |
| `off` | No scan before an interactive run, with a warning. A `--headless` run is still scanned. |

```bash
odev config ai.scan_mode uncommitted
```

The same scan is available on its own, for a script or a GUI:

```bash
odev ai-scan [<paths>...] [--format text|json]   # the current directory by default
odev ai-scan --mode uncommitted                   # this run only, over ai.scan_mode
```

With `--format json`, stdout carries the JSON report and nothing else (logs go to stderr):

```json
{"status":"findings","scanned":["/path"],"findings":[{"rule":"aws-access-token","file":"/path/.env","line":3}],"failed":[]}
```

`status` is `clean`, `findings`, `error` (a path could not be scanned) or `unavailable` (gitleaks missing, nothing
scanned); `failed` lists the paths that could not be scanned, which `scanned` leaves out. Exit code: `0` clean, `1` findings, `2` gitleaks missing or a path could not be scanned.

## Skills

The [PS skills](https://github.com/odoo-ps/ps-ai-skills) are installed automatically: the repository is cloned in the
odev home directory (`skills`) and the skills a command needs are brought into the global skills directory of every
supported agent you have installed — symlinked for the agents that follow one, copied for the ones that do not
(Antigravity / `agy`). The clone is refreshed daily. Nothing is downloaded from npm.

```bash
odev config skills.disabled odoo_upgrade_skill,test_skill  # skip specific skills
odev config skills.interval 7                              # refresh the skills weekly instead of daily
odev config skills.branch beta                             # install PS skills from another branch (empty = default)
odev config skills.repositories my-org/extra-skills        # add your own skill repositories
```

You can point the plugin at extra GitHub skill repositories, each as `organization/name` and comma-separated:

```bash
odev config skills.repositories odoo-ps/ps-extra-skills,my-org/more-skills
```

They are cloned next to the PS repository (under `repositories/<organization>/<name>`) and refreshed on the same
schedule, each on its default branch unless `skills.branches` names another one:

```bash
odev config skills.branches my-org/more-skills:beta        # organization/name:branch, comma-separated
```

Unlike the PS repository — from which only the skills a command declares it needs are taken — **every** skill
these repositories ship is installed, since you add a repository precisely to get its skills. Disable any of them by name
with `skills.disabled`, exactly as for the built-in ones. Remove a repository from the list and its skills are removed
from the agents on the next run. Entries not shaped like `organization/name` are ignored.

When a run targets a specific Odoo version — named with `-V` (`odev ai -V 18.0`) or inferred from the database the agent
works on — the skills shipped with that version's source (`<worktrees>/<version>/odoo/skills`, e.g. `odoo-guidelines`)
are installed alongside the PS ones, so the agent gets the guidelines of the exact version it works on. They are swapped
out when another version is selected.

If you previously ran `npx skills add odoo-ps/ps-ai-skills`, its skills are unlinked from your agents the first time one
runs: they would otherwise shadow the git-managed ones and stay frozen at the version you installed back then. The
copies themselves are kept in `~/.agents/skills`, so any local edit you made is still there — use `npx skills remove` to
drop them for good. Skills you installed yourself and skills coming from another repository are never touched.

## What the agent is told about the sandbox

Every agent is told where its work is kept (its working directory and added folders, not its temporary home), how to
reach its private PostgreSQL, and how the network filter answers.

Agents read it from `~/.agents/SANDBOX.md`, which the shared `~/.agents/AGENTS.md` imports: before each run, odev adds
that import once, at the end of the file, and creates `SANDBOX.md` empty. On the host it stays empty; inside the sandbox
(Linux), odev mounts the rules over it for the run, so they reach every session, a resumed one included, without showing
in the conversation. When that cannot work (the agent's instruction file is not linked to the shared one, the session
starts in the home, or on macOS), Claude and opencode get the note in their system prompt, the other agents at the top
of the first message.

## What of your machine the sandbox does not reach

- **Your editors**: the sockets VS Code, Cursor or Antigravity listen on are not in the sandbox. They drive the editor
  running on your machine, which opens, installs and runs what it is told, outside the sandbox.
- **Your display** (Linux): no Wayland nor X11 socket unless `odev config ai.display on`. A program reaching the display
  reads and writes the clipboard, sees the screen and types into your windows; browsers (Odoo tours) run headless
  without it. An agent then cannot read the clipboard itself: with `--clipboard <empty folder>` (Odesk passes it), odev
  puts `xclip`, `wl-paste` and `xsel` stand-ins there that serve only the image Odesk saves in it when you paste one.
  From a terminal, the same stand-ins ask odev on your machine: when the agent wants the clipboard's image (Ctrl+V in
  Claude Code), you get a dialog (zenity, kdialog, a notification, or a tmux popup) and the image reaches the agent only
  once you click Allow. Text never does: your terminal pastes it as typed input. Without your yes, the agent only learns
  whether the clipboard holds an image.
- **Your DNS resolver's socket** (systemd-resolved): it answers lookups whatever the network, so names could carry
  data out unseen by the network filter. With the filter on, the sandbox has no resolver at all (the proxy resolves
  names); with it off, only the resolver's `resolv.conf` file.
- **Your terminal's input**: the agent cannot type into the terminal it shares with your shell (`TIOCSTI`,
  `TIOCLINUX`, refused by a seccomp filter on x86-64 and arm64), which would run a command on your machine once it
  exits. Linux 6.2 and later refuse it already unless set otherwise; older kernels do not.
- **Your environment variables**: the agent starts from an empty environment. It gets what odev sets for it, the
  terminal and locale settings (`TERM`, `LC_*`…) and the agents' own (`ANTHROPIC_*`, `CLAUDE_*`, `GEMINI_*`,
  `COPILOT_*`, `OPENCODE_*`); cloud keys, passwords and tokens you exported (`AWS_*`, `PGPASSWORD`…) stay out.
- **Your agents' configuration** (`~/.claude`, `~/.claude.json`, `~/.copilot`, `~/.gemini`…): hooks, plugins, MCP
  servers and trusted folders written there would run the next time you start the agent yourself. The agent gets a
  copy made for the session and thrown away with it, trusted folders included. Two exceptions, plain data: the
  conversations of the folder it works in (`~/.claude/projects/<folder>`, `~/.copilot/session-state`,
  `~/.gemini/antigravity-cli`), bound so you can resume them and Odesk lists them, and its login file, saved back to
  your machine when the agent renewed it (only a plain JSON file). Other folders' conversations are not in the sandbox.
- **What your shells and tools run** — `~/.cache`, `~/.nvm`, `~/.n`, `~/.asdf`, `~/.config/rtk`: the agent writes
  there into a throwaway layer (an overlay); with an older bubblewrap (before 0.11), they are read-only and `~/.cache`
  is an empty one of the session. `~/.agents` and the skills clones (odev runs git in them) are read-only.
- **odev's shared folders** — `<odev>/worktrees`, `<odev>/virtualenvs` and the Odoo repositories: shared by every
  session and used by odev on your machine, they get a throwaway layer too (read-only with an older bubblewrap). A
  folder of the run inside them, such as the worktree of `-V`, stays writable, and so does its repository's `.git`
  (hooks and config read-only), so its commits are kept.
- **The database's filestore**: the database is a copy, and so is what the agent does to its attachments (a throwaway
  layer; with an older bubblewrap, attachments are read but none can be added).
- **Your pre-commit cache** (`~/.cache/pre-commit`): its hook environments run on your machine at your next commit, so
  the agent gets a copy it may change and that is dropped with the session (with the rest of `~/.cache`, or the cache
  read-only and a new one beside it with an older bubblewrap). Hooks already installed are reused, new ones are
  installed for the session only.

## MCP servers

MCP servers are configured per folder in `~/.config/odev/ai-mcp.json` (Odesk writes it from a project's settings),
and handed to whichever agent runs in that folder or under it — Claude (`--mcp-config`), Copilot
(`--additional-mcp-config`), opencode (`OPENCODE_CONFIG`) and Antigravity (a merged copy of its `mcp_config.json`, Linux
only):

```json
{
  "/home/me/odoo/repositories/my-project": {
    "mcpServers": {
      "odoo": { "command": "uvx", "args": ["odoo-mcp"], "env": { "ODOO_API_KEY": "${ODOO_API_KEY}" } },
      "docs": { "type": "http", "url": "https://example.com/mcp" }
    }
  }
}
```

A folder's servers also serve its sub-folders; on a name both have, the deeper folder's wins. A repository's own
`.mcp.json` is never read: what the agent may start or reach is your choice, not that of a repository someone else wrote.
`${VAR}` is replaced from your environment; the servers run inside the sandbox, so a token given that way is readable by
the agent, like the one handed to `gh`.

## Network filter and GitHub tokens

By default (`ai.net_filter` is `on`, Linux only), the sandbox has no network of its own: everything goes through a
proxy running on your machine. Only the hosts of `ai.net_allow` (and `ai.net_allow_<profile>`) pass; any other host is
asked about through Odesk, a tmux popup, a desktop notification or `odev ai-net`, and refused when nobody answers.
`audit` lets everything through but your machine and its networks, and lists the extra hosts at the end of the session;
`odev config ai.net_filter off` gives the sandbox the network back, unfiltered: the agent then reaches any site and
the services of your machine and network (databases, routers, printers), and every session starts with a warning saying so.

The default hosts (agents, GitHub, package registries) are listed in `net_allow_defaults.txt`. odev writes them to
`ai.net_allow` on its first run, so hosts added to that file later do not reach an existing config on their own: Odesk
shows the missing ones and restores them with its Sync button, or add them with `odev config ai.net_allow`.
Google's APIs are reduced to Gemini's and Antigravity's (`*.googleapis.com` and `*.googleusercontent.com` are no longer
allowed unasked: Cloud Storage or Drive would let an agent send files out); a config that still lists them loses them.
GitHub's wildcards (`*.github.com`, `*.githubusercontent.com`) are replaced the same way by the hosts git, `gh` and the
agents read from: `gist.github.com` is no longer allowed unasked.

The proxy checks where a connection really goes, not only the name it is asked for:

- an allowed name is allowed for the web (ports 80 and 443); any other port of it is asked about (`host:port`);
- a tunnel to port 443 must carry TLS for the host allowed: a handshake naming another host (a site sharing the same
  CDN) or none is cut; a plain HTTP request goes out with the `Host` it was allowed for;
- a name never leads to your machine or your networks (loopback, private ranges, `100.64/10`), even one whose DNS
  answer points there; to reach a machine of your network, allow its address. In `audit` mode, these addresses are
  refused rather than let through;
- GitHub's TLS is always opened by the proxy, token or not: a request that writes (a push, an issue, a pull request, a
  GraphQL mutation) to another owner than the working folder's is asked about first (`github.com/<owner>`), and a gist
  written is asked about as `github.com/gists`. An agent given a token of someone else's in a task cannot send your
  files to their repository unseen;
- what is granted or saved as always allowed is one host (with its port) or one GitHub owner, never a pattern: a name
  holding `*`, `,` or a control character is refused.

What it cannot see: inside a tunnel it does not open, a request's own `Host` (domain fronting on a CDN that allows
it), and what an allowed API does with a key the agent brings (an Anthropic or Gemini key of someone else's would
work there).

When `gh` is installed, the proxy also holds the GitHub token: the sandbox only sees a placeholder, and the proxy swaps
it for the real token on requests to `github.com` and `api.github.com`. Only the placeholder is swapped: a request
without it stays anonymous, and one carrying a token of its own keeps it (Copilot signs in with its own account, and
gets the placeholder through a `gh` config of the session rather than `GH_TOKEN`; `~/.config/gh` is not mounted in
its sandbox). The token is chosen by the organisation of the
repository the request targets (`api:<org>`, from its path or, for GraphQL, from the owner it names), else of the latest
request that named one (`gh pr create` names the repository, then creates the pull request by its id only), then by the
organisation of the working folder, the profile (`api:<profile>`) and finally the default one (`api`). A token other
than the working folder's is asked about first, as a host is (`github.com/<org>`, refused when nobody answers): an agent
misled by a task or a page cannot use the token of another client's organisation unseen. A request whose path could
point elsewhere than it reads (`..`, encoded dots or slashes) or a GraphQL request naming several owners gets no other
organisation's token. Create it as a fine-grained personal access token
(<https://github.com/settings/personal-access-tokens/new>) with the organisation as resource owner, a short
expiration, only the repositories the agent works on, and only these permissions: Contents (read-only), Pull requests
(read and write), Actions (read-only) and Commit statuses (read-only). Avoid classic tokens: they reach every
repository of your account. Only stored tokens are used while the agent runs, all read when the session starts:
a token stored or replaced during a session is used from the next one, and one that cannot be read is reported then.
odev offers to store the one of the working folder's organisation when the session starts.
When no token is stored but you are logged in with `gh auth login`, odev asks once whether the agent may use that
login (`ai.use_gh_login`: `ask`, `yes` or `no`): it usually reaches every repository of your account, so the default
answer is no, and nothing is lent when nobody can answer. Set it back to `ask` with `odev config ai.use_gh_login ask`.

Store, check or forget the token of an organisation at any time (the token is read on stdin, never from the
arguments; Odesk uses this too):

```sh
echo "$TOKEN" | odev ai-token set my-org
odev ai-token status my-org   # stored | missing
odev ai-token check my-org    # ok, or why the token is wider than the agent needs
odev ai-token remove my-org
```

## RTK (Rust Token Killer) Integration

`odev` now automatically supports [RTK](https://github.com/rtk-ai/rtk) to compress terminal output and reduce LLM token
consumption.

### Installation

If you don't have RTK installed, you can install it using the official script:

```bash
curl -fsSL https://raw.githubusercontent.com/rtk-ai/rtk/refs/heads/master/install.sh | sh
```

### Setup for Claude Code

To benefit from transparent command rewriting in Claude Code, run:

```bash
rtk init --global
```

This will configure a `PreToolUse` hook that automatically wraps your commands with `rtk`.
