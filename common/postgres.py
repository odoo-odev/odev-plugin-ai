import contextlib
import fcntl
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path

from odev.common.logging import logging
from odev.common.mixins.framework import OdevFrameworkMixin


logger = logging.getLogger(__name__)


# Anything we mkdtemp() in agent.run() / postgres setup starts with this:
_ORPHAN_DIR_PREFIX = "odev-ai-"

# Skip dirs younger than this many seconds — protects concurrent `odev ai` runs
# from killing each other. A real launch passes this threshold within a minute.
_ORPHAN_MIN_AGE_SECONDS = 5 * 60


# Bootstrap superuser of the ephemeral cluster, locked (NOLOGIN) once the cluster is
# set up, before the agent starts. It is kept apart from the host user's role on purpose: recent Odoo refuses to run when its own PostgreSQL role
# is a superuser (a superuser can run OS commands and read/write files as the
# postgres system user, which would defeat the sandbox). So the cluster's lone
# superuser is used only for admin, and the host user gets a separate
# NOSUPERUSER / CREATEDB login role that Odoo connects as.
#
# The name is `odev` rather than `postgres` deliberately: Odoo connects as the
# host user, so the only way it could end up as the superuser is if the host
# user's name collided with this one. No host login is ever called `odev`, so the
# collision cannot happen and we need no special case for it.
_BOOTSTRAP_SUPERUSER = "odev"


# What a kept database may be called: it goes into SQL as an identifier and a literal, so nothing exotic.
_DB_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,62}")

# The host database a kept one is restored into before it takes its name, so a failed restore never
# touches the database it replaces.
_KEEP_STAGING_PREFIX = "odev-ai-keep-"

# The role restoring a database kept with --keep-db: no right at all, it keeps owning what it
# restored, so the agent's SQL never runs with more (see `_restore_into_host`).
_KEEPER = "odev_ai_keeper"

# The body of the `public.unaccent` wrapper odev itself creates (odev.common.databases.local), as
# an SQL literal: left as it is, a SECURITY DEFINER function is never inlined and unaccented
# searches slow down; it only calls the extension, whose overloads would run as `_KEEPER` anyway.
_ODEV_UNACCENT_BODY = "SELECT unaccent_schema.unaccent(''unaccent_schema.unaccent'', $1)"

# Run in a kept copy, as its superuser owner, once restored: every routine `_KEEPER` restored runs
# as `_KEEPER` (SECURITY DEFINER), and no view runs as its reader (security_invoker).
_DEFUSE_SQL = f"""
SET ROLE "{_KEEPER}";
DO $defuse$
DECLARE r record;
BEGIN
    FOR r IN
        SELECT p.oid::regprocedure AS routine FROM pg_proc p
        WHERE p.proowner = current_user::regrole AND p.prokind IN ('f', 'p') AND NOT p.prosecdef
          AND NOT EXISTS (
              SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_proc'::regclass AND d.objid = p.oid AND d.deptype = 'e'
          )
          AND NOT (
              p.prolang = (SELECT oid FROM pg_language WHERE lanname = 'sql')
              AND btrim(regexp_replace(p.prosrc, '\\s+', ' ', 'g')) = '{_ODEV_UNACCENT_BODY}'
          )
    LOOP
        EXECUTE format('ALTER ROUTINE %s SECURITY DEFINER', r.routine);
    END LOOP;
    FOR r IN
        SELECT c.oid::regclass AS view FROM pg_class c
        WHERE c.relkind = 'v' AND c.reloptions::text ~ 'security_invoker'
    LOOP
        EXECUTE format('ALTER VIEW %s RESET (security_invoker)', r.view);
    END LOOP;
END
$defuse$;
RESET ROLE;
"""

# The functions only a superuser may run that what `_KEEPER` restored calls: a default value,
# constraint, index, rule or view, trigger condition, policy or partition bound is evaluated as the
# user writing or reading, a superuser, so it would run with the superuser's powers. Built-in
# functions are pinned, never in pg_depend: the stored expression trees are read instead.
_UNSAFE_REFERENCES_SQL = f"""
WITH mine AS (SELECT oid FROM pg_class WHERE relowner = '{_KEEPER}'::regrole),
trees(tree) AS (
    SELECT adbin::text FROM pg_attrdef WHERE adrelid IN (SELECT oid FROM mine)
    UNION ALL SELECT conbin::text FROM pg_constraint WHERE conbin IS NOT NULL
        AND (conrelid IN (SELECT oid FROM mine)
             OR contypid IN (SELECT oid FROM pg_type WHERE typowner = '{_KEEPER}'::regrole))
    UNION ALL SELECT concat(indexprs::text, indpred::text) FROM pg_index WHERE indrelid IN (SELECT oid FROM mine)
    UNION ALL SELECT concat(ev_action::text, ev_qual::text) FROM pg_rewrite WHERE ev_class IN (SELECT oid FROM mine)
    UNION ALL SELECT tgqual::text FROM pg_trigger WHERE tgqual IS NOT NULL AND tgrelid IN (SELECT oid FROM mine)
    UNION ALL SELECT concat(polqual::text, polwithcheck::text) FROM pg_policy WHERE polrelid IN (SELECT oid FROM mine)
    UNION ALL SELECT partexprs::text FROM pg_partitioned_table WHERE partrelid IN (SELECT oid FROM mine)
    UNION ALL SELECT relpartbound::text FROM pg_class WHERE oid IN (SELECT oid FROM mine)
),
called AS (
    SELECT m[1]::oid AS fn FROM trees,
        regexp_matches(tree, ':(?:funcid|opfuncid|aggfnoid|winfnoid|hashfuncid|negfuncid) (\\d+)', 'g') AS m
    UNION SELECT tgfoid FROM pg_trigger WHERE tgrelid IN (SELECT oid FROM mine)
)
SELECT string_agg(DISTINCT p.oid::regprocedure::text, E'\\n')
FROM called JOIN pg_proc p ON p.oid = called.fn
WHERE NOT has_function_privilege('{_KEEPER}', p.oid, 'EXECUTE')
"""


def _without_extensions(toc: str, extensions: list[str]) -> str:
    """The `pg_restore -l` listing `toc` without the entries creating or commenting `extensions`."""
    names = set(extensions)

    def creates_or_comments(line: str) -> bool:
        words = line.split()
        for marker in (["EXTENSION", "-"], ["COMMENT", "-", "EXTENSION"]):
            for i in range(len(words) - len(marker)):
                if words[i : i + len(marker)] == marker and words[i + len(marker)] in names:
                    return True
        return False

    return "".join(line for line in toc.splitlines(keepends=True) if not creates_or_comments(line))


# Ephemeral cluster tuning: crash safety is irrelevant for a throwaway cluster, so skip
# fsync/WAL overhead and give parallel restores room to build indexes quickly.
_EPHEMERAL_PG_OPTIONS = (
    "fsync=off",
    "full_page_writes=off",
    "synchronous_commit=off",
    "wal_level=minimal",
    "max_wal_senders=0",
    "autovacuum=off",
    "maintenance_work_mem=128MB",
    "shared_buffers=256MB",
    "max_wal_size=4GB",
)

# Ceiling on parallel pg_dump / pg_restore workers, the CPU count deciding below it. Each
# pg_dump worker holds a connection on the host server, shared with the user's Odoo
# instances, and beyond ~8 workers an Odoo restore is bound by its few largest tables.
_MAX_CLONE_JOBS = 8


class PostgresSandbox(OdevFrameworkMixin):
    """Manages an ephemeral PostgreSQL sandbox database."""

    @classmethod
    def cleanup_orphans(cls) -> None:
        """Reap leftover ephemeral postgres clusters and tmp dirs from previous
        crashed `odev ai` runs.

        Each ephemeral cluster writes a `postmaster.pid` file into its data
        dir. If a previous run was Ctrl+C'd or otherwise terminated abnormally,
        the postgres backend may still be running and several `odev-ai-*`
        directories may linger in `/tmp` / `$TMPDIR`. This routine kills the
        postgres process group (when applicable) and removes the dirs. Only
        dirs older than `_ORPHAN_MIN_AGE_SECONDS` are touched to avoid racing
        with a concurrently-running `odev ai`, and dirs a live run still holds
        (see `claim_dirs`) are skipped whatever their age: a session that has
        run longer than that threshold is not an orphan.
        """
        cutoff = time.time() - _ORPHAN_MIN_AGE_SECONDS
        seen: set[Path] = set()
        for d in cls._scan_dirs():
            try:
                resolved = d.resolve()
            except OSError:
                continue
            if resolved in seen or not resolved.is_dir():
                continue
            seen.add(resolved)
            try:
                entries = list(resolved.iterdir())
            except OSError:
                continue
            for entry in entries:
                if not entry.is_dir() or not entry.name.startswith(_ORPHAN_DIR_PREFIX):
                    continue
                try:
                    if entry.stat().st_mtime > cutoff:
                        continue
                except OSError:
                    continue
                if cls._is_claimed(entry):
                    continue
                cls._reap_orphan_dir(entry)

    @staticmethod
    def _scan_dirs() -> list[Path]:
        """Return the temporary roots `odev ai` may have created its dirs in."""
        scan_dirs: list[Path] = []
        if v := os.environ.get("TMPDIR"):
            scan_dirs.append(Path(v))
        scan_dirs.extend([Path("/tmp"), Path(tempfile.gettempdir())])  # noqa: S108 - where odev may have made its dirs
        return scan_dirs

    @staticmethod
    @contextlib.contextmanager
    def claim_dirs(*dirs: Path) -> Iterator[None]:
        """Mark a run's temporary dirs as in use for as long as the context lasts.

        Each dir is held under an exclusive `flock` that `cleanup_orphans` probes
        before reaping. The kernel drops the lock with the process, so the dirs of
        a run that crashed or was killed become reapable again on their own.
        """
        with contextlib.ExitStack() as stack:
            for directory in dirs:
                fd = os.open(directory, os.O_RDONLY)
                stack.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    @staticmethod
    def _is_claimed(directory: Path) -> bool:
        """Return whether a live `odev ai` run holds `directory` (see `claim_dirs`)."""
        try:
            fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(fd)
        return False

    @staticmethod
    def _is_postgres(pid: int) -> bool:
        """Return whether process `pid` is a postgres server, the only kind `_reap_orphan_dir` may kill."""
        comm = Path(f"/proc/{pid}/comm")
        try:
            name = comm.read_text().strip() if comm.exists() else ""
            if not name:
                name = subprocess.run(  # noqa: S603 - fixed system binary, numeric pid
                    ["ps", "-p", str(pid), "-o", "comm="],  # noqa: S607 - ps is on every PATH
                    capture_output=True,
                    text=True,
                    check=False,
                ).stdout.strip()
        except OSError:
            return False
        return Path(name).name in ("postgres", "postmaster")

    @staticmethod
    def _reap_orphan_dir(orphan: Path) -> None:
        """Kill the postgres process group anchored in `orphan` and rm the dir.

        Only a data dir (`odev-ai-pgdata-*`) holds a `postmaster.pid` worth reading: the other
        `odev-ai-*` dirs are the sandbox's own $HOME and /tmp, where the agent may leave one naming
        any process. Even there, the pid must still be a postgres server's.
        """
        pid_file = orphan / "postmaster.pid"
        if orphan.name.startswith(f"{_ORPHAN_DIR_PREFIX}pgdata-") and pid_file.exists():
            try:
                pid = int(pid_file.read_text().splitlines()[0].strip())
                if pid <= 1 or not PostgresSandbox._is_postgres(pid):
                    raise ValueError(f"pid {pid} is not a postgres server")
                # postgres normally heads its own process group via -k.
                # SIGTERM the group; SIGKILL on timeout.
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(os.getpgid(pid), signal.SIGTERM)
                for _ in range(25):
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.1)
                else:
                    with contextlib.suppress(ProcessLookupError, PermissionError):
                        os.killpg(os.getpgid(pid), signal.SIGKILL)
                logger.debug(f"Reaped orphan postgres at {orphan} (pid {pid})")
            except (ValueError, OSError) as e:
                logger.debug(f"Could not parse {pid_file}: {e}")
        try:
            shutil.rmtree(orphan)
        except OSError as e:
            logger.debug(f"Could not remove orphan dir {orphan}: {e}")

    def __init__(self, headless: bool = False):
        super().__init__()
        self.headless = headless

    def _get_pg_bin(self, name: str) -> str:
        """Find a PostgreSQL binary by name, trying standard paths if not in PATH."""
        bin_path = shutil.which(name)
        if bin_path:
            return bin_path

        for finder in (self._find_pg_bin_linux, self._find_pg_bin_macos):
            found = finder(name)
            if found:
                return found
        return name

    def _find_pg_bin_linux(self, name: str) -> str | None:
        """Look up `name` under standard Linux PostgreSQL install layouts."""
        psql_path = shutil.which("psql")
        if psql_path:
            with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
                out = subprocess.check_output([psql_path, "--version"], text=True)  # noqa: S603 - psql found on PATH, no shell
                match = re.search(r"\(PostgreSQL\)\s+(\d+)", out)
                if match:
                    candidate = Path(f"/usr/lib/postgresql/{match.group(1)}/bin/{name}")
                    if candidate.exists():
                        return str(candidate)

        base = Path("/usr/lib/postgresql")
        if not base.exists():
            return None
        versions: list[tuple[float, Path]] = []
        for d in base.iterdir():
            if d.is_dir():
                try:
                    versions.append((float(d.name), d))
                except ValueError:
                    continue
        for _, v_dir in sorted(versions, reverse=True):
            candidate = v_dir / "bin" / name
            if candidate.exists():
                return str(candidate)
        return None

    def _find_pg_bin_macos(self, name: str) -> str | None:
        """Look up `name` under standard macOS PostgreSQL install layouts."""
        for brew_base in (Path("/opt/homebrew/opt"), Path("/usr/local/opt")):
            if not brew_base.exists():
                continue
            try:
                pg_dirs = sorted(brew_base.glob("postgresql@*"), key=lambda p: p.name, reverse=True)
            except OSError:
                pg_dirs = []
            for d in pg_dirs:
                candidate = d / "bin" / name
                if candidate.exists():
                    return str(candidate)
            generic = brew_base / "postgresql" / "bin" / name
            if generic.exists():
                return str(generic)

        pgapp = Path("/Applications/Postgres.app/Contents/Versions")
        if pgapp.exists():
            try:
                versions = sorted(pgapp.iterdir(), key=lambda p: p.name, reverse=True)
            except OSError:
                versions = []
            for v in versions:
                candidate = v / "bin" / name
                if candidate.exists():
                    return str(candidate)
        return None

    def setup(
        self,
        database: str | None,
        proxy_dir: Path,
        pg_data_dir: Path,
        ephemeral: bool = True,
    ) -> subprocess.Popen | None:
        """Initialize an ephemeral PostgreSQL cluster (and optionally clone a host DB).

        The caller (an `AgentCLI` / `Sandbox` backend) is responsible for exposing
        `proxy_dir` to the sandboxed process — for bwrap that means a `--bind`
        onto `/var/run/postgresql`; for sandbox-exec it means allowlisting
        `proxy_dir` and pointing `PGHOST` at it.
        """
        if not ephemeral:
            return None

        host_socket_dir = self._host_socket_dir()

        pg_process = self._start_ephemeral_postgres(proxy_dir, pg_data_dir)
        if pg_process and database and host_socket_dir is not None:
            cloned = self._clone_host_database(database, host_socket_dir, proxy_dir)
            if not cloned:
                logger.info(
                    f"Host database {database!r} not found or could not be cloned; "
                    "the AI agent will initialize it as needed."
                )
        if pg_process and not self._lock_bootstrap_superuser(proxy_dir):
            logger.error("The ephemeral PostgreSQL cluster could not be secured: the agent runs without it.")
            self._stop(pg_process)
            return None
        return pg_process

    def _lock_bootstrap_superuser(self, socket_dir: Path) -> bool:
        """Forbid any new login as the bootstrap superuser, once the cluster is set up.

        The cluster trusts every local connection and its socket is the sandbox's: a superuser
        login there could run programs (`COPY ... TO PROGRAM`) as the postgres process, which runs
        on the host, outside the sandbox. The superuser is needed only to set the cluster up, so it
        is locked before the agent starts; the agent's own role is unaffected.
        """
        try:
            subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                [
                    self._get_pg_bin("psql"),
                    "-h",
                    str(socket_dir),
                    "-p",
                    "5432",
                    "-U",
                    _BOOTSTRAP_SUPERUSER,
                    "-d",
                    "postgres",
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-c",
                    f'ALTER ROLE "{_BOOTSTRAP_SUPERUSER}" NOLOGIN;',
                ],
                check=True,
                capture_output=True,
            )
        except Exception as e:  # noqa: BLE001 - reported, the caller then stops the cluster
            logger.debug(f"Could not lock the bootstrap superuser: {e}")
            return False
        else:
            return True

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        """Kill the ephemeral postgres and its backends (it heads its own process group)."""
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)

    @staticmethod
    def _host_socket_dir() -> Path | None:
        """Return the directory holding the host PostgreSQL's unix socket, if it has one."""
        candidates = [
            Path("/var/run/postgresql"),  # Linux package default
            Path("/tmp"),  # noqa: S108 - Homebrew default on macOS
            Path("/private/tmp"),
        ]
        return next((p for p in candidates if p.exists() and any(p.glob(".s.PGSQL.*"))), None)

    @staticmethod
    def default_keep_name(database: str) -> str:
        """Return where `--keep-db` saves `database` when it is given no name.

        `<database>-ai`, or `database` itself when it already is such a copy: a session started
        on the database kept by an earlier one saves back over it instead of adding a copy of
        the copy.
        """
        return database if database.endswith("-ai") else f"{database}-ai"

    def keeper(self, database: str, name: str, ephemeral_socket_dir: Path) -> Callable[[], None]:
        """Return the callable saving the session's `database` as `name` on the host when run.

        An empty `name` stands for `default_keep_name(database)`.
        """
        return lambda: self.keep_database(database, name or self.default_keep_name(database), ephemeral_socket_dir)

    def keep_database(self, database: str, name: str, ephemeral_socket_dir: Path) -> bool:
        """Copy `database` of the ephemeral cluster into the host database `name`, replacing it.

        Replacing is the point: each session saving to the same name keeps one database up to
        date instead of piling up a dated copy per run. The copy is restored under a temporary
        name first and only takes `name`'s place once complete, so a failed dump or restore
        leaves the database there as it was. The filestore (attachments) is not copied.
        """
        host_socket_dir = self._host_socket_dir()
        if host_socket_dir is None:
            logger.warning("No host PostgreSQL socket found: the database of the session is not kept.")
            return False
        if not _DB_NAME.fullmatch(name):
            logger.warning(f"{name!r} is not a database name odev can keep the session's database under.")
            return False

        user = Path.home().name
        port = self._host_port(host_socket_dir)
        staging = f"{_KEEP_STAGING_PREFIX}{os.getpid()}"
        if not self._create_database(host_socket_dir, user, staging, port=port):
            return False
        error = self._restore_into_host(database, ephemeral_socket_dir, host_socket_dir, port, user, staging)
        if error is not None:
            logger.warning(f"Could not keep {database!r} as {name!r}: {error}")
            self._drop_database(host_socket_dir, user, staging, port=port)
            return False
        return self._swap_in(host_socket_dir, port, user, staging, name)

    def _restore_into_host(  # noqa: PLR0913 - both ends of the copy
        self, database: str, ephemeral_socket_dir: Path, host_socket_dir: Path, port: str, user: str, target: str
    ) -> str | None:
        """Copy `database` of the ephemeral cluster into the empty host database `target`.

        Return None on success, else what went wrong.

        The agent filled that database: a function, trigger, default value or view it holds runs,
        later, as whoever uses the database. With a superuser host role (the usual one) that would
        give the agent's SQL the superuser's powers on the host (`COPY ... TO PROGRAM`,
        `lo_export`...), outside the sandbox. Then the copy is restored by `_KEEPER`, a role without
        any right, which keeps owning what it restored; every function becomes SECURITY DEFINER,
        so it runs as that role whoever calls it, and a copy still depending on a function only a
        superuser may run is refused. The database itself goes to `user`, who can use, rename or
        drop it as any other.
        """
        superuser = self._host_query(
            host_socket_dir, port, "postgres", "SELECT rolsuper FROM pg_roles WHERE rolname = current_user"
        )
        guarded = superuser == "t"
        if guarded and (error := self._prepare_keeper(host_socket_dir, port, target)):
            return error
        vector = self._ephemeral_has_vector(ephemeral_socket_dir, user, database)
        if (
            vector
            and self._host_query(
                host_socket_dir, port, target, "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public"
            )
            is None
        ):
            return "pgvector could not be enabled in the copy"
        if error := self._dump_and_restore(
            database, ephemeral_socket_dir, host_socket_dir, port, user, target, guarded
        ):
            return error
        if guarded:
            if error := self._defuse(host_socket_dir, port, target):
                return error
            if (
                self._host_query(host_socket_dir, port, "postgres", f'ALTER DATABASE "{target}" OWNER TO CURRENT_USER')
                is None
            ):
                return "the copy could not be given to the current user"
        return None

    def _host_query(self, socket_dir: Path, port: str, database: str, sql: str) -> str | None:
        """Run `sql` on the host PostgreSQL as the current user; return its output, None on error."""
        result = subprocess.run(  # noqa: S603 - local psql binary, statements built by odev
            [
                self._get_pg_bin("psql"),
                "-X",
                "-h",
                str(socket_dir),
                "-p",
                port,
                "-d",
                database,
                "-v",
                "ON_ERROR_STOP=1",
                "-tAq",
                "-c",
                sql,
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            logger.debug(f"Host query failed: {result.stderr.decode().strip()}")
            return None
        return result.stdout.decode().strip()

    def _prepare_keeper(self, host_socket_dir: Path, port: str, target: str) -> str | None:
        """Make sure `_KEEPER` exists without any right, and give it `target` to restore into."""
        exists = self._host_query(
            host_socket_dir, port, "postgres", f"SELECT 1 FROM pg_roles WHERE rolname = '{_KEEPER}'"
        )
        if (
            exists == ""
            and self._host_query(host_socket_dir, port, "postgres", f'CREATE ROLE "{_KEEPER}" NOLOGIN') is None
        ):
            return f"the role {_KEEPER} could not be created"
        powerful = self._host_query(
            host_socket_dir,
            port,
            "postgres",
            "SELECT rolsuper OR rolcreaterole OR rolcreatedb OR rolbypassrls OR rolreplication OR rolcanlogin"
            " OR EXISTS (SELECT 1 FROM pg_auth_members m WHERE m.member = r.oid)"
            f" FROM pg_roles r WHERE rolname = '{_KEEPER}'",
        )
        if powerful != "f":
            return f"the role {_KEEPER} has rights it must not have: give it none, or drop it"
        if (
            self._host_query(host_socket_dir, port, "postgres", f'ALTER DATABASE "{target}" OWNER TO "{_KEEPER}"')
            is None
        ):
            return f"the copy could not be given to {_KEEPER}"
        return None

    def _ephemeral_has_vector(self, ephemeral_socket_dir: Path, user: str, database: str) -> bool:
        """Whether the session's database uses pgvector, which only a superuser may enable in the copy."""
        result = subprocess.run(  # noqa: S603 - local psql binary, fixed statement
            [
                self._get_pg_bin("psql"),
                "-X",
                "-h",
                str(ephemeral_socket_dir),
                "-p",
                "5432",
                "-U",
                user,
                "-d",
                database,
                "-tAc",
                "SELECT 1 FROM pg_extension WHERE extname = 'vector'",
            ],
            capture_output=True,
            check=False,
        )
        return result.stdout.strip() == b"1"

    def _dump_and_restore(  # noqa: PLR0913 - both ends of the copy
        self,
        database: str,
        ephemeral_socket_dir: Path,
        host_socket_dir: Path,
        port: str,
        user: str,
        target: str,
        guarded: bool,
    ) -> str | None:
        """Dump `database` (custom format, never SQL text run by psql) and restore it into `target`.

        The extensions `target` already has are left out of the restore: `_KEEPER` may not create
        nor comment them.
        """
        with tempfile.TemporaryDirectory(prefix=_ORPHAN_DIR_PREFIX) as work:
            archive, listing = Path(work) / "dump", Path(work) / "list"
            dump = subprocess.run(  # noqa: S603 - validated database name and local pg_dump binary
                [
                    self._get_pg_bin("pg_dump"),
                    "-h",
                    str(ephemeral_socket_dir),
                    "-p",
                    "5432",
                    "-U",
                    user,
                    "-d",
                    database,
                    "-Fc",
                    "--no-owner",
                    "--no-privileges",
                    "-f",
                    str(archive),
                ],
                capture_output=True,
                check=False,
            )
            if dump.returncode != 0:
                return dump.stderr.decode().strip()
            toc = subprocess.run(  # noqa: S603 - local pg_restore binary
                [self._get_pg_bin("pg_restore"), "-l", str(archive)], capture_output=True, check=False
            )
            present = (
                self._host_query(host_socket_dir, port, target, "SELECT string_agg(extname, ' ') FROM pg_extension")
                or ""
            ).split()
            listing.write_text(_without_extensions(toc.stdout.decode(), present))
            restore = subprocess.run(  # noqa: S603 - validated database name and local pg_restore binary
                [
                    self._get_pg_bin("pg_restore"),
                    "-h",
                    str(host_socket_dir),
                    "-p",
                    port,
                    "-d",
                    target,
                    "--no-owner",
                    "--no-privileges",
                    "--exit-on-error",
                    *(["--role", _KEEPER] if guarded else []),
                    "-L",
                    str(listing),
                    str(archive),
                ],
                capture_output=True,
                check=False,
            )
            if restore.returncode != 0:
                return restore.stderr.decode().strip()
        return None

    def _defuse(self, host_socket_dir: Path, port: str, target: str) -> str | None:
        """Make what `_KEEPER` restored in `target` run as `_KEEPER` only; refuse what would not."""
        if self._host_query(host_socket_dir, port, target, _DEFUSE_SQL) is None:
            return "the functions of the copy could not be made to run without rights"
        unsafe = self._host_query(host_socket_dir, port, target, _UNSAFE_REFERENCES_SQL)
        if unsafe is None:
            return "the copy could not be checked"
        if unsafe:
            return (
                f"it calls functions only a superuser may run ({unsafe.replace(chr(10), ', ')}): "
                "kept, they would run with your PostgreSQL rights outside the sandbox"
            )
        return None

    def _swap_in(self, host_socket_dir: Path, port: str, user: str, staging: str, name: str) -> bool:
        """Give the complete copy `staging` the name `name`, dropping the database it replaces.

        An Odoo server still connected to that database is disconnected (`WITH (FORCE)`): the
        developer asked for it to be replaced. When it cannot be dropped all the same, the copy
        is kept next to it under a dated name rather than lost.
        """
        replaced = self._host_database_exists(host_socket_dir, port, name)
        if replaced:
            error = self._host_sql(host_socket_dir, port, user, f'DROP DATABASE "{name}" WITH (FORCE);')
            if error is not None:
                dated = f"{name[:47]}-{datetime.now():%Y%m%d-%H%M%S}"
                logger.warning(f"Could not replace {name!r} ({error}): the session's database is kept as {dated!r}.")
                name, replaced = dated, False
        error = self._host_sql(host_socket_dir, port, user, f'ALTER DATABASE "{staging}" RENAME TO "{name}";')
        if error is not None:
            logger.warning(f"The session's database is kept as {staging!r}, it could not be renamed {name!r}: {error}")
            return False
        verb = "saved over" if replaced else "kept as"
        logger.info(f"Database of the session {verb} {name!r} (`odev ai {name}` to go on with it).")
        return True

    def _host_sql(self, socket_dir: Path, port: str, user: str, statement: str) -> str | None:
        """Run `statement` on the host PostgreSQL; return None on success, else its error."""
        result = subprocess.run(  # noqa: S603 - validated database names and local psql binary
            [
                self._get_pg_bin("psql"),
                "-h",
                str(socket_dir),
                "-p",
                port,
                "-U",
                user,
                "-d",
                "postgres",
                "-c",
                statement,
            ],
            capture_output=True,
            check=False,
        )
        return None if result.returncode == 0 else result.stderr.decode().strip()

    def _drop_database(self, socket_dir: Path, user: str, database: str, port: str = "5432") -> None:
        """Best-effort cleanup of a host database a failed restore leaves half-filled."""
        self._host_sql(socket_dir, port, user, f'DROP DATABASE IF EXISTS "{database}";')

    @staticmethod
    def _host_port(host_socket_dir: Path) -> str:
        """Return the port of the host PostgreSQL, read from the name of its socket."""
        socket = next(host_socket_dir.glob(".s.PGSQL.*"), None)
        return socket.name.rsplit(".", 1)[-1] if socket else "5432"

    def _host_database_exists(self, host_socket_dir: Path, port: str, name: str) -> bool:
        """Return whether the host PostgreSQL already has a database called `name`."""
        result = subprocess.run(  # noqa: S603 - validated database name and local psql binary
            [
                self._get_pg_bin("psql"),
                "-h",
                str(host_socket_dir),
                "-p",
                port,
                "-d",
                "postgres",
                "-tAc",
                f"SELECT 1 FROM pg_database WHERE datname = '{name}'",
            ],
            capture_output=True,
            check=False,
        )
        return result.stdout.strip() == b"1"

    @staticmethod
    def _parallel_jobs() -> int:
        """Number of parallel workers for `pg_dump` / `pg_restore`.

        Counts the CPUs this process may use (cgroup / affinity limits included on
        Python 3.13+), capped by `_MAX_CLONE_JOBS`. `cpu_count()` may return None.
        """
        cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        return min(cpus, _MAX_CLONE_JOBS)

    def _clone_host_database(self, database: str, host_socket_dir: Path, ephemeral_socket_dir: Path) -> bool:
        """Clone a host database into the ephemeral cluster.

        Uses odev's LocalDatabase to verify the source exists and is an Odoo
        database before cloning. If not, the cluster is left empty so the AI
        agent can initialize the database itself via its Odoo skill.
        """
        from odev.common.databases.local import LocalDatabase  # noqa: PLC0415

        db = LocalDatabase(database)
        if not db.exists:
            logger.debug(f"Host database {database!r} does not exist, skipping clone.")
            return False
        if not db.is_odoo:
            logger.debug(f"Host database {database!r} is not an Odoo database, skipping clone.")
            return False

        user = Path.home().name
        logger.info(f"Cloning host database {database!r} into ephemeral cluster...")
        self._create_database(ephemeral_socket_dir, user, database)
        # Before the restore: the dump's own CREATE EXTENSION would be refused to the agent's role.
        self._enable_vector(ephemeral_socket_dir, database)
        return self._copy_database_parallel(database, host_socket_dir, ephemeral_socket_dir, user)

    def _copy_database_parallel(
        self, database: str, host_socket_dir: Path, ephemeral_socket_dir: Path, user: str
    ) -> bool:
        """Dump `database` from the host and restore it into the ephemeral cluster in parallel."""
        jobs = str(self._parallel_jobs())
        try:
            with tempfile.TemporaryDirectory(prefix=_ORPHAN_DIR_PREFIX) as dump_root:
                dump_dir = Path(dump_root) / "dump"
                dump = subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                    [
                        self._get_pg_bin("pg_dump"),
                        "-h",
                        str(host_socket_dir),
                        "-d",
                        database,
                        "-Fd",
                        "-Z",
                        "0",
                        "-j",
                        jobs,
                        "--no-owner",
                        "--no-privileges",
                        "-f",
                        str(dump_dir),
                    ],
                    capture_output=True,
                    check=False,
                )
                if dump.returncode != 0:
                    logger.warning(f"Failed to dump {database!r} from host: {dump.stderr.decode().strip()}")
                    return False

                restore = subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                    [
                        self._get_pg_bin("pg_restore"),
                        "-h",
                        str(ephemeral_socket_dir),
                        "-p",
                        "5432",
                        "-U",
                        user,
                        "-d",
                        database,
                        "-j",
                        jobs,
                        "--no-owner",
                        "--no-privileges",
                        str(dump_dir),
                    ],
                    capture_output=True,
                    check=False,
                )
                if restore.returncode != 0:
                    stderr = restore.stderr.decode().strip()
                    # pg_restore exits 1 even when only benign non-fatal errors occurred
                    # (e.g. COMMENT ON EXTENSION owned by superuser). Only fail when it
                    # aborted before completing the restore.
                    if "errors ignored on restore:" not in stderr:
                        logger.warning(f"Failed to restore {database!r} into ephemeral cluster: {stderr}")
                        return False
                    logger.debug(f"Non-fatal warnings while restoring {database!r}: {stderr}")

        except Exception as e:  # noqa: BLE001 - a failed clone leaves the agent an empty database to initialize
            logger.debug(f"Failed to clone host database {database!r}: {e}")
            return False
        else:
            logger.info(f"Database {database!r} successfully cloned.")
            return True

    def _create_database(self, socket_dir: Path, user: str, database: str, port: str = "5432") -> bool:
        """Create a database in the ephemeral cluster."""
        try:
            subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                [
                    self._get_pg_bin("psql"),
                    "-h",
                    str(socket_dir),
                    "-p",
                    port,
                    "-U",
                    user,
                    "-d",
                    "postgres",
                    "-c",
                    f"CREATE DATABASE \"{database}\" ENCODING 'UTF8' TEMPLATE template0;",
                ],
                check=True,
                capture_output=True,
            )
        except Exception as e:  # noqa: BLE001 - reported, the caller carries on without it
            logger.warning(f"Database {database!r} creation failed: {e}")
            return False
        else:
            return True

    def _bootstrap_cluster(self, socket_dir: Path, user: str) -> bool:
        """Create the host user's non-superuser login role and default databases in one psql call.

        Odoo connects to the cluster as `user` and refuses to run if it is a
        superuser, so the role is NOSUPERUSER; CREATEDB lets the agent still create
        more databases through it. The bootstrap role stays the cluster's only
        superuser, used solely for administration — its name (`odev`) is chosen so
        it never collides with the host user, hence no special case here.
        """
        sql = (
            f'CREATE ROLE "{user}" WITH LOGIN CREATEDB;\n'
            f'CREATE DATABASE "{user}" OWNER "{user}" ENCODING \'UTF8\' TEMPLATE template0;\n'
            f'CREATE DATABASE "odev" OWNER "{user}" ENCODING \'UTF8\' TEMPLATE template0;\n'
        )
        try:
            subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                [
                    self._get_pg_bin("psql"),
                    "-h",
                    str(socket_dir),
                    "-p",
                    "5432",
                    "-U",
                    _BOOTSTRAP_SUPERUSER,
                    "-d",
                    "postgres",
                    "-v",
                    "ON_ERROR_STOP=1",
                ],
                input=sql.encode(),
                check=True,
                capture_output=True,
            )
        except Exception as e:  # noqa: BLE001 - reported, the caller carries on without it
            logger.warning(f"Could not bootstrap ephemeral cluster for {user!r}: {e}")
            return False
        else:
            return True

    def _enable_vector(self, socket_dir: Path, database: str) -> bool:
        """Enable pgvector in ``database`` as the bootstrap superuser.

        Every database odev creates enables `vector`, which only a superuser may do (it is not a
        trusted extension), so the agent's NOSUPERUSER role could never create one. Enabled here
        in `template1`, the template odev copies, it is there in every new database and odev's
        `CREATE EXTENSION IF NOT EXISTS` has nothing left to do. The role gains no privilege.
        Without pgvector on the host this fails quietly: odev then says what to install.
        """
        try:
            subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                [
                    self._get_pg_bin("psql"),
                    "-h",
                    str(socket_dir),
                    "-p",
                    "5432",
                    "-U",
                    _BOOTSTRAP_SUPERUSER,
                    "-d",
                    database,
                    "-v",
                    "ON_ERROR_STOP=1",
                    "-c",
                    "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;",
                ],
                check=True,
                capture_output=True,
            )
        except Exception as e:  # noqa: BLE001 - odev reports the missing extension itself
            logger.debug(f"Could not enable pgvector in {database!r}: {e}")
            return False
        else:
            return True

    def _run_initdb(self, target_dir: Path) -> None:
        """Run `initdb` into `target_dir` with the ephemeral cluster's bootstrap settings."""
        subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
            [
                self._get_pg_bin("initdb"),
                "-D",
                str(target_dir),
                "--nosync",
                "-U",
                _BOOTSTRAP_SUPERUSER,
                "--auth=trust",
                "--encoding=UTF8",
                "--locale=C",
            ],
            check=True,
            capture_output=True,
        )

    def _start_ephemeral_postgres(self, socket_dir: Path, data_dir: Path) -> subprocess.Popen | None:
        """Initialize and start an ephemeral PostgreSQL cluster."""
        try:
            if not self.headless:
                logger.info(f"Initializing ephemeral PostgreSQL cluster in {data_dir}")
            # The cluster's bootstrap superuser is `odev` (a name no host user has);
            # the host user gets a separate NOSUPERUSER role below. Odoo refuses to
            # run as a superuser, so it must connect as that non-privileged role, not
            # as the bootstrap one.
            user = Path.home().name
            self._run_initdb(data_dir)

            # Start postgres listening ONLY on unix socket in socket_dir.
            # `start_new_session=True` makes the postgres backend its own
            # process group leader so we can kill the whole tree on cleanup
            # via os.killpg() (postgres forks worker backends that survive a
            # plain SIGTERM to the leader otherwise).
            pg_cmd = [
                self._get_pg_bin("postgres"),
                "-D",
                str(data_dir),
                "-k",
                str(socket_dir),
                "-h",
                "",
                "-p",
                "5432",
            ]
            for opt in _EPHEMERAL_PG_OPTIONS:
                pg_cmd.extend(["-c", opt])

            process = subprocess.Popen(  # noqa: S603 - argv of PostgreSQL binaries, no shell
                pg_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

            # Wait for socket to be ready
            socket_path = socket_dir / ".s.PGSQL.5432"
            retries = 80
            while not socket_path.exists() and retries > 0:
                time.sleep(0.05)
                retries -= 1
                if process.poll() is not None:
                    logger.error("Ephemeral PostgreSQL failed to start")
                    return None

            if not socket_path.exists():
                logger.error("Timed out waiting for ephemeral PostgreSQL socket")
                process.terminate()
                return None

            # Give the host user a NOSUPERUSER / CREATEDB login role so Odoo, which
            # connects as it, is not a superuser, and create its default databases.
            self._bootstrap_cluster(socket_dir, user)
            self._enable_vector(socket_dir, "template1")

        except Exception as e:  # noqa: BLE001 - the agent then runs without an ephemeral cluster
            logger.error(f"Failed to start ephemeral PostgreSQL: {e}")
            return None
        else:
            if not self.headless:
                logger.info("Ephemeral PostgreSQL cluster is ready")
            return process
