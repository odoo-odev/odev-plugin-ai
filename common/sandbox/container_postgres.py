"""The ephemeral PostgreSQL of the Apple container backend, whose agent is kept from the host it runs on.

The server runs on the host, and the microVM reaches it over TCP: with the trusted superuser `PostgresSandbox`
gives the agent, anything that reaches the port could run commands on the host, and the microVM would isolate
nothing. Here each connection needs a password, and the agent's role is not a superuser.
"""

import os
import re
import secrets
import subprocess
import tempfile
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from odev.common.logging import logging

from odev.plugins.odev_plugin_ai.common.postgres import _DB_NAME, PostgresSandbox


logger = logging.getLogger(__name__)

# How long the ephemeral cluster gets to accept connections. Its socket exists a little before it does.
_START_TIMEOUT_SECONDS = 10.0
_START_RETRY_INTERVAL = 0.1

# The superuser of the ephemeral cluster, for odev only: its password never enters the sandbox. The server
# runs on the host, where a superuser can run any command (`COPY ... TO PROGRAM`) and read any file.
_ADMIN_ROLE = "odev_admin"

# The extensions of a database, one `name|schema` per line, and those only a superuser may create.
_EXTENSIONS_QUERY = (
    "SELECT extname, nspname FROM pg_catalog.pg_extension JOIN pg_catalog.pg_namespace namespace "
    "ON namespace.oid = extnamespace"
)
_UNTRUSTED_EXTENSIONS_QUERY = (
    "SELECT available.name FROM pg_available_extensions available JOIN pg_available_extension_versions version "
    "ON version.name = available.name AND version.version = available.default_version "
    "WHERE version.superuser AND NOT version.trusted"
)

# Owns what is restored in a kept database of the host. Replaying a dump runs code found in it, such as the
# query of a materialized view, and so do later refreshes and the autovacuum, with the rights of the owner.
_KEEP_ROLE = "odev_ai_keep"

# Whether a role may run commands or reach files on the server, itself or through a role it is a member of.
_PRIVILEGED_ROLE_QUERY = (
    "SELECT bool_or(rolsuper OR rolname IN "
    "('pg_execute_server_program', 'pg_read_server_files', 'pg_write_server_files')) "
    "FROM pg_catalog.pg_roles WHERE pg_has_role({}, oid, 'MEMBER')"
)

_RESTORE_ERROR_COUNT = re.compile(r"errors ignored on restore: (\d+)")
_RESTORE_FAILED_COMMAND = re.compile(r"^Command was: (.*)$", re.MULTILINE)


class ContainerPostgresSandbox(PostgresSandbox):
    """An ephemeral cluster asking for passwords, whose superuser is out of the agent's reach."""

    def __init__(self, headless: bool = False):
        super().__init__(headless=headless)
        self._admin_password = secrets.token_urlsafe(32)
        self.agent_password = secrets.token_urlsafe(32)
        """Password of the role handed to the agent, which is named after the host user."""
        self._incomplete_clone: str | None = None
        """The database whose clone lacks a part of the original, and must not replace a complete one."""

        self._empty_databases: set[str] = set()
        """The databases created with the cluster, that a clone may fill."""
        self._cloned_extensions: str = ""
        """The extensions of the original of the clone, from `_EXTENSIONS_QUERY`."""

    def _admin_env(self) -> dict[str, str]:
        """Return the environment of a host client connecting to the ephemeral cluster as its superuser."""
        return {**os.environ, "PGPASSWORD": self._admin_password}

    def keep_database(self, database: str, name: str, ephemeral_socket_dir: Path) -> bool:
        """Save `database` on the host as `name`, or next to it when its clone was incomplete."""
        host_socket_dir = self._host_socket_dir()
        if (
            database == self._incomplete_clone
            and host_socket_dir is not None
            and _DB_NAME.fullmatch(name)
            and self._host_database_exists(host_socket_dir, self._host_port(host_socket_dir), name)
        ):
            replaced, name = name, f"{name[:47]}-{datetime.now():%Y%m%d-%H%M%S}"
            logger.warning(f"The clone was incomplete: {replaced!r} is not replaced, {name!r} is created next to it.")
        return super().keep_database(database, name, ephemeral_socket_dir)

    def _restore_into_host(  # noqa: PLR0913 - both ends of the copy
        self, database: str, ephemeral_socket_dir: Path, host_socket_dir: Path, port: str, user: str, target: str
    ) -> str | None:
        """Pipe `database` of the ephemeral cluster into the empty host database `target`.

        What the agent left in the database runs as it is restored: never as a superuser of the host, who could
        run any command there. If it cannot be restored otherwise, it is saved in a file instead.

        Return None on success, else what went wrong.
        """
        privileged = self._host_query(host_socket_dir, port, _PRIVILEGED_ROLE_QUERY.format(self._quote_literal(user)))
        # Anything but a clear "no", such as a query that failed, is taken for a yes.
        if privileged == "f":
            restore_command = self._restore_command(str(host_socket_dir), port, user, target)
            return self._pipe_dump(
                self._keep_dump_command(database, ephemeral_socket_dir),
                self._admin_env(),
                restore_command,
                dict(os.environ),
            )

        error = self._restore_as_keep_role(database, ephemeral_socket_dir, host_socket_dir, port, user, target)
        if error is not None:
            return f"{error}\n{self._save_dump(database, ephemeral_socket_dir)}"
        return None

    def _keep_dump_command(self, database: str, ephemeral_socket_dir: Path) -> list[str]:
        """Return the command dumping `database` of the ephemeral cluster, as its superuser."""
        command = [self._get_pg_bin("pg_dump"), "-h", str(ephemeral_socket_dir), "-p", "5432", "-U", _ADMIN_ROLE]
        return [*command, "-d", database, "--format=custom", "--no-owner", "--no-privileges"]

    def _restore_as_keep_role(  # noqa: PLR0913 - both ends of the copy
        self, database: str, ephemeral_socket_dir: Path, host_socket_dir: Path, port: str, user: str, target: str
    ) -> str | None:
        """Restore `database` in `target` as a role of the host without any right; return None or what went wrong."""

        def run_as_user(target_database: str, statements: str) -> str | None:
            return self._run_sql(host_socket_dir, port, user, target_database, statements, dict(os.environ))

        password = secrets.token_urlsafe(32)
        quoted_target = self._quote_identifier(target)
        error = run_as_user(
            "postgres",
            f"""
            DO $$ BEGIN
                IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = '{_KEEP_ROLE}') THEN
                    CREATE ROLE {_KEEP_ROLE};
                END IF;
            END $$;
            ALTER ROLE {_KEEP_ROLE} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD '{password}';
            ALTER DATABASE {quoted_target} OWNER TO {_KEEP_ROLE};
            """,
        )
        if error is not None:
            return error

        # Only those of the original: the agent could make the list of its own database say anything.
        original = {line.partition("|")[0] for line in self._cloned_extensions.splitlines()}
        untrusted = set(self._host_query(host_socket_dir, port, _UNTRUSTED_EXTENSIONS_QUERY).split())
        may_fail = self._create_untrusted_extensions(
            self._ephemeral_query(ephemeral_socket_dir, database, _EXTENSIONS_QUERY),
            "\n".join(original & untrusted),
            _KEEP_ROLE,
            lambda statement: run_as_user(target, statement),
        )
        error = self._pipe_dump(
            self._keep_dump_command(database, ephemeral_socket_dir),
            self._admin_env(),
            self._restore_command(str(host_socket_dir), port, _KEEP_ROLE, target),
            {**os.environ, "PGPASSWORD": password},
            may_fail,
        )
        if error is not None:
            return error

        # The database alone, not its content: Odoo only lists the databases its own role owns.
        return run_as_user("postgres", f"ALTER DATABASE {quoted_target} OWNER TO {self._quote_identifier(user)};")

    def _save_dump(self, database: str, ephemeral_socket_dir: Path) -> str:
        """Save `database` in a file, as the ephemeral cluster is about to be deleted; return what became of it."""
        directory = self.odev.home_path / "playground"
        dump_file = directory / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', database)}-{datetime.now():%Y%m%d-%H%M%S}.dump"
        try:
            directory.mkdir(parents=True, exist_ok=True)
            # Private before anything is written in it: it holds the data of the database.
            dump_file.touch(mode=0o600)
            result = subprocess.run(  # noqa: S603 - validated database name and local pg_dump binary
                [*self._keep_dump_command(database, ephemeral_socket_dir), "-f", str(dump_file)],
                capture_output=True,
                text=True,
                check=False,
                env=self._admin_env(),
            )
        except OSError as error:
            return f"It could not be saved in a file either: {error}"
        if result.returncode != 0:
            dump_file.unlink(missing_ok=True)
            return f"It could not be saved in a file either: {result.stderr.strip()}"
        return (
            f"It is saved in {dump_file}, for `pg_restore`. Restore it as a role that is not a superuser: "
            "what the agent wrote in the database runs with the rights of that role."
        )

    def _create_untrusted_extensions(
        self, listed: str, untrusted: str, owner: str, run_sql: Callable[[str], str | None]
    ) -> tuple[str, ...]:
        """Create, in the empty database a dump is about to be restored in, what only a superuser may create there.

        :param listed: The extensions of the original, from `_EXTENSIONS_QUERY`.
        :param untrusted: What the target server says of its own, from `_UNTRUSTED_EXTENSIONS_QUERY`.
        :param owner: The role restoring the dump, given the schemas created for the extensions.
        :param run_sql: Runs a statement in the target as a superuser, and returns its error if any.
        :return: How the commands of the dump begin that may fail because of what was created here: it creates
            the same schemas again, and comments on the extensions, which only their owner may do.
        """
        names = set(untrusted.split())
        extensions = [(name, schema) for name, _, schema in (line.partition("|") for line in listed.splitlines())]
        extensions = [(name, schema) for name, schema in extensions if name in names]
        schemas = {schema for _, schema in extensions} - {"public", "pg_catalog"}
        owner = self._quote_identifier(owner)
        steps = [
            (f"CREATE SCHEMA {self._quote_identifier(schema)} AUTHORIZATION {owner};", "CREATE SCHEMA {};", schema)
            for schema in sorted(schemas)
        ]
        # In the schema of the original, which the rest of the dump refers to.
        steps += [
            (
                f"CREATE EXTENSION {self._quote_identifier(name)} SCHEMA {self._quote_identifier(schema)};",
                "COMMENT ON EXTENSION {} IS ",
                name,
            )
            for name, schema in extensions
        ]
        may_fail: list[str] = []
        for statement, command, name in steps:
            if (error := run_sql(statement)) is not None:
                logger.warning(f"Could not prepare the extensions of the database: {error}")
                continue
            # A dump only quotes the names that need it.
            may_fail += [command.format(name), command.format(self._quote_identifier(name))]
        return tuple(may_fail)

    @staticmethod
    def _pipe_dump(
        dump_command: list[str],
        dump_env: dict[str, str],
        restore_command: list[str],
        restore_env: dict[str, str],
        may_fail: tuple[str, ...] = (),
    ) -> str | None:
        """Pipe a dump into `pg_restore`; return None on success, else what went wrong.

        `pg_restore` goes on after an error. Only those of the commands beginning as one of `may_fail` are
        harmless. It counts them all, but does not name the command of some, such as a failed `COPY`: these
        are told from the difference.
        """
        dump = subprocess.Popen(  # noqa: S603 - validated database name and local pg_dump binary
            dump_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dump_env
        )
        restore = subprocess.Popen(  # noqa: S603 - validated database name and local pg_restore binary
            restore_command,
            stdin=dump.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            # The count is read from its messages, which are translated.
            env={**restore_env, "LC_ALL": "C"},
        )
        dump.stdout.close()
        _, restore_output = restore.communicate()
        dump_error = dump.stderr.read().decode(errors="replace").strip()
        dump.wait()
        restore_error = restore_output.decode(errors="replace").strip()
        if dump.returncode != 0:
            return dump_error or restore_error
        if restore.returncode == 0:
            return None
        count = _RESTORE_ERROR_COUNT.search(restore_error)
        failed = _RESTORE_FAILED_COMMAND.findall(restore_error)
        harmless = count and int(count.group(1)) == len(failed) and all(c.startswith(may_fail) for c in failed)
        return None if harmless else restore_error

    def _restore_command(self, host: str, port: str, role: str, target: str) -> list[str]:
        """Return the command restoring the dump it is given on stdin in `target`, as `role`."""
        command = [self._get_pg_bin("pg_restore"), "-w", "-h", host, "-p", port, "-U", role, "-d", target]
        return [*command, "--no-owner", "--no-privileges"]

    def _host_query(self, socket_dir: Path, port: str, query: str, database: str = "postgres") -> str:
        """Return what `query` gives on the host PostgreSQL, empty if it failed."""
        result = subprocess.run(  # noqa: S603 - fixed queries and local psql binary
            [self._get_pg_bin("psql"), "-h", str(socket_dir), "-p", port, "-d", database, "-tAc", query],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip()

    @staticmethod
    def _host_port(host_socket_dir: Path) -> str:
        """Return the port of the host PostgreSQL, read from the name of its socket."""
        # The socket has a `.lock` file next to it, under the same prefix.
        suffixes = (path.name.rsplit(".", 1)[-1] for path in host_socket_dir.glob(".s.PGSQL.*"))
        return next((suffix for suffix in suffixes if suffix.isdigit()), "5432")

    def _clone_host_database(self, database: str, host_socket_dir: Path, ephemeral_socket_dir: Path) -> bool:
        """Clone a host database into the ephemeral cluster.

        Uses odev's LocalDatabase to verify the source exists and is an Odoo
        database before cloning. If not, the cluster is left empty so the AI
        agent can initialize the database itself via its Odoo skill.
        """
        from odev.common.databases.local import LocalDatabase  # noqa: PLC0415 - as the class it extends

        db = LocalDatabase(database)
        if not db.exists:
            logger.debug(f"Host database {database!r} does not exist, skipping clone.")
            return False
        if not db.is_odoo:
            logger.debug(f"Host database {database!r} is not an Odoo database, skipping clone.")
            return False

        user = Path.home().name
        port = self._host_port(host_socket_dir)
        logger.info(f"Cloning host database {database!r} into ephemeral cluster...")
        # Empty until the agent starts, and named as the original may be.
        if database not in self._empty_databases and not self._create_owned_database(ephemeral_socket_dir, database):
            self._incomplete_clone = database
            return False

        try:
            self._cloned_extensions = self._host_query(host_socket_dir, port, _EXTENSIONS_QUERY, database=database)
            may_fail = self._create_untrusted_extensions(
                self._cloned_extensions,
                self._ephemeral_query(ephemeral_socket_dir, "postgres", _UNTRUSTED_EXTENSIONS_QUERY),
                user,
                lambda statement: self._ephemeral_sql(ephemeral_socket_dir, database, statement),
            )
            dump_command = [self._get_pg_bin("pg_dump"), "-h", str(host_socket_dir), "-p", port, "-d", database]
            error = self._pipe_dump(
                [*dump_command, "--format=custom", "--no-owner", "--no-privileges"],
                dict(os.environ),
                # As the agent's role, so that it owns what it is given. Not through `psql`, which would obey
                # the meta-commands found in a dump: a kept database holds names an agent chose.
                self._restore_command(str(ephemeral_socket_dir), "5432", user, database),
                {**os.environ, "PGPASSWORD": self.agent_password},
                may_fail,
            )
        except (OSError, subprocess.SubprocessError) as e:
            error = str(e)

        if error is not None:
            self._incomplete_clone = database
            logger.warning(f"The clone of {database!r} is incomplete, some of its content is missing:\n{error}")
            return False

        logger.info(f"Database {database!r} successfully cloned.")
        return True

    def _ephemeral_query(self, socket_dir: Path, database: str, query: str) -> str:
        """Return what `query` gives as the superuser of the ephemeral cluster, empty if it failed."""
        command = [self._get_pg_bin("psql"), "-h", str(socket_dir), "-p", "5432", "-U", _ADMIN_ROLE]
        result = subprocess.run(  # noqa: S603 - fixed queries and local psql binary
            [*command, "-d", database, "-tAc", query],
            capture_output=True,
            text=True,
            check=False,
            env=self._admin_env(),
        )
        return result.stdout.strip()

    def _ephemeral_sql(self, socket_dir: Path, database: str, statements: str) -> str | None:
        """Run `statements` as the superuser of the ephemeral cluster; return None on success, else its error."""
        return self._run_sql(socket_dir, "5432", _ADMIN_ROLE, database, statements, self._admin_env())

    def _run_sql(  # noqa: PLR0913 - the whole address of a database
        self, socket_dir: Path, port: str, role: str, database: str, statements: str, env: dict[str, str]
    ) -> str | None:
        """Run `statements` in a database; return None on success, else its error.

        They are passed on stdin, which unlike the command line is not visible in the process list.
        """
        command = [self._get_pg_bin("psql"), "-h", str(socket_dir), "-p", port, "-U", role, "-d", database]
        result = subprocess.run(  # noqa: S603 - local psql binary
            [*command, "-v", "ON_ERROR_STOP=1"],
            input=statements,
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        return None if result.returncode == 0 else result.stderr.strip()

    def _create_owned_database(self, socket_dir: Path, database: str) -> bool:
        """Create a database of the ephemeral cluster, owned by the agent's role."""
        name, owner = self._quote_identifier(database), self._quote_identifier(Path.home().name)
        error = self._ephemeral_sql(
            socket_dir, "postgres", f"CREATE DATABASE {name} OWNER {owner} ENCODING 'UTF8' TEMPLATE template0;"
        )
        if error is not None:
            logger.warning(f"Database {database!r} creation failed: {error}")
        return error is None

    @staticmethod
    def _quote_identifier(name: str) -> str:
        """Quote `name` for use as an SQL identifier."""
        doubled = name.replace('"', '""')
        return f'"{doubled}"'

    @staticmethod
    def _quote_literal(value: str) -> str:
        """Quote `value` for use as an SQL string."""
        doubled = value.replace("'", "''")
        return f"'{doubled}'"

    def _start_ephemeral_postgres(self, socket_dir: Path, data_dir: Path) -> subprocess.Popen | None:
        """Initialize and start an ephemeral PostgreSQL cluster."""
        process: subprocess.Popen | None = None
        try:
            if not self.headless:
                logger.info(f"Initializing ephemeral PostgreSQL cluster in {data_dir}")
            # The agent's role is the host user, so psql works without -U
            user = Path.home().name
            # A password on every connection: the socket is shared with the agent, who could otherwise
            # connect as the superuser. initdb only reads it from a file, created private.
            with tempfile.NamedTemporaryFile(mode="w", prefix="odev-ai-pwfile-") as password_file:
                password_file.write(f"{self._admin_password}\n")
                password_file.flush()
                subprocess.run(  # noqa: S603 - local initdb binary
                    [
                        self._get_pg_bin("initdb"),
                        "-D",
                        str(data_dir),
                        "--nosync",
                        "-U",
                        _ADMIN_ROLE,
                        "--auth=scram-sha-256",
                        f"--pwfile={password_file.name}",
                        "--encoding=UTF8",
                        "--locale=C",
                    ],
                    check=True,
                    capture_output=True,
                )

            # Start postgres listening ONLY on unix socket in socket_dir.
            # `start_new_session=True` makes the postgres backend its own
            # process group leader so we can kill the whole tree on cleanup
            # via os.killpg() (postgres forks worker backends that survive a
            # plain SIGTERM to the leader otherwise).
            process = subprocess.Popen(  # noqa: S603 - local postgres binary
                [
                    self._get_pg_bin("postgres"),
                    "-D",
                    str(data_dir),
                    "-k",
                    str(socket_dir),
                    "-h",
                    "",
                    "-p",
                    "5432",
                    "-c",
                    "fsync=off",
                    "-c",
                    "full_page_writes=off",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

            if (error := self._wait_until_ready(process, socket_dir)) is not None:
                logger.error(f"Ephemeral PostgreSQL failed to start: {error}")
                self._stop(process)
                return None

            role = self._quote_identifier(user)
            error = self._ephemeral_sql(
                socket_dir,
                "postgres",
                f"CREATE ROLE {role} LOGIN NOSUPERUSER CREATEDB PASSWORD '{self.agent_password}';",
            )
            if error is not None:
                logger.error(f"Could not create the database role of the agent: {error}")
                self._stop(process)
                return None

            for database in (user, "odev"):
                if self._create_owned_database(socket_dir, database):
                    self._empty_databases.add(database)

            if not self.headless:
                logger.info("Ephemeral PostgreSQL cluster is ready")
            return process
        except (OSError, subprocess.SubprocessError) as e:
            logger.error(f"Failed to start ephemeral PostgreSQL: {e}")
            if process is not None:
                self._stop(process)
            return None

    def _wait_until_ready(self, process: subprocess.Popen, socket_dir: Path) -> str | None:
        """Wait for the server to answer a query; return None once it does, else why it did not.

        Its socket is no sign of it: connections are refused for a moment after it was created.
        """
        deadline = time.monotonic() + _START_TIMEOUT_SECONDS
        while True:
            if process.poll() is not None:
                return f"the server exited with code {process.returncode}"
            error = self._ephemeral_sql(socket_dir, "postgres", "SELECT 1;")
            if error is None:
                return None
            if time.monotonic() >= deadline:
                return error
            time.sleep(_START_RETRY_INTERVAL)

    @staticmethod
    def _stop(process: subprocess.Popen) -> None:
        """Stop a server that is of no use, before its data directory is deleted."""
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
