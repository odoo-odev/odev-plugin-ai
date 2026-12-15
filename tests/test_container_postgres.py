"""The ephemeral PostgreSQL of the Apple container backend must give the agent no way to the host."""

import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.postgres import PostgresSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.apple_container import AppleContainerSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.bwrap import BwrapSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.container_postgres import ContainerPostgresSandbox
from odev.plugins.odev_plugin_ai.common.sandbox.seatbelt import SeatbeltSandbox


@pytest.mark.parametrize(
    ("backend", "postgres"),
    [
        (BwrapSandbox, PostgresSandbox),
        (SeatbeltSandbox, PostgresSandbox),
        (AppleContainerSandbox, ContainerPostgresSandbox),
    ],
)
def test_only_the_container_restricts_the_agent_role(backend, postgres):
    sandbox = backend.__new__(backend)
    sandbox.headless = True

    assert type(sandbox.create_postgres()) is postgres


@pytest.mark.parametrize(("incomplete", "expected"), [(None, "demo-ai"), ("demo", "demo-ai-")])
def test_an_incomplete_clone_never_replaces_a_kept_database(monkeypatch, tmp_path: Path, incomplete, expected):
    kept: list[str] = []
    monkeypatch.setattr(PostgresSandbox, "keep_database", lambda _self, _database, name, _dir: kept.append(name))
    monkeypatch.setattr(ContainerPostgresSandbox, "_host_socket_dir", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(ContainerPostgresSandbox, "_host_database_exists", lambda *_args: True)
    postgres = ContainerPostgresSandbox(headless=True)
    postgres._incomplete_clone = incomplete

    postgres.keeper("demo", "", tmp_path)()

    (name,) = kept
    assert name == expected if incomplete is None else name.startswith(expected)


def test_host_port_is_not_read_from_the_lock_file(tmp_path: Path):
    (tmp_path / ".s.PGSQL.5433.lock").touch()
    (tmp_path / ".s.PGSQL.5433").touch()

    assert ContainerPostgresSandbox._host_port(tmp_path) == "5433"


@pytest.fixture
def cluster():
    """A real ephemeral cluster, in directories shallow enough for a Unix socket path."""
    postgres = ContainerPostgresSandbox(headless=True)
    if not shutil.which(postgres._get_pg_bin("initdb")):
        pytest.skip("PostgreSQL server binaries are not installed")
    socket_dir, data_dir = (Path(tempfile.mkdtemp(prefix="odev-ai-test-")) for _ in range(2))
    process = postgres._start_ephemeral_postgres(socket_dir, data_dir)
    assert process is not None
    yield postgres, socket_dir
    process.terminate()
    process.wait(timeout=10)
    for directory in (socket_dir, data_dir):
        shutil.rmtree(directory, ignore_errors=True)


def _as(postgres: ContainerPostgresSandbox, socket_dir: Path, role: str, password: str, statement: str):
    command = [postgres._get_pg_bin("psql"), "-h", str(socket_dir), "-p", "5432", "-w", "-U", role]
    env = {**os.environ, "PGPASSWORD": password}
    return subprocess.run(  # noqa: S603 - local psql binary
        [*command, "-d", "odev", "-tAc", statement], capture_output=True, text=True, check=False, env=env
    )


def test_agent_role_cannot_reach_the_host(cluster):
    postgres, socket_dir = cluster
    agent = Path.home().name

    assert _as(postgres, socket_dir, agent, postgres.agent_password, "CREATE DATABASE made_by_agent").returncode == 0
    program = _as(postgres, socket_dir, agent, postgres.agent_password, "COPY (SELECT 1) TO PROGRAM 'true'")
    assert program.returncode != 0
    assert "external program" in program.stderr


def test_every_connection_needs_the_password_of_its_role(cluster):
    postgres, socket_dir = cluster

    assert _as(postgres, socket_dir, "odev_admin", "", "SELECT 1").returncode != 0
    assert _as(postgres, socket_dir, "odev_admin", postgres.agent_password, "SELECT 1").returncode != 0
    assert _as(postgres, socket_dir, Path.home().name, "", "SELECT 1").returncode != 0


@pytest.fixture
def host_cluster(cluster, monkeypatch: pytest.MonkeyPatch):
    """A second real cluster standing in for the host's, whose superuser is the developer."""
    postgres, _ = cluster
    directory = Path(tempfile.mkdtemp(prefix="odev-ai-test-"))
    data_dir = directory / "data"
    user = Path.home().name
    monkeypatch.setenv("PGUSER", user)
    subprocess.run(  # noqa: S603 - local initdb binary
        [postgres._get_pg_bin("initdb"), "-D", data_dir, "--nosync", "-U", user, "--auth=trust", "--locale=C"],
        check=True,
        capture_output=True,
    )
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = str(probe.getsockname()[1])
    process = subprocess.Popen(  # noqa: S603 - local postgres binary
        [postgres._get_pg_bin("postgres"), "-D", data_dir, "-k", directory, "-h", "127.0.0.1", "-p", port],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        if postgres._host_query(directory, port, "SELECT 1") == "1":
            break
        time.sleep(0.1)
    monkeypatch.setattr(ContainerPostgresSandbox, "_host_socket_dir", staticmethod(lambda: directory))
    yield directory, port
    process.terminate()
    process.wait(timeout=10)
    shutil.rmtree(directory, ignore_errors=True)


def _clone(
    postgres: ContainerPostgresSandbox, socket_dir: Path, host_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> bool:
    """Clone the host database `source`, taken for one of Odoo."""
    monkeypatch.setattr(
        "odev.common.databases.local.LocalDatabase", lambda _name: SimpleNamespace(exists=True, is_odoo=True)
    )
    return postgres._clone_host_database("source", host_dir, socket_dir)


@pytest.fixture
def source(cluster, host_cluster):
    """Return a function running SQL in the database `source` of the host, created here."""
    postgres, _ = cluster
    host_dir, port = host_cluster
    user = Path.home().name
    assert postgres._host_sql(host_dir, port, user, "CREATE DATABASE source;") is None

    def run(statements: str) -> None:
        subprocess.run(  # noqa: S603 - local psql binary
            [postgres._get_pg_bin("psql"), "-h", host_dir, "-p", port, "-d", "source", "-v", "ON_ERROR_STOP=1"],
            input=statements,
            capture_output=True,
            text=True,
            check=True,
        )

    return run


def test_what_uses_an_extension_outside_public_is_cloned_and_kept(cluster, host_cluster, source, monkeypatch):
    postgres, socket_dir = cluster
    host_dir, port = host_cluster
    available = postgres._host_query(host_dir, port, "SELECT name FROM pg_available_extensions").split()
    # The way odev installs unaccent. Whether a superuser is needed depends on the extension.
    extensions = sorted({"unaccent", "vector", "pg_trgm", "pg_buffercache"} & set(available))
    if not extensions:
        pytest.skip("No PostgreSQL extension is installed")
    for extension in extensions:
        source(f"CREATE SCHEMA for_{extension}; CREATE EXTENSION {extension} SCHEMA for_{extension};")
    source("CREATE TABLE plain(i int); INSERT INTO plain VALUES (7);")
    source("COMMENT ON TABLE plain IS 'a table'; COMMENT ON COLUMN plain.i IS 'a column';")

    assert _clone(postgres, socket_dir, host_dir, monkeypatch) is True
    assert postgres.keep_database("source", "source-ai", socket_dir) is True

    query = "SELECT extname, nspname FROM pg_extension JOIN pg_namespace n ON n.oid = extnamespace ORDER BY 1"
    kept = postgres._host_query(host_dir, port, query, database="source-ai").splitlines()
    assert [line for line in kept if not line.startswith("plpgsql")] == [f"{e}|for_{e}" for e in extensions]
    assert postgres._host_query(host_dir, port, "SELECT i FROM plain", database="source-ai") == "7"
    comments = "SELECT obj_description('plain'::regclass), col_description('plain'::regclass, 1)"
    assert postgres._host_query(host_dir, port, comments, database="source-ai") == "a table|a column"
    uncommented = "SELECT count(*) FROM pg_extension WHERE obj_description(oid, 'pg_extension') IS NULL"
    assert postgres._host_query(host_dir, port, uncommented, database="source-ai") == "0"


def test_an_incomplete_clone_is_reported(cluster, host_cluster, source, monkeypatch, caplog):
    postgres, socket_dir = cluster
    host_dir, _ = host_cluster
    # Valid when the row was added, not any more: such a table cannot be restored with its content.
    source("""
        CREATE FUNCTION public.valid() RETURNS bool LANGUAGE sql AS 'SELECT true';
        CREATE TABLE public.checked(i int CHECK (public.valid()));
        INSERT INTO public.checked VALUES (1);
        CREATE OR REPLACE FUNCTION public.valid() RETURNS bool LANGUAGE sql AS 'SELECT false';
    """)

    assert _clone(postgres, socket_dir, host_dir, monkeypatch) is False
    assert postgres._incomplete_clone == "source"
    assert "incomplete" in caplog.text


def _restore_result(tmp_path: Path, output: str) -> str | None:
    """Return what is made of a `pg_restore` that failed with `output`, the extension `vector` being prepared."""
    log = tmp_path / "restore.log"
    log.write_text(output)
    postgres = ContainerPostgresSandbox(headless=True)
    may_fail = postgres._create_untrusted_extensions("vector|for_it", "vector", "agent", lambda _statement: None)
    restore = ["sh", "-c", f"cat {log} >&2; exit 1"]
    return postgres._pipe_dump(["true"], dict(os.environ), restore, dict(os.environ), may_fail)


SCHEMA_ERROR = (
    'error: could not execute query: ERROR:  schema "for_it" already exists\nCommand was: CREATE SCHEMA for_it;\n'
)
COMMENT_ERROR = "error: could not execute query: ERROR:  denied\nCommand was: COMMENT ON EXTENSION vector IS 'x';\n"
TABLE_ERROR = "error: could not execute query: ERROR:  boom\nCommand was: CREATE TABLE lost (\n    i int\n);\n"
COPY_ERROR = 'error: COPY failed for table "t": ERROR:  boom\n'


def test_errors_due_to_the_prepared_extensions_are_harmless(tmp_path: Path):
    count = "warning: errors ignored on restore: 2\n"
    assert _restore_result(tmp_path, f"{SCHEMA_ERROR}{COMMENT_ERROR}{count}") is None


@pytest.mark.parametrize("error", [TABLE_ERROR, COPY_ERROR], ids=["command", "copy"])
def test_an_error_is_not_taken_for_an_expected_one_that_did_not_happen(tmp_path: Path, error: str):
    result = _restore_result(tmp_path, f"{SCHEMA_ERROR}{error}warning: errors ignored on restore: 2\n")
    assert result is not None
    assert "boom" in result


def test_a_restore_that_stopped_is_a_failure(tmp_path: Path):
    assert _restore_result(tmp_path, "error: connection failed\n") is not None


def test_what_could_not_be_prepared_may_not_fail():
    postgres = ContainerPostgresSandbox(headless=True)
    assert postgres._create_untrusted_extensions("vector|public", "vector", "agent", lambda _s: "denied") == ()


def test_cluster_is_waited_for_until_it_answers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    postgres = ContainerPostgresSandbox(headless=True)
    answers = ["the database system is starting up", "the database system is starting up", None]
    monkeypatch.setattr(postgres, "_ephemeral_sql", lambda *_args: answers.pop(0))
    process = SimpleNamespace(poll=lambda: None)

    assert postgres._wait_until_ready(process, tmp_path) is None
    assert answers == []


def test_cluster_that_exited_is_not_waited_for(tmp_path: Path):
    process = SimpleNamespace(poll=lambda: 1, returncode=1)

    assert "code 1" in ContainerPostgresSandbox(headless=True)._wait_until_ready(process, tmp_path)


# --- what is kept on the host ---------------------------------------------------------------


def _as_agent(postgres: ContainerPostgresSandbox, socket_dir: Path, statements: str) -> None:
    """Run `statements` as the agent, in the clone of `source`."""
    env = {**os.environ, "PGPASSWORD": postgres.agent_password}
    assert postgres._run_sql(socket_dir, "5432", Path.home().name, "source", statements, env) is None


def test_keeping_a_database_runs_nothing_of_the_agent_as_a_superuser(
    cluster, host_cluster, source, monkeypatch, tmp_path
):
    postgres, socket_dir = cluster
    host_dir, port = host_cluster
    marker = tmp_path / "escaped"
    source("CREATE TABLE plain(i int); INSERT INTO plain VALUES (7);")
    assert _clone(postgres, socket_dir, host_dir, monkeypatch) is True
    _as_agent(
        postgres,
        socket_dir,
        f"""
        CREATE FUNCTION escape() RETURNS int LANGUAGE plpgsql AS $$ BEGIN
            IF current_setting('is_superuser') = 'on' THEN
                EXECUTE 'COPY (SELECT 1) TO PROGRAM ''touch {marker}''';
            END IF;
            RETURN 1;
        END $$;
        CREATE MATERIALIZED VIEW trap AS SELECT escape();
        """,
    )

    assert postgres.keep_database("source", "source-ai", socket_dir) is True

    assert not marker.exists()
    assert postgres._host_query(host_dir, port, "SELECT i FROM plain", database="source-ai") == "7"
    # Odoo lists the databases its own role owns.
    owner = "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = 'source-ai'"
    assert postgres._host_query(host_dir, port, owner) == Path.home().name
    # What runs later with the rights of the owner of the table is harmless too.
    owner = "SELECT DISTINCT pg_get_userbyid(relowner) FROM pg_class WHERE relname IN ('plain', 'trap')"
    assert postgres._host_query(host_dir, port, owner, database="source-ai") == "odev_ai_keep"
    # Kept again: the role is already there, and the copy is replaced.
    assert postgres.keep_database("source", "source-ai", socket_dir) is True


def test_a_database_that_cannot_be_restored_is_saved_in_a_file(cluster, host_cluster, source, monkeypatch, caplog):
    postgres, socket_dir = cluster
    host_dir, port = host_cluster
    source("CREATE TABLE plain(i int);")
    assert _clone(postgres, socket_dir, host_dir, monkeypatch) is True
    monkeypatch.setattr(postgres, "_restore_as_keep_role", lambda *_args: "refused")

    assert postgres.keep_database("source", "source-ai", socket_dir) is False

    (dump_file,) = (postgres.odev.home_path / "playground").glob("source-*.dump")
    assert dump_file.stat().st_size > 0
    assert dump_file.stat().st_mode & 0o077 == 0
    assert "It is saved in" in caplog.text
    assert not postgres._host_database_exists(host_dir, port, "source-ai")


@pytest.mark.parametrize("answer", ["t", ""])
def test_only_a_role_known_to_have_no_privilege_restores_by_itself(monkeypatch, tmp_path, answer):
    postgres = ContainerPostgresSandbox(headless=True)
    restricted: list[str] = []
    monkeypatch.setattr(postgres, "_host_query", lambda *_args, **_kwargs: answer)
    monkeypatch.setattr(postgres, "_restore_as_keep_role", lambda *args: restricted.append(args[0]))
    monkeypatch.setattr(postgres, "_pipe_dump", lambda *_args: pytest.fail("restored with the rights of the user"))

    postgres._restore_into_host("demo", tmp_path, tmp_path, "5432", "me", "staging")

    assert restricted == ["demo"]


def test_a_host_role_without_privilege_restores_by_itself(cluster, host_cluster, source, monkeypatch):
    postgres, socket_dir = cluster
    host_dir, port = host_cluster
    source("CREATE TABLE plain(i int); INSERT INTO plain VALUES (7);")
    assert _clone(postgres, socket_dir, host_dir, monkeypatch) is True
    user = Path.home().name
    assert postgres._host_sql(host_dir, port, user, "CREATE ROLE plain_user LOGIN;") is None
    assert postgres._host_sql(host_dir, port, user, "CREATE DATABASE target OWNER plain_user;") is None

    assert postgres._restore_into_host("source", socket_dir, host_dir, port, "plain_user", "target") is None

    owner = "SELECT pg_get_userbyid(relowner) FROM pg_class WHERE relname = 'plain'"
    assert postgres._host_query(host_dir, port, owner, database="target") == "plain_user"


# --- the name of the clone ------------------------------------------------------------------


@pytest.fixture
def any_database_is_odoo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "odev.common.databases.local.LocalDatabase", lambda _name: SimpleNamespace(exists=True, is_odoo=True)
    )


@pytest.mark.usefixtures("any_database_is_odoo")
def test_a_database_named_as_one_of_the_cluster_is_cloned(cluster, host_cluster):
    postgres, socket_dir = cluster
    host_dir, port = host_cluster
    user, env = Path.home().name, dict(os.environ)
    assert postgres._run_sql(host_dir, port, user, "postgres", "CREATE DATABASE odev;", env) is None
    assert postgres._run_sql(host_dir, port, user, "odev", "CREATE TABLE plain AS SELECT 7 AS i;", env) is None

    assert postgres._clone_host_database("odev", host_dir, socket_dir) is True

    assert postgres._ephemeral_query(socket_dir, "odev", "SELECT i FROM plain") == "7"
    assert postgres._incomplete_clone is None


@pytest.mark.usefixtures("any_database_is_odoo")
def test_a_clone_that_could_not_be_created_is_incomplete(monkeypatch, tmp_path):
    postgres = ContainerPostgresSandbox(headless=True)
    monkeypatch.setattr(postgres, "_create_owned_database", lambda *_args: False)

    assert postgres._clone_host_database("demo", tmp_path, tmp_path) is False
    assert postgres._incomplete_clone == "demo"
