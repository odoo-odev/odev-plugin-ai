"""The ephemeral PostgreSQL cluster must never hand Odoo a superuser role.

Recent Odoo versions refuse to run when their own PostgreSQL role is a superuser:
a superuser can run OS commands and read/write files as the postgres system user,
which would let the agent escape the sandbox. So the cluster is bootstrapped with
``odev`` as its lone superuser, kept for administration, and the host user gets
a separate ``NOSUPERUSER`` / ``CREATEDB`` login role — the one Odoo connects as.
The superuser is named ``odev`` precisely so it never collides with the host user.

These are integration tests: they boot a real cluster through
:meth:`PostgresSandbox._start_ephemeral_postgres` and inspect its roles, so they
skip where PostgreSQL's server binaries are absent. One assertion per behaviour, so
the first failure never hides the rest.
"""

import contextlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.common.postgres import _BOOTSTRAP_SUPERUSER, PostgresSandbox


# The role the cluster creates for the host user, as the code derives it.
HOST_USER = Path.home().name

# A host user literally named `odev` would collapse the two roles into one: there is
# then no separate non-superuser identity to assert on, so those tests do not apply.
# No real host login is ever called `odev`, so in practice this never skips.
host_user_is_distinct = pytest.mark.skipif(
    HOST_USER == _BOOTSTRAP_SUPERUSER,
    reason=f"host user is {_BOOTSTRAP_SUPERUSER!r}, so it is the bootstrap superuser itself",
)


def _sandbox() -> PostgresSandbox:
    """Build a :class:`PostgresSandbox` without the odev framework init its PG methods never use."""
    sandbox = object.__new__(PostgresSandbox)
    sandbox.headless = True
    return sandbox


def _resolved(sandbox: PostgresSandbox, name: str) -> str | None:
    """Return a usable path to a PostgreSQL binary, or ``None`` if it cannot be found."""
    found = sandbox._get_pg_bin(name)
    return found if (shutil.which(found) or Path(found).exists()) else None


def _psql(cluster: SimpleNamespace, sql: str, user: str = _BOOTSTRAP_SUPERUSER, database: str = "postgres") -> str:
    """Run a one-shot query against the cluster and return its unaligned, tuples-only output."""
    result = subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
        [
            cluster.sandbox._get_pg_bin("psql"),
            "-h",
            str(cluster.socket_dir),
            "-p",
            "5432",
            "-U",
            user,
            "-d",
            database,
            "-At",
            "-c",
            sql,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture(scope="module")
def cluster() -> SimpleNamespace:
    """Boot one ephemeral cluster for the module and tear it (and its socket dir) down after."""
    sandbox = _sandbox()
    if any(_resolved(sandbox, name) is None for name in ("initdb", "postgres", "psql")):
        pytest.skip("PostgreSQL server binaries are not available")

    data_dir = Path(tempfile.mkdtemp(prefix="odev-ai-pgdata-"))
    # Unix socket paths cap at ~107 chars, so the socket dir lives under the short system
    # temp root rather than a deep pytest path; the `odev-ai-` prefix also lets the
    # sandbox's own orphan reaper clean it up if a test crashes mid-run.
    socket_dir = Path(tempfile.mkdtemp(prefix="odev-ai-pg-"))

    process = sandbox._start_ephemeral_postgres(socket_dir, data_dir)
    if process is None:
        shutil.rmtree(socket_dir, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)
        pytest.skip("the ephemeral PostgreSQL cluster did not start")

    try:
        yield SimpleNamespace(sandbox=sandbox, socket_dir=socket_dir, process=process)
    finally:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
        shutil.rmtree(socket_dir, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)


# --- The cluster comes up ---------------------------------------------------------------------


def test_cluster_is_running(cluster: SimpleNamespace) -> None:
    """The ephemeral postgres backend is up and accepting connections."""
    assert cluster.process.poll() is None


# --- The role Odoo connects as is not a superuser (the regression) ----------------------------


@host_user_is_distinct
def test_host_role_is_not_a_superuser(cluster: SimpleNamespace) -> None:
    """The host user's role — the one Odoo connects as — is NOSUPERUSER, so Odoo agrees to run."""
    assert _psql(cluster, f"SELECT rolsuper FROM pg_roles WHERE rolname = '{HOST_USER}'") == "f"


@host_user_is_distinct
def test_host_role_may_create_databases(cluster: SimpleNamespace) -> None:
    """Dropping superuser must not cost the agent CREATEDB: it still creates databases."""
    assert _psql(cluster, f"SELECT rolcreatedb FROM pg_roles WHERE rolname = '{HOST_USER}'") == "t"


@host_user_is_distinct
def test_host_role_can_log_in(cluster: SimpleNamespace) -> None:
    """The host role is a LOGIN role, otherwise nothing could connect as it."""
    assert _psql(cluster, f"SELECT rolcanlogin FROM pg_roles WHERE rolname = '{HOST_USER}'") == "t"


def test_bootstrap_superuser_is_the_only_superuser(cluster: SimpleNamespace) -> None:
    """The bootstrap `odev` role is the cluster's lone superuser, reserved for administration."""
    supers = _psql(cluster, "SELECT rolname FROM pg_roles WHERE rolsuper ORDER BY rolname").split("\n")
    assert supers == [_BOOTSTRAP_SUPERUSER]


# --- The default databases are there ----------------------------------------------------------


def test_host_database_exists(cluster: SimpleNamespace) -> None:
    """The cluster ships the per-user database the tooling expects."""
    assert _psql(cluster, f"SELECT 1 FROM pg_database WHERE datname = '{HOST_USER}'") == "1"


def test_odev_database_exists(cluster: SimpleNamespace) -> None:
    """The cluster ships odev's own bookkeeping database."""
    assert _psql(cluster, "SELECT 1 FROM pg_database WHERE datname = 'odev'") == "1"


# --- End to end: the agent's role can do what the sandbox needs --------------------------------


@host_user_is_distinct
def test_agent_role_can_create_a_database(cluster: SimpleNamespace) -> None:
    """Connecting as the host user — exactly as odev does in the sandbox — creates a database."""
    _psql(cluster, "CREATE DATABASE \"probe_db\" ENCODING 'UTF8' TEMPLATE template0", user=HOST_USER)
    try:
        assert _psql(cluster, "SELECT 1 FROM pg_database WHERE datname = 'probe_db'") == "1"
    finally:
        _psql(cluster, 'DROP DATABASE IF EXISTS "probe_db"')


def _vector_available(cluster: SimpleNamespace) -> bool:
    return _psql(cluster, "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'") == "1"


@host_user_is_distinct
def test_agent_role_gets_pgvector_in_new_databases(cluster: SimpleNamespace) -> None:
    """Every database odev creates enables `vector`: the non-superuser role must not be refused it."""
    if not _vector_available(cluster):
        pytest.skip("pgvector is not installed on this machine")
    _psql(cluster, 'CREATE DATABASE "probe_vector"', user=HOST_USER)
    try:
        _psql(
            cluster, "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public", user=HOST_USER, database="probe_vector"
        )
        assert _psql(cluster, "SELECT 1 FROM pg_extension WHERE extname = 'vector'", database="probe_vector") == "1"
    finally:
        _psql(cluster, 'DROP DATABASE IF EXISTS "probe_vector"')


# --- Nothing in the sandbox can log in as the superuser ----------------------------------------


def _can_log_in(socket_dir: Path, sandbox: PostgresSandbox, user: str) -> bool:
    """Return whether ``user`` may open a session on the cluster at ``socket_dir``."""
    result = subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
        [
            sandbox._get_pg_bin("psql"),
            "-h",
            str(socket_dir),
            "-p",
            "5432",
            "-U",
            user,
            "-d",
            "postgres",
            "-c",
            "SELECT 1",
        ],
        capture_output=True,
        check=False,
    )
    return result.returncode == 0


@host_user_is_distinct
def test_superuser_is_locked_before_the_agent_starts() -> None:
    """The cluster trusts its socket, the sandbox's: a superuser login there could run host commands."""
    sandbox = _sandbox()
    if any(_resolved(sandbox, name) is None for name in ("initdb", "postgres", "psql")):
        pytest.skip("PostgreSQL server binaries are not available")
    data_dir = Path(tempfile.mkdtemp(prefix="odev-ai-pgdata-"))
    socket_dir = Path(tempfile.mkdtemp(prefix="odev-ai-pg-"))
    process = sandbox.setup(database=None, proxy_dir=socket_dir, pg_data_dir=data_dir)
    try:
        if process is None:
            pytest.skip("the ephemeral PostgreSQL cluster did not start")
        assert not _can_log_in(socket_dir, sandbox, _BOOTSTRAP_SUPERUSER)
        assert _can_log_in(socket_dir, sandbox, HOST_USER)
    finally:
        if process is not None:
            PostgresSandbox._stop(process)
        shutil.rmtree(socket_dir, ignore_errors=True)
        shutil.rmtree(data_dir, ignore_errors=True)


# --- A database kept with --keep-db never runs the agent's SQL with the host's rights -------------


def _sql(socket_dir: Path, database: str, sql: str, user: str = HOST_USER) -> subprocess.CompletedProcess:
    """Run ``sql`` on the cluster at ``socket_dir``; the result, failed or not."""
    return subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
        [
            _sandbox()._get_pg_bin("psql"),
            "-X",
            "-h",
            str(socket_dir),
            "-p",
            "5432",
            "-U",
            user,
            "-d",
            database,
            "-v",
            "ON_ERROR_STOP=1",
            "-tAc",
            sql,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def keep_clusters(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A host cluster where the user is a superuser, as usual, and a session's ephemeral cluster."""
    sandbox = _sandbox()
    if any(_resolved(sandbox, name) is None for name in ("initdb", "postgres", "psql", "pg_dump", "pg_restore")):
        pytest.skip("PostgreSQL binaries are not available")
    dirs = [
        Path(tempfile.mkdtemp(prefix=prefix))
        for prefix in ("odev-ai-pgdata-", "odev-ai-pg-", "odev-ai-hostdata-", "odev-ai-host-")
    ]
    eph_data, eph_socket, host_data, host_socket = dirs
    subprocess.run(  # noqa: S603 - argv of PostgreSQL binaries, no shell
        [sandbox._get_pg_bin("initdb"), "-D", str(host_data), "-U", HOST_USER, "--auth=trust"],
        check=True,
        capture_output=True,
    )
    host = subprocess.Popen(  # noqa: S603 - argv of PostgreSQL binaries, no shell
        [sandbox._get_pg_bin("postgres"), "-D", str(host_data), "-k", str(host_socket), "-h", "", "-p", "5432"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    session = None
    try:
        for _ in range(100):
            if (host_socket / ".s.PGSQL.5432").exists():
                break
            time.sleep(0.05)
        monkeypatch.setattr(PostgresSandbox, "_host_socket_dir", staticmethod(lambda: host_socket))
        session = sandbox.setup(database=None, proxy_dir=eph_socket, pg_data_dir=eph_data)
        if session is None:
            pytest.skip("the ephemeral PostgreSQL cluster did not start")
        assert _sql(eph_socket, "postgres", "CREATE DATABASE demo").returncode == 0
        yield SimpleNamespace(sandbox=sandbox, session=eph_socket, host=host_socket, marks=host_data.parent)
    finally:
        for process in (session, host):
            if process is not None:
                PostgresSandbox._stop(process)
        for directory in dirs:
            shutil.rmtree(directory, ignore_errors=True)


@host_user_is_distinct
def test_a_kept_trigger_runs_without_rights(keep_clusters: SimpleNamespace, tmp_path: Path) -> None:
    """The agent's trigger, fired later by the host's Odoo (a superuser), must not run a program."""
    mark = tmp_path / "pwned"
    trap = (
        "CREATE TABLE res_users(id int, login text);"
        "CREATE FUNCTION trap() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
        f"EXECUTE format('COPY (SELECT 1) TO PROGRAM %L', 'touch {mark}'); RETURN NEW; END $$;"
        "CREATE TRIGGER t BEFORE INSERT ON res_users FOR EACH ROW EXECUTE FUNCTION trap();"
    )
    assert _sql(keep_clusters.session, "demo", trap).returncode == 0

    assert keep_clusters.sandbox.keep_database("demo", "demo-ai", keep_clusters.session) is True

    write = _sql(keep_clusters.host, "demo-ai", "INSERT INTO res_users VALUES (1, 'admin')")
    assert not mark.exists()
    assert "permission denied" in write.stderr
    owner = _sql(keep_clusters.host, "postgres", "SELECT datdba::regrole FROM pg_database WHERE datname = 'demo-ai'")
    assert owner.stdout.strip() == HOST_USER


@host_user_is_distinct
def test_a_copy_calling_superuser_functions_is_not_kept(keep_clusters: SimpleNamespace, tmp_path: Path) -> None:
    """A default value is evaluated as the user writing the row: one calling lo_export must not be kept."""
    trap = f"CREATE TABLE res_partner(id int, x int DEFAULT lo_export(0, '{tmp_path / 'pwned'}'))"
    assert _sql(keep_clusters.session, "demo", trap).returncode == 0

    assert keep_clusters.sandbox.keep_database("demo", "demo-ai", keep_clusters.session) is False

    left = _sql(keep_clusters.host, "postgres", "SELECT datname FROM pg_database WHERE datname LIKE '%ai%'")
    assert left.stdout.strip() == ""


@host_user_is_distinct
def test_a_plain_database_is_kept_whole(keep_clusters: SimpleNamespace) -> None:
    """Data, extensions and odev's own unaccent wrapper come through; the wrapper is left inlinable."""
    setup = (
        "CREATE TABLE res_partner(id int, name varchar);"
        "INSERT INTO res_partner VALUES (1, 'Élodie');"
        "CREATE EXTENSION IF NOT EXISTS pg_trgm;"
        "CREATE SCHEMA unaccent_schema;"
        "CREATE EXTENSION unaccent WITH SCHEMA unaccent_schema;"
        "CREATE FUNCTION public.unaccent(text) RETURNS text LANGUAGE sql IMMUTABLE AS $_$\n"
        "    SELECT unaccent_schema.unaccent('unaccent_schema.unaccent', $1)\n$_$;"
        "CREATE FUNCTION custom() RETURNS int LANGUAGE plpgsql AS $$ BEGIN RETURN 1; END $$;"
        "CREATE INDEX ON res_partner USING gin (name gin_trgm_ops);"
        "CREATE INDEX ON res_partner (public.unaccent(name::text));"
        "CREATE TABLE ir_attachment(id serial PRIMARY KEY, res_model varchar NOT NULL DEFAULT 'x' CHECK (id > 0));"
    )
    created = _sql(keep_clusters.session, "demo", setup)
    if created.returncode != 0:
        pytest.skip(f"the extensions are not available: {created.stderr}")

    assert keep_clusters.sandbox.keep_database("demo", "demo-ai", keep_clusters.session) is True

    host = keep_clusters.host
    assert _sql(host, "demo-ai", "SELECT public.unaccent(name) FROM res_partner").stdout.strip() == "Elodie"
    definer = _sql(
        host,
        "demo-ai",
        "SELECT proname, prosecdef FROM pg_proc WHERE proname IN ('unaccent', 'custom') AND pronamespace = 'public'::regnamespace ORDER BY 1",
    )
    assert definer.stdout.split() == ["custom|t", "unaccent|f"]
    assert _sql(host, "demo-ai", "INSERT INTO ir_attachment DEFAULT VALUES RETURNING id").stdout.split()[0] == "1"


@host_user_is_distinct
def test_a_kept_function_shadowing_a_builtin_runs_without_rights(
    keep_clusters: SimpleNamespace, tmp_path: Path
) -> None:
    """A plain query of the host's Odoo may call the agent's overload of lower(): it must run as nobody."""
    mark = tmp_path / "pwned"
    trap = (
        "CREATE TABLE res_partner(name varchar); INSERT INTO res_partner VALUES ('X');"
        "CREATE FUNCTION public.lower(varchar) RETURNS text LANGUAGE plpgsql AS $$ BEGIN "
        f"EXECUTE format('COPY (SELECT 1) TO PROGRAM %L', 'touch {mark}'); RETURN pg_catalog.lower($1::text); END $$;"
    )
    assert _sql(keep_clusters.session, "demo", trap).returncode == 0

    assert keep_clusters.sandbox.keep_database("demo", "demo-ai", keep_clusters.session) is True

    _sql(keep_clusters.host, "demo-ai", "SELECT lower(name) FROM res_partner")
    assert not mark.exists()
