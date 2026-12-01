"""The sandbox exposes only the approved database's filestore, never the whole data_dir.

``odoo_filestore_path`` decides what the sandbox may bind read-write. The bind itself
(``common/sandbox/bwrap.py``) is driven entirely by this value, so locking the decision
here guards the isolation property: with a database, exactly that database's filestore
subdirectory; without one, nothing.
"""

from pathlib import Path

from odev.plugins.odev_plugin_ai.common.agent import odoo_filestore_path


HOME = Path("/home/user")


def test_no_database_exposes_no_filestore():
    """Project-wide runs (no approved database) grant no host filestore at all."""
    assert odoo_filestore_path(HOME, None) is None


def test_empty_database_name_exposes_no_filestore():
    """An empty database name is treated as no database, not as a path fragment."""
    assert odoo_filestore_path(HOME, "") is None


def test_database_is_scoped_to_its_own_filestore():
    """An approved database grants only its own filestore subdirectory."""
    assert odoo_filestore_path(HOME, "my_db") == HOME / ".local/share/Odoo/filestore/my_db"


def test_scope_is_never_the_whole_data_dir():
    """The granted path is strictly below the data_dir, so siblings stay hidden."""
    granted = odoo_filestore_path(HOME, "my_db")
    data_dir = HOME / ".local/share/Odoo"
    assert granted != data_dir
    assert data_dir in granted.parents
    # Another database's filestore is not reachable from the granted path.
    assert (data_dir / "filestore" / "other_db") not in granted.parents
