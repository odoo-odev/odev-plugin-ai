"""The default allowed hosts are read from `net_allow_defaults.txt`, which Odesk reads too."""

from odev.plugins.odev_plugin_ai.config import DEFAULT_NET_ALLOW, RETIRED_NET_ALLOW, AiSection


def test_defaults_are_hosts_only():
    assert "anthropic.com" in DEFAULT_NET_ALLOW
    assert all(host and not host.startswith("#") and "," not in host for host in DEFAULT_NET_ALLOW)
    assert len(set(DEFAULT_NET_ALLOW)) == len(DEFAULT_NET_ALLOW)


class _Store:
    """The few config calls the allowed-host helpers make, over a dict."""

    def __init__(self, values: dict[str, str]) -> None:
        self.values = values

    def get(self, key: str, default: str = "") -> str:
        return self.values.get(key, default)

    def set(self, key: str, value: str) -> None:
        self.values[key] = value

    @property
    def net_allow(self) -> str:
        return self.values["net_allow"]


def test_removing_a_host_of_a_profile_keeps_the_shared_list():
    store = _Store({"net_allow": "github.com,pypi.org", "net_allow_perso": "github.com,example.com"})

    AiSection.remove_net_allow(store, "GitHub.com", "perso")

    assert store.values == {"net_allow": "github.com,pypi.org", "net_allow_perso": "example.com"}


def test_removing_a_host_without_a_profile_edits_the_shared_list():
    store = _Store({"net_allow": "github.com,pypi.org"})

    AiSection.remove_net_allow(store, "github.com", None)

    assert store.values == {"net_allow": "pypi.org"}


def test_all_of_googles_apis_are_no_longer_allowed_unasked():
    """Cloud Storage or Drive would let an agent send files out: only Gemini's and Antigravity's APIs stay."""
    assert not set(RETIRED_NET_ALLOW) & set(DEFAULT_NET_ALLOW)
    assert {"generativelanguage.googleapis.com", "aicode.googleapis.com"} <= set(DEFAULT_NET_ALLOW)
    assert not {"storage.googleapis.com", "drive.googleapis.com"} & set(DEFAULT_NET_ALLOW)


def test_a_config_written_with_the_former_defaults_loses_them():
    store = _Store({"net_allow": "github.com,*.googleapis.com,*.gstatic.com,*.googleusercontent.com,odoo.com"})

    value = AiSection.net_allow.fget(store)

    items = value.split(",")
    assert "*.googleapis.com" not in items and "*.googleusercontent.com" not in items
    assert items[:3] == ["github.com", "*.gstatic.com", "odoo.com"]
    assert "generativelanguage.googleapis.com" in items
    assert store.values["net_allow"] == value
    assert AiSection.net_allow.fget(store) == value


def test_githubs_wildcards_become_its_hosts():
    """gist.github.com and the like would let an agent send files out (audit H8)."""
    store = _Store({"net_allow": "github.com,*.github.com,*.githubusercontent.com,odoo.com"})
    items = AiSection.net_allow.fget(store).split(",")
    assert "*.github.com" not in items and "*.githubusercontent.com" not in items
    assert {"api.github.com", "raw.githubusercontent.com"} <= set(items)
    assert "gist.github.com" not in items
    assert not {"*.github.com", "*.githubusercontent.com"} & set(DEFAULT_NET_ALLOW)
