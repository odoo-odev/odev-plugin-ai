"""The default allowed hosts are read from `net_allow_defaults.txt`, which Odesk reads too."""

from odev.plugins.odev_plugin_ai.config import DEFAULT_NET_ALLOW


def test_defaults_are_hosts_only():
    assert "anthropic.com" in DEFAULT_NET_ALLOW
    assert all(host and not host.startswith("#") and "," not in host for host in DEFAULT_NET_ALLOW)
    assert len(set(DEFAULT_NET_ALLOW)) == len(DEFAULT_NET_ALLOW)
