"""The `ai_macos` config section: defaults, and what its setters accept."""

from configparser import ConfigParser
from types import SimpleNamespace

import pytest

from odev.plugins.odev_plugin_ai.config import AiMacosSection


@pytest.fixture
def section():
    parser = ConfigParser()
    parser.add_section("ai_macos")
    config = SimpleNamespace(parser=parser, save=lambda: None)
    return AiMacosSection("ai_macos", config)


def test_defaults(section):
    assert section.sandbox_backend == "ask"
    assert section.container_cpus == "4"
    assert section.container_memory == "4g"
    assert section.container_image == "odev-ai-sandbox:latest"


@pytest.mark.parametrize("backend", ["ask", "apple-container", "seatbelt"])
def test_sandbox_backend_accepts_known_values(section, backend):
    section.sandbox_backend = backend
    assert section.sandbox_backend == backend


def test_sandbox_backend_rejects_unknown_values(section):
    with pytest.raises(ValueError, match="sandbox_backend"):
        section.sandbox_backend = "docker"


@pytest.mark.parametrize("cpus", ["1", "8", 2])
def test_container_cpus_accepts_positive_integers(section, cpus):
    section.container_cpus = cpus
    assert section.container_cpus == str(cpus)


@pytest.mark.parametrize("cpus", ["0", "-1", "two", "1.5", ""])
def test_container_cpus_rejects_anything_else(section, cpus):
    with pytest.raises(ValueError, match="container_cpus"):
        section.container_cpus = cpus


@pytest.mark.parametrize("memory", ["4g", "2048m", "512M", "8G", "1024"])
def test_container_memory_accepts_sizes(section, memory):
    section.container_memory = memory
    assert section.container_memory == memory


@pytest.mark.parametrize("memory", ["0", "g", "4 gb", "-4g", "", "4gb"])
def test_container_memory_rejects_anything_else(section, memory):
    with pytest.raises(ValueError, match="container_memory"):
        section.container_memory = memory


def test_container_image_cannot_be_empty(section):
    with pytest.raises(ValueError, match="container_image"):
        section.container_image = "  "
