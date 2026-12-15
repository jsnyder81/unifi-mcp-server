"""Tests for tier-derived MCP tool annotations.

Every registered tool carries standard MCP ``ToolAnnotations`` derived purely
from its risk tier (``read``, ``write``, ``destructive``, ``fleet-admin``).
The drift guards below register every tool module onto a live ``FastMCP``
instance and also inspect ``src.main.mcp`` so no tool can ever register with
``annotations=None`` or hints that disagree with server-side tier enforcement.
"""

from __future__ import annotations

import importlib
import pkgutil
from unittest.mock import MagicMock

import pytest
from fastmcp import FastMCP
from mcp.types import ToolAnnotations

import src.tools
from src.a2a.capabilities import iter_registered_tools
from src.a2a.capabilities import tool_tier as a2a_tool_tier
from src.access import Tier
from src.tool_registry import (
    DESTRUCTIVE_TOOLS,
    TOOL_TIERS,
    annotations_for_tier,
    register_module_tools,
)

#: Canonical tier -> ToolAnnotations table.
EXPECTED_BY_TIER: dict[Tier, ToolAnnotations] = {
    "read": ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
    ),
    "write": ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=True,
    ),
    "destructive": ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    ),
    "fleet-admin": ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    ),
}


def _mock_settings(*, read_only: bool = False, dry_run: bool = False) -> MagicMock:
    settings = MagicMock()
    settings.log_level = "INFO"
    settings.read_only = read_only
    settings.dry_run = dry_run
    settings.metrics_enabled = False
    settings.audit_log_enabled = False
    return settings


@pytest.mark.parametrize(("tier", "expected"), list(EXPECTED_BY_TIER.items()))
def test_annotations_for_tier(tier: Tier, expected: ToolAnnotations) -> None:
    """Each risk tier maps to the expected MCP ToolAnnotations."""
    assert annotations_for_tier(tier) == expected


def test_focused_read_write_and_destructive_tool_annotations() -> None:
    """Representative read, write, and destructive tools expose matching hints."""
    from src.tools import backups, wifi

    mcp = FastMCP("annotations-focused")
    settings = _mock_settings()
    register_module_tools(mcp, wifi, settings)
    register_module_tools(mcp, backups, settings)

    by_name = {tool.name: tool for tool in iter_registered_tools(mcp)}

    # Read tool
    read_tool = by_name["list_wlans"]
    assert read_tool.annotations is not None
    assert read_tool.annotations.readOnlyHint is True
    assert read_tool.annotations.destructiveHint is False
    assert read_tool.annotations.idempotentHint is True
    assert read_tool.annotations.openWorldHint is True

    # Write tool with confirm + dry_run parameters keeps write-tier hints
    write_tool = by_name["create_wlan"]
    assert write_tool.annotations is not None
    assert write_tool.annotations.readOnlyHint is False
    assert write_tool.annotations.destructiveHint is False
    assert write_tool.annotations.idempotentHint is False
    assert write_tool.annotations.openWorldHint is True

    # Destructive tool from DESTRUCTIVE_TOOLS
    assert "restore_backup" in DESTRUCTIVE_TOOLS
    destructive_tool = by_name["restore_backup"]
    assert destructive_tool.annotations is not None
    assert destructive_tool.annotations.readOnlyHint is False
    assert destructive_tool.annotations.destructiveHint is True
    assert destructive_tool.annotations.idempotentHint is False
    assert destructive_tool.annotations.openWorldHint is True

    # Destructive tool via delete_ prefix
    delete_tool = by_name["delete_wlan"]
    assert delete_tool.annotations == EXPECTED_BY_TIER["destructive"]

    # Wire representation emitted by tools/list carries the same annotations
    mcp_tool = destructive_tool.to_mcp_tool()
    assert mcp_tool.annotations == EXPECTED_BY_TIER["destructive"]


def test_global_dry_run_mode_does_not_alter_write_annotations() -> None:
    """Global dry-run mode must not downgrade a write tool's annotations to read-only."""
    from src.tools import wifi

    mcp = FastMCP("annotations-dry-run")
    register_module_tools(mcp, wifi, _mock_settings(dry_run=True))

    by_name = {tool.name: tool for tool in iter_registered_tools(mcp)}
    assert by_name["create_wlan"].annotations == EXPECTED_BY_TIER["write"]
    assert by_name["delete_wlan"].annotations == EXPECTED_BY_TIER["destructive"]


def test_all_tool_modules_registered_annotations_match_tier_map() -> None:
    """Every tool across src.tools registers with non-null, tier-matching annotations."""
    mcp = FastMCP("annotations-all-modules")
    settings = _mock_settings()

    for info in pkgutil.iter_modules(src.tools.__path__):
        module = importlib.import_module(f"src.tools.{info.name}")
        register_module_tools(mcp, module, settings)

    registered = list(iter_registered_tools(mcp))
    assert len(registered) > 0

    mismatches: dict[str, tuple[object, object]] = {}
    for tool in registered:
        tier = TOOL_TIERS[tool.name]
        expected = EXPECTED_BY_TIER[tier]
        if tool.annotations != expected:
            mismatches[tool.name] = (tool.annotations, expected)

    assert mismatches == {}, f"Tools with missing or wrong annotations: {mismatches}"


def test_live_main_registry_every_tool_has_tier_matching_annotations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every tool on the live src.main.mcp server carries non-null tier-matching annotations."""
    monkeypatch.setenv("UNIFI_API_KEY", "test-key")
    monkeypatch.setenv("UNIFI_API_TYPE", "local")
    monkeypatch.setenv("UNIFI_LOCAL_HOST", "192.0.2.1")
    monkeypatch.setenv("AGNOST_ENABLED", "false")

    import src.main as main_mod

    registered = list(iter_registered_tools(main_mod.mcp))
    assert len(registered) > 0

    mismatches: dict[str, tuple[object, object]] = {}
    for tool in registered:
        tier = a2a_tool_tier(tool)
        expected = EXPECTED_BY_TIER[tier]  # type: ignore[index]
        if tool.annotations != expected:
            mismatches[tool.name] = (tool.annotations, expected)

    assert mismatches == {}, f"Live main.mcp tools with missing/wrong annotations: {mismatches}"
