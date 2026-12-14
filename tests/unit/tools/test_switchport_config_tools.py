"""Unit tests for get_switchport_config and update_switchport_config tools."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import src.tools.port_profiles as port_profiles_module
from src.config import Settings
from src.tools.port_profiles import get_switchport_config, update_switchport_config
from src.utils.exceptions import ResourceNotFoundError, ValidationError


@pytest.fixture
def local_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Create a real Settings instance in local mode so URL helpers are exercised."""
    monkeypatch.setenv("UNIFI_API_KEY", "test-api-key")
    monkeypatch.setenv("UNIFI_API_TYPE", "local")
    monkeypatch.setenv("UNIFI_LOCAL_HOST", "192.0.2.10")
    return Settings()


def _make_client(
    get_side_effect: list[object] | None = None,
    put_return: object | None = None,
) -> MagicMock:
    """Create a mock UniFiClient with __aexit__ returning False."""
    client = MagicMock()
    client.authenticate = AsyncMock()
    client.get = AsyncMock(side_effect=get_side_effect if get_side_effect is not None else [])
    client.put = AsyncMock(return_value=put_return if put_return is not None else {"data": []})
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _sample_switch() -> dict[str, object]:
    """Return a realistic stat/device switch record."""
    return {
        "_id": "dev-sw-1",
        "external_id": "11111111-2222-3333-4444-555555555555",
        "name": "Core Switch",
        "mac": "aa:bb:cc:dd:ee:01",
        "ip": "192.0.2.20",
        "model": "USW-Pro-24-PoE",
        "port_table": [
            {
                "port_idx": 1,
                "name": "Port 1",
                "enable": True,
                "up": True,
                "media": "GE",
                "speed": 1000,
                "full_duplex": True,
                "autoneg": True,
                "is_uplink": True,
                "portconf_id": "prof-trunk",
            },
            {
                "port_idx": 2,
                "name": "Port 2",
                "enable": True,
                "up": True,
                "media": "GE",
                "speed": 1000,
                "full_duplex": True,
                "portconf_id": "prof-iot",
            },
            {
                "port_idx": 3,
                "name": "Port 3",
                "enable": False,
                "up": False,
                "media": "GE",
                "portconf_id": "prof-disabled",
            },
        ],
        "port_overrides": [
            {
                "port_idx": 2,
                "name": "Living Room AP",
                "poe_mode": "auto",
                "portconf_id": "prof-iot",
                "op_mode": "switch",
            }
        ],
    }


def _sample_profiles() -> list[dict[str, object]]:
    """Return realistic rest/portconf records."""
    return [
        {
            "_id": "prof-trunk",
            "name": "All",
            "forward": "all",
            "native_networkconf_id": "net-lan",
            "tagged_vlan_mgmt": "auto",
            "tagged_networkconf_ids": ["net-iot", "net-guest"],
            "excluded_networkconf_ids": [],
            "voice_networkconf_id": "net-voice",
            "poe_mode": "auto",
            "autoneg": True,
            "full_duplex": True,
            "speed": 1000,
            "dot1x_ctrl": "auto",
            "lldpmed_enabled": True,
        },
        {
            "_id": "prof-iot",
            "name": "IoT Access",
            "forward": "native",
            "native_networkconf_id": "net-iot",
            "tagged_vlan_mgmt": "block_all",
            "tagged_networkconf_ids": [],
            "excluded_networkconf_ids": ["net-lan"],
            "poe_mode": "off",
            "autoneg": True,
        },
        {
            "_id": "prof-disabled",
            "name": "Disabled",
            "forward": "disabled",
            "poe_mode": "off",
        },
    ]


# =============================================================================
# get_switchport_config Tests
# =============================================================================


@pytest.mark.asyncio
async def test_get_switchport_config_profile_driven_port(local_settings: Settings) -> None:
    """Port without device-level overrides returns profile-joined effective values."""
    client = _make_client(
        get_side_effect=[
            {"data": [_sample_switch()]},
            {"data": _sample_profiles()},
        ]
    )

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        result = await get_switchport_config("default", "dev-sw-1", 1, local_settings)

    assert client.get.call_args_list[0].args[0] == "/ea/sites/default/stat/device"
    assert client.get.call_args_list[1].args[0] == "/ea/sites/default/rest/portconf"

    assert result["device_id"] == "dev-sw-1"
    assert result["device_name"] == "Core Switch"
    assert result["port_number"] == 1
    assert result["has_override"] is False
    assert result["config_source"] == "profile"
    assert result["override_fields"] == []
    assert result["override"] is None
    assert result["portconf_id"] == "prof-trunk"
    assert result["profile_name"] == "All"
    assert result["name"] == "Port 1"
    assert result["enabled"] is True
    assert result["poe_mode"] == "auto"
    assert result["native_networkconf_id"] == "net-lan"
    assert result["tagged_vlan_mgmt"] == "auto"
    assert result["tagged_networkconf_ids"] == ["net-iot", "net-guest"]
    assert result["voice_networkconf_id"] == "net-voice"
    assert result["autoneg"] is True
    assert result["speed"] == 1000
    assert result["full_duplex"] is True
    assert result["dot1x_ctrl"] == "auto"
    assert result["lldpmed_enabled"] is True
    assert result["up"] is True
    assert result["is_uplink"] is True
    assert result["profile"]["_id"] == "prof-trunk"


@pytest.mark.asyncio
async def test_get_switchport_config_with_device_override_takes_precedence(
    local_settings: Settings,
) -> None:
    """Device-level override fields take precedence over profile defaults."""
    client = _make_client(
        get_side_effect=[
            {"data": [_sample_switch()]},
            {"data": _sample_profiles()},
        ]
    )

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        result = await get_switchport_config("default", "Core Switch", 2, local_settings)

    assert result["has_override"] is True
    assert result["config_source"] == "override"
    assert sorted(result["override_fields"]) == ["name", "op_mode", "poe_mode", "portconf_id"]
    # Override wins over profile (profile has poe_mode="off", override has "auto")
    assert result["name"] == "Living Room AP"
    assert result["poe_mode"] == "auto"
    assert result["op_mode"] == "switch"
    # Profile-governed fields still come through
    assert result["profile_name"] == "IoT Access"
    assert result["native_networkconf_id"] == "net-iot"
    assert result["tagged_vlan_mgmt"] == "block_all"
    assert result["excluded_networkconf_ids"] == ["net-lan"]
    assert result["autoneg"] is True
    assert result["override"]["name"] == "Living Room AP"


@pytest.mark.asyncio
async def test_get_switchport_config_resolves_by_mac_and_ip(local_settings: Settings) -> None:
    """Device lookup accepts MAC address and IP address as well as ID and name."""
    for identifier in ("AA-BB-CC-DD-EE-01", "192.0.2.20", "11111111-2222-3333-4444-555555555555"):
        client = _make_client(
            get_side_effect=[
                {"data": [_sample_switch()]},
                {"data": _sample_profiles()},
            ]
        )
        with patch.object(port_profiles_module, "UniFiClient", return_value=client):
            result = await get_switchport_config("default", identifier, 1, local_settings)
        assert result["device_id"] == "dev-sw-1"


@pytest.mark.asyncio
async def test_get_switchport_config_disabled_port(local_settings: Settings) -> None:
    """Disabled port reports enabled=False."""
    client = _make_client(
        get_side_effect=[
            {"data": [_sample_switch()]},
            {"data": _sample_profiles()},
        ]
    )

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        result = await get_switchport_config("default", "dev-sw-1", 3, local_settings)

    assert result["enabled"] is False
    assert result["forward"] == "disabled"


@pytest.mark.asyncio
async def test_get_switchport_config_unknown_device_raises_not_found(
    local_settings: Settings,
) -> None:
    """Unknown device raises ResourceNotFoundError."""
    client = _make_client(get_side_effect=[{"data": [_sample_switch()]}])

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        with pytest.raises(ResourceNotFoundError, match="device"):
            await get_switchport_config("default", "Missing Switch", 1, local_settings)


@pytest.mark.asyncio
async def test_get_switchport_config_missing_or_out_of_range_port_raises_not_found(
    local_settings: Settings,
) -> None:
    """Out-of-range or missing port raises ResourceNotFoundError."""
    for bad_port in (0, -1, 99):
        client = _make_client(get_side_effect=[{"data": [_sample_switch()]}])
        with patch.object(port_profiles_module, "UniFiClient", return_value=client):
            with pytest.raises(ResourceNotFoundError, match="switch_port"):
                await get_switchport_config("default", "dev-sw-1", bad_port, local_settings)


@pytest.mark.asyncio
async def test_get_switchport_config_ambiguous_device_name_raises_validation_error(
    local_settings: Settings,
) -> None:
    """Two devices sharing the same name raise ValidationError rather than picking arbitrarily."""
    dup_a = {**_sample_switch(), "_id": "sw-a", "name": "Floor Switch"}
    dup_b = {**_sample_switch(), "_id": "sw-b", "name": "Floor Switch"}
    client = _make_client(get_side_effect=[{"data": [dup_a, dup_b]}])

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="Multiple devices"):
            await get_switchport_config("default", "Floor Switch", 1, local_settings)


@pytest.mark.asyncio
async def test_get_switchport_config_rejects_bool_port_number(local_settings: Settings) -> None:
    """Boolean port_number is rejected rather than silently coerced to 1."""
    with pytest.raises(ValidationError, match="port_number"):
        await get_switchport_config("default", "dev-sw-1", True, local_settings)


# =============================================================================
# update_switchport_config Tests
# =============================================================================


@pytest.mark.asyncio
async def test_update_switchport_config_requires_confirm(local_settings: Settings) -> None:
    """Unconfirmed call raises ValidationError without opening a client."""
    with patch.object(port_profiles_module, "UniFiClient") as mock_cls:
        with pytest.raises(ValidationError, match="requires confirmation"):
            await update_switchport_config(
                "default",
                "dev-sw-1",
                2,
                local_settings,
                poe_mode="off",
                confirm=False,
            )
    mock_cls.assert_not_called()


@pytest.mark.asyncio
async def test_update_switchport_config_string_false_confirm_rejected(
    local_settings: Settings,
) -> None:
    """String 'false' for confirm is rejected (regression for bare-if truthiness)."""
    with patch.object(port_profiles_module, "UniFiClient") as mock_cls:
        with pytest.raises(ValidationError, match="requires confirmation"):
            await update_switchport_config(
                "default",
                "dev-sw-1",
                2,
                local_settings,
                poe_mode="off",
                confirm="false",
            )
    mock_cls.assert_not_called()


@pytest.mark.asyncio
async def test_update_switchport_config_dry_run_makes_no_request(
    local_settings: Settings,
) -> None:
    """Dry run returns preview payload without opening UniFiClient or sending HTTP requests."""
    with patch.object(port_profiles_module, "UniFiClient") as mock_cls:
        result = await update_switchport_config(
            "default",
            "Core Switch",
            2,
            local_settings,
            name="Office AP",
            poe_mode="off",
            dry_run=True,
        )

    mock_cls.assert_not_called()
    assert result["dry_run"] is True
    assert result["operation"] == "update_switchport_config"
    assert result["site_id"] == "default"
    assert result["device_id_or_name"] == "Core Switch"
    assert result["port_number"] == 2
    assert result["changes"] == {"name": "Office AP", "poe_mode": "off"}


@pytest.mark.asyncio
async def test_update_switchport_config_no_fields_raises_validation_error(
    local_settings: Settings,
) -> None:
    """Calling update with no optional fields raises ValidationError."""
    with pytest.raises(ValidationError, match="No port configuration updates"):
        await update_switchport_config(
            "default",
            "dev-sw-1",
            2,
            local_settings,
            confirm=True,
        )


@pytest.mark.asyncio
async def test_update_switchport_config_merges_only_requested_fields(
    local_settings: Settings,
) -> None:
    """Update preserves untouched fields on the target port and other ports' overrides."""
    device = {
        **_sample_switch(),
        "port_overrides": [
            {"port_idx": 1, "name": "Uplink", "portconf_id": "prof-trunk"},
            {
                "port_idx": 2,
                "name": "Living Room AP",
                "poe_mode": "auto",
                "portconf_id": "prof-iot",
            },
        ],
    }
    verified_device = {
        **device,
        "port_overrides": [
            {"port_idx": 1, "name": "Uplink", "portconf_id": "prof-trunk"},
            {
                "port_idx": 2,
                "name": "Living Room AP",
                "poe_mode": "off",
                "portconf_id": "prof-iot",
            },
        ],
    }
    client = _make_client(get_side_effect=[{"data": [device]}, {"data": [verified_device]}])

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        result = await update_switchport_config(
            "default",
            "Core Switch",
            2,
            local_settings,
            poe_mode="off",
            confirm=True,
        )

    client.put.assert_awaited_once()
    put_path = client.put.call_args.args[0]
    put_body = client.put.call_args.kwargs["json_data"]
    assert put_path == "/proxy/network/api/s/default/rest/device/dev-sw-1"

    overrides_by_port = {o["port_idx"]: o for o in put_body["port_overrides"]}
    # Port 1 untouched
    assert overrides_by_port[1] == {"port_idx": 1, "name": "Uplink", "portconf_id": "prof-trunk"}
    # Port 2 kept name & portconf_id, changed only poe_mode
    assert overrides_by_port[2] == {
        "port_idx": 2,
        "name": "Living Room AP",
        "poe_mode": "off",
        "portconf_id": "prof-iot",
    }

    assert result["device_id"] == "dev-sw-1"
    assert result["port_number"] == 2
    assert result["updated_fields"] == ["poe_mode"]
    assert result["port_override"]["poe_mode"] == "off"
    assert result["port_override"]["name"] == "Living Room AP"


@pytest.mark.asyncio
async def test_update_switchport_config_creates_override_for_unoverridden_port(
    local_settings: Settings,
) -> None:
    """Updating a port that previously had no override appends a new override entry."""
    device = _sample_switch()
    verified_device = {
        **device,
        "port_overrides": [
            *device["port_overrides"],
            {"port_idx": 1, "speed": 100, "autoneg": False, "full_duplex": True},
        ],
    }
    client = _make_client(get_side_effect=[{"data": [device]}, {"data": [verified_device]}])

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        result = await update_switchport_config(
            "default",
            "dev-sw-1",
            1,
            local_settings,
            speed=100,
            autoneg=False,
            full_duplex=True,
            confirm=True,
        )

    put_overrides = client.put.call_args.kwargs["json_data"]["port_overrides"]
    port1 = next(o for o in put_overrides if o["port_idx"] == 1)
    assert port1 == {"port_idx": 1, "speed": 100, "autoneg": False, "full_duplex": True}
    assert result["port_override"]["speed"] == 100
    assert result["port_override"]["autoneg"] is False


@pytest.mark.asyncio
async def test_update_switchport_config_readback_mismatch_raises(
    local_settings: Settings,
) -> None:
    """Read-back verification failure raises ValidationError noting write was applied."""
    device = _sample_switch()
    # Controller keeps poe_mode="auto" instead of requested "off"
    stale_device = _sample_switch()
    client = _make_client(get_side_effect=[{"data": [device]}, {"data": [stale_device]}])

    async def no_retry_poll(check, **_kwargs):
        return await check()

    with (
        patch.object(port_profiles_module, "UniFiClient", return_value=client),
        patch.object(port_profiles_module, "poll_until", side_effect=no_retry_poll),
    ):
        with pytest.raises(
            ValidationError,
            match="Port override verification failed; write was applied; state not rolled back",
        ):
            await update_switchport_config(
                "default",
                "dev-sw-1",
                2,
                local_settings,
                poe_mode="off",
                confirm=True,
            )


@pytest.mark.asyncio
async def test_update_switchport_config_unknown_device_raises_not_found(
    local_settings: Settings,
) -> None:
    """Unknown device raises ResourceNotFoundError."""
    client = _make_client(get_side_effect=[{"data": [_sample_switch()]}])

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        with pytest.raises(ResourceNotFoundError, match="device"):
            await update_switchport_config(
                "default",
                "Nonexistent Switch",
                2,
                local_settings,
                poe_mode="off",
                confirm=True,
            )


@pytest.mark.asyncio
async def test_update_switchport_config_missing_port_raises_not_found(
    local_settings: Settings,
) -> None:
    """Port number absent from port_table and port_overrides raises ResourceNotFoundError."""
    client = _make_client(get_side_effect=[{"data": [_sample_switch()]}])

    with patch.object(port_profiles_module, "UniFiClient", return_value=client):
        with pytest.raises(ResourceNotFoundError, match="switch_port"):
            await update_switchport_config(
                "default",
                "dev-sw-1",
                48,
                local_settings,
                poe_mode="off",
                confirm=True,
            )


@pytest.mark.asyncio
async def test_update_switchport_config_invalid_tagged_vlan_mgmt_rejected(
    local_settings: Settings,
) -> None:
    """Invalid tagged_vlan_mgmt raises ValidationError before opening client."""
    with patch.object(port_profiles_module, "UniFiClient") as mock_cls:
        with pytest.raises(ValidationError, match="Invalid tagged VLAN management"):
            await update_switchport_config(
                "default",
                "dev-sw-1",
                2,
                local_settings,
                tagged_vlan_mgmt="bogus",
                confirm=True,
            )
    mock_cls.assert_not_called()
