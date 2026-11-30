"""Unit tests for src/tools/networks.py."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.tools.networks import (
    get_network_details,
    get_network_statistics,
    get_subnet_info,
    list_vlans,
)
from src.utils.exceptions import APIError, ResourceNotFoundError, ValidationError


@pytest.fixture
def mock_settings():
    settings = MagicMock()
    settings.log_level = "INFO"
    settings.api_type = MagicMock()
    settings.api_type.value = "cloud-ea"
    settings.base_url = "https://api.ui.com"
    settings.api_key = "test-key"
    return settings


def create_mock_client(get_responses=None):
    mock_client = AsyncMock()
    if get_responses:
        mock_client.get = AsyncMock(side_effect=get_responses)
    else:
        mock_client.get = AsyncMock(return_value={"data": []})
    mock_client.authenticate = AsyncMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)
    return mock_client


def make_network(
    network_id="net-123",
    name="Default",
    vlan_id=1,
    subnet="192.168.1.0/24",
    dhcp_enabled=True,
):
    return {
        "_id": network_id,
        "name": name,
        "vlan": vlan_id,
        "ip_subnet": subnet,
        "dhcpd_enabled": dhcp_enabled,
        "dhcpd_start": "192.168.2.100",
        "dhcpd_stop": "192.168.1.200",
        "dhcpd_leasetime": 86400,
        "dhcpd_dns_1": "8.8.8.8",
        "dhcpd_dns_2": "8.8.4.4",
        "dhcpd_gateway": "192.168.2.1",
        "domain_name": "local",
        "purpose": "corporate",
    }


def make_client_on_network(network_id, tx_bytes=1000, rx_bytes=2000, wired=False):
    client = {"mac": "00:00:5e:00:53:01", "network_id": network_id}
    if wired:
        # Wired clients report counters under the "wired-" keys only.
        client["wired-tx_bytes"] = tx_bytes
        client["wired-rx_bytes"] = rx_bytes
    else:
        client["tx_bytes"] = tx_bytes
        client["rx_bytes"] = rx_bytes
    return client


class TestGetNetworkDetails:
    @pytest.mark.asyncio
    async def test_get_network_details_success(self, mock_settings):
        network_id = "net-123"
        response = {"data": [make_network(network_id=network_id, name="Main Network")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response, {"data": []}])

            result = await get_network_details("site-1", network_id, mock_settings)

            assert result["id"] == network_id
            assert result["name"] == "Main Network"
            assert result["router"] is None
            assert "No integration API network" in result["router_error"]

    @pytest.mark.asyncio
    async def test_get_network_details_list_response(self, mock_settings):
        network_id = "net-456"
        response = [make_network(network_id=network_id)]

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response, []])

            result = await get_network_details("site-1", network_id, mock_settings)

            assert result["id"] == network_id

    @pytest.mark.asyncio
    async def test_get_network_details_not_found(self, mock_settings):
        response = {"data": [make_network(network_id="other-net")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response])

            with pytest.raises(ResourceNotFoundError):
                await get_network_details("site-1", "nonexistent", mock_settings)

    @pytest.mark.asyncio
    async def test_get_network_details_invalid_site_id(self, mock_settings):
        with pytest.raises(ValidationError):
            await get_network_details("", "net-123", mock_settings)


def make_integration_network(name, vlan_id, management, device_id=None, network_id="uuid-net"):
    network = {"id": network_id, "name": name, "vlanId": vlan_id, "management": management}
    if device_id:
        network["deviceId"] = device_id
    return network


def dhcp_record(dhcp_configuration):
    """A full integration network record with the given DHCP configuration."""
    ipv4 = {"hostIpAddress": "10.0.0.1", "prefixLength": 24, "autoScaleEnabled": False}
    if dhcp_configuration is not None:
        ipv4["dhcpConfiguration"] = dhcp_configuration
    return {"id": "uuid-net", "ipv4Configuration": ipv4}


class TestGetNetworkDetailsRouter:
    """``get_network_details`` reports which device routes the network."""

    @pytest.mark.asyncio
    async def test_gateway_router(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="Office", vlan_id=10)]}
        integration = {"data": [make_integration_network("Office", 10, "GATEWAY")]}
        full = dhcp_record({"mode": "SERVER", "ipAddressRange": {"start": "a", "stop": "b"}})

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([legacy, integration, full])
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["router"] == {
            "type": "gateway",
            "management": "GATEWAY",
            "device_id": None,
            "device_name": None,
            "device_mac": None,
            "network_id": "uuid-net",
        }
        assert "router_error" not in result
        assert result["dhcp_mode"] == "server"
        assert result["dhcp_relay_servers"] == []

    @pytest.mark.asyncio
    async def test_switch_router_names_the_switch(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="Servers", vlan_id=30)]}
        integration = {
            "data": [make_integration_network("Servers", 30, "SWITCH", device_id="uuid-sw")]
        }
        devices = {
            "data": [
                {"id": "uuid-ap", "name": "AP", "macAddress": "aa:aa:aa:aa:aa:aa"},
                {"id": "uuid-sw", "name": "Core Switch", "macAddress": "bb:bb:bb:bb:bb:bb"},
            ]
        }

        full = dhcp_record({"mode": "RELAY", "dhcpServerIpAddresses": ["10.0.0.5", "10.0.0.6"]})

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [legacy, integration, devices, full]
            )
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["dhcp_mode"] == "relay"
        assert result["dhcp_relay_servers"] == ["10.0.0.5", "10.0.0.6"]
        router = result["router"]
        assert router["type"] == "switch"
        assert router["device_id"] == "uuid-sw"
        assert router["device_name"] == "Core Switch"
        assert router["device_mac"] == "bb:bb:bb:bb:bb:bb"

    @pytest.mark.asyncio
    async def test_third_party_router(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="ISP", vlan_id=40)]}
        integration = {"data": [make_integration_network("ISP", 40, "UNMANAGED")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([legacy, integration])
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["router"]["type"] == "third_party"
        assert result["router"]["management"] == "UNMANAGED"

    @pytest.mark.asyncio
    async def test_matches_on_vlan_when_names_repeat(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="Lab", vlan_id=50)]}
        integration = {
            "data": [
                make_integration_network("Lab", 60, "GATEWAY", network_id="uuid-60"),
                make_integration_network("Lab", 50, "UNMANAGED", network_id="uuid-50"),
            ]
        }

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([legacy, integration])
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["router"]["network_id"] == "uuid-50"
        assert result["router"]["type"] == "third_party"

    @pytest.mark.asyncio
    async def test_default_network_without_vlan_matches_vlan_1(self, mock_settings):
        legacy_record = make_network(network_id="net-1", name="Default")
        legacy_record["vlan"] = ""
        integration = {"data": [make_integration_network("Default", 1, "GATEWAY")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [{"data": [legacy_record]}, integration, dhcp_record(None)]
            )
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["router"]["type"] == "gateway"
        assert result["dhcp_mode"] == "off"

    @pytest.mark.asyncio
    async def test_third_party_router_skips_dhcp_lookup(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="ISP", vlan_id=40)]}
        integration = {"data": [make_integration_network("ISP", 40, "UNMANAGED")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            client = create_mock_client([legacy, integration])
            mock_client_class.return_value = client
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["dhcp_mode"] is None
        assert client.get.await_count == 2

    @pytest.mark.asyncio
    async def test_dhcp_lookup_failure_keeps_router(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="Office", vlan_id=10)]}
        integration = {"data": [make_integration_network("Office", 10, "GATEWAY")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [legacy, integration, APIError("500", status_code=500)]
            )
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["router"]["type"] == "gateway"
        assert result["dhcp_mode"] is None
        assert result["dhcp_relay_servers"] == []

    @pytest.mark.asyncio
    async def test_integration_failure_keeps_legacy_details(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="Office")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [legacy, APIError("404 Not Found", status_code=404)]
            )
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["name"] == "Office"
        assert result["router"] is None
        assert "Integration API lookup failed" in result["router_error"]

    @pytest.mark.asyncio
    async def test_pages_through_integration_networks(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="Last", vlan_id=99)]}
        first_page = {
            "data": [
                make_integration_network(f"N{i}", i + 2, "GATEWAY", network_id=f"u{i}")
                for i in range(200)
            ]
        }
        second_page = {"data": [make_integration_network("Last", 99, "UNMANAGED")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            client = create_mock_client([legacy, first_page, second_page])
            mock_client_class.return_value = client
            result = await get_network_details("site-1", "net-1", mock_settings)

        assert result["router"]["type"] == "third_party"
        assert client.get.call_args_list[2].kwargs["params"] == {"offset": 200, "limit": 200}


class TestListVlans:
    @pytest.mark.asyncio
    async def test_list_vlans_success(self, mock_settings):
        response = {
            "data": [
                make_network(network_id="net-1", name="LAN", vlan_id=1),
                make_network(network_id="net-2", name="Guest", vlan_id=100),
                make_network(network_id="net-3", name="IoT", vlan_id=200),
            ]
        }

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response, {"data": []}])

            result = await list_vlans("site-1", mock_settings)

            assert len(result) == 3

    @pytest.mark.asyncio
    async def test_list_vlans_list_response(self, mock_settings):
        response = [make_network(network_id="net-1")]

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response, {"data": []}])

            result = await list_vlans("site-1", mock_settings)

            assert len(result) == 1

    @pytest.mark.asyncio
    async def test_list_vlans_with_limit(self, mock_settings):
        response = {"data": [make_network(network_id=f"net-{i}", vlan_id=i) for i in range(10)]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response, {"data": []}])

            result = await list_vlans("site-1", mock_settings, limit=5)

            assert len(result) == 5

    @pytest.mark.asyncio
    async def test_list_vlans_with_offset(self, mock_settings):
        response = {"data": [make_network(network_id=f"net-{i}", vlan_id=i) for i in range(10)]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response, {"data": []}])

            result = await list_vlans("site-1", mock_settings, offset=3, limit=2)

            assert len(result) == 2
            assert result[0]["vlan_id"] == 3

    @pytest.mark.asyncio
    async def test_list_vlans_reports_each_router(self, mock_settings):
        legacy = {
            "data": [
                make_network(network_id="net-1", name="LAN", vlan_id=1),
                make_network(network_id="net-2", name="Servers", vlan_id=30),
                make_network(network_id="net-3", name="ISP", vlan_id=40),
                make_network(network_id="net-4", name="Orphan", vlan_id=50),
            ]
        }
        integration = {
            "data": [
                make_integration_network("LAN", 1, "GATEWAY", network_id="u1"),
                make_integration_network("Servers", 30, "SWITCH", device_id="uuid-sw"),
                make_integration_network("ISP", 40, "UNMANAGED", network_id="u3"),
            ]
        }
        devices = {"data": [{"id": "uuid-sw", "name": "Core", "macAddress": "bb:bb:bb:bb:bb:bb"}]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            client = create_mock_client([legacy, integration, devices])
            mock_client_class.return_value = client
            result = await list_vlans("site-1", mock_settings)

        assert [n["router"] and n["router"]["type"] for n in result] == [
            "gateway",
            "switch",
            "third_party",
            None,
        ]
        assert result[1]["router"]["device_name"] == "Core"
        assert "No integration API network" in result[3]["router_error"]
        assert client.get.await_count == 3

    @pytest.mark.asyncio
    async def test_list_vlans_integration_failure_keeps_list(self, mock_settings):
        legacy = {"data": [make_network(network_id="net-1", name="LAN")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [legacy, APIError("403 Forbidden", status_code=403)]
            )
            result = await list_vlans("site-1", mock_settings)

        assert result[0]["name"] == "LAN"
        assert result[0]["router"] is None
        assert "Integration API lookup failed" in result[0]["router_error"]

    @pytest.mark.asyncio
    async def test_list_vlans_empty(self, mock_settings):
        response = {"data": []}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response])

            result = await list_vlans("site-1", mock_settings)

            assert result == []

    @pytest.mark.asyncio
    async def test_list_vlans_invalid_site_id(self, mock_settings):
        with pytest.raises(ValidationError):
            await list_vlans("", mock_settings)


class TestGetSubnetInfo:
    @pytest.mark.asyncio
    async def test_get_subnet_info_success(self, mock_settings):
        network_id = "net-123"
        response = {"data": [make_network(network_id=network_id)]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response])

            result = await get_subnet_info("site-1", network_id, mock_settings)

            assert result["network_id"] == network_id
            assert result["ip_subnet"] == "192.168.1.0/24"
            assert result["dhcpd_enabled"] is True
            assert result["dhcpd_start"] == "192.168.2.100"
            assert result["dhcpd_stop"] == "192.168.1.200"
            assert result["dhcpd_dns_1"] == "8.8.8.8"

    @pytest.mark.asyncio
    async def test_get_subnet_info_list_response(self, mock_settings):
        network_id = "net-456"
        response = [make_network(network_id=network_id)]

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response])

            result = await get_subnet_info("site-1", network_id, mock_settings)

            assert result["network_id"] == network_id

    @pytest.mark.asyncio
    async def test_get_subnet_info_not_found(self, mock_settings):
        response = {"data": [make_network(network_id="other-net")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response])

            with pytest.raises(ResourceNotFoundError):
                await get_subnet_info("site-1", "nonexistent", mock_settings)

    @pytest.mark.asyncio
    async def test_get_subnet_info_dhcp_disabled(self, mock_settings):
        network_id = "net-123"
        network = make_network(network_id=network_id, dhcp_enabled=False)
        del network["dhcpd_start"]
        del network["dhcpd_stop"]
        response = {"data": [network]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client([response])

            result = await get_subnet_info("site-1", network_id, mock_settings)

            assert result["dhcpd_enabled"] is False
            assert result["dhcpd_start"] is None
            assert result["dhcpd_stop"] is None

    @pytest.mark.asyncio
    async def test_get_subnet_info_invalid_site_id(self, mock_settings):
        with pytest.raises(ValidationError):
            await get_subnet_info("", "net-123", mock_settings)


class TestGetNetworkStatistics:
    @pytest.mark.asyncio
    async def test_get_network_statistics_success(self, mock_settings):
        networks_response = {
            "data": [
                make_network(network_id="net-1", name="LAN", vlan_id=1),
                make_network(network_id="net-2", name="Guest", vlan_id=100),
            ]
        }
        clients_response = {
            "data": [
                make_client_on_network("net-1", tx_bytes=1000, rx_bytes=2000),
                make_client_on_network("net-1", tx_bytes=500, rx_bytes=1000, wired=True),
                make_client_on_network("net-2", tx_bytes=300, rx_bytes=600),
            ]
        }

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            assert result["site_id"] == "site-1"
            assert len(result["networks"]) == 2

            lan_stats = next(n for n in result["networks"] if n["name"] == "LAN")
            assert lan_stats["client_count"] == 2
            assert lan_stats["total_tx_bytes"] == 1500
            assert lan_stats["total_rx_bytes"] == 3000
            assert lan_stats["total_bytes"] == 4500

            guest_stats = next(n for n in result["networks"] if n["name"] == "Guest")
            assert guest_stats["client_count"] == 1
            assert guest_stats["total_bytes"] == 900

    @pytest.mark.asyncio
    async def test_get_network_statistics_list_responses(self, mock_settings):
        networks_response = [make_network(network_id="net-1", vlan_id=1)]
        clients_response = [make_client_on_network("net-1")]

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            assert len(result["networks"]) == 1
            assert result["networks"][0]["client_count"] == 1

    @pytest.mark.asyncio
    async def test_get_network_statistics_untagged_clients_do_not_leak(self, mock_settings):
        """Untagged clients must not count against every VLAN-less network.

        Regression: networks were matched to clients by VLAN, read from a
        ``vlan_id`` key networkconf does not have — so every network's VLAN
        was None, every untagged client's VLAN was None, and every row
        reported the site-wide totals. Observed live: six networks, all
        claiming an identical 43 clients and 331 GB.
        """
        networks_response = {
            "data": [
                make_network(network_id="net-1", name="LAN", vlan_id=None),
                make_network(network_id="net-2", name="Mgmt", vlan_id=None),
            ]
        }
        clients_response = {"data": [make_client_on_network("net-1")]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            lan = next(n for n in result["networks"] if n["name"] == "LAN")
            mgmt = next(n for n in result["networks"] if n["name"] == "Mgmt")
            assert lan["client_count"] == 1
            assert mgmt["client_count"] == 0
            assert mgmt["total_bytes"] == 0

    @pytest.mark.asyncio
    async def test_get_network_statistics_counts_wired_bytes(self, mock_settings):
        """Wired clients report counters under wired- keys; count them."""
        networks_response = {"data": [make_network(network_id="net-1", name="LAN")]}
        clients_response = {
            "data": [make_client_on_network("net-1", tx_bytes=700, rx_bytes=300, wired=True)]
        }

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            assert result["networks"][0]["total_tx_bytes"] == 700
            assert result["networks"][0]["total_rx_bytes"] == 300

    @pytest.mark.asyncio
    async def test_get_network_statistics_no_clients(self, mock_settings):
        networks_response = {"data": [make_network(network_id="net-1", vlan_id=1)]}
        clients_response = {"data": []}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            assert result["networks"][0]["client_count"] == 0
            assert result["networks"][0]["total_bytes"] == 0

    @pytest.mark.asyncio
    async def test_get_network_statistics_no_networks(self, mock_settings):
        networks_response = {"data": []}
        clients_response = {"data": []}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            assert result["networks"] == []

    @pytest.mark.asyncio
    async def test_get_network_statistics_invalid_site_id(self, mock_settings):
        with pytest.raises(ValidationError):
            await get_network_statistics("", mock_settings)

    @pytest.mark.asyncio
    async def test_get_network_statistics_clients_missing_bytes(self, mock_settings):
        networks_response = {"data": [make_network(network_id="net-1", vlan_id=1)]}
        clients_response = {"data": [{"mac": "00:11:22:33:44:55", "vlan": 1}]}

        with patch("src.tools.networks.UniFiClient") as mock_client_class:
            mock_client_class.return_value = create_mock_client(
                [networks_response, clients_response]
            )

            result = await get_network_statistics("site-1", mock_settings)

            assert result["networks"][0]["total_tx_bytes"] == 0
            assert result["networks"][0]["total_rx_bytes"] == 0
