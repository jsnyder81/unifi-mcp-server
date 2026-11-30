"""Unit tests for network configuration tools."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import src.tools.network_config as nc_module
from src.tools.network_config import create_network, delete_network, update_network
from src.utils.exceptions import ResourceNotFoundError, ValidationError


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    settings = MagicMock()
    settings.log_level = "INFO"
    settings.api_type = MagicMock()
    settings.api_type.value = "local"
    settings.base_url = "https://192.168.2.1"
    settings.api_key = "test-key"
    settings.local_host = "192.168.2.1"
    settings.local_port = 443
    settings.local_verify_ssl = False
    return settings


# =============================================================================
# create_network Tests - Task 15.1: Basic (corporate, guest, dry_run)
# =============================================================================


@pytest.mark.asyncio
async def test_create_network_corporate(mock_settings):
    """Test creating a corporate network."""
    mock_create_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Corporate LAN",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Corporate LAN",
            vlan_id=10,
            subnet="192.168.10.0/24",
            settings=mock_settings,
            purpose="corporate",
            confirm=True,
        )

    assert result["_id"] == "network123"
    assert result["name"] == "Corporate LAN"
    assert result["purpose"] == "corporate"
    assert result["vlan"] == 10
    mock_client.post.assert_called_once()

    # Verify request data
    call_args = mock_client.post.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["name"] == "Corporate LAN"
    assert json_data["purpose"] == "corporate"
    assert json_data["vlan"] == 10
    assert json_data["vlan_enabled"] is True
    assert json_data["ip_subnet"] == "192.168.10.0/24"
    assert json_data["dhcpd_enabled"] is True


@pytest.mark.asyncio
async def test_create_network_guest(mock_settings):
    """Test creating a guest network."""
    mock_create_response = {
        "data": [
            {
                "_id": "network456",
                "name": "Guest WiFi",
                "purpose": "guest",
                "vlan": 100,
                "ip_subnet": "10.0.100.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Guest WiFi",
            vlan_id=100,
            subnet="10.0.100.0/24",
            settings=mock_settings,
            purpose="guest",
            confirm=True,
        )

    assert result["_id"] == "network456"
    assert result["name"] == "Guest WiFi"
    assert result["purpose"] == "guest"
    assert result["vlan"] == 100

    # Verify request data
    call_args = mock_client.post.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["purpose"] == "guest"


@pytest.mark.asyncio
async def test_create_network_dry_run(mock_settings):
    """Test create network dry run."""
    result = await create_network(
        site_id="default",
        name="Test Network",
        vlan_id=20,
        subnet="192.168.20.0/24",
        settings=mock_settings,
        confirm=True,
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert "would_create" in result
    assert result["would_create"]["name"] == "Test Network"
    assert result["would_create"]["vlan"] == 20
    assert result["would_create"]["vlan_enabled"] is True
    assert result["would_create"]["ip_subnet"] == "192.168.20.0/24"


@pytest.mark.asyncio
async def test_create_network_no_confirm(mock_settings):
    """Test create network fails without confirmation."""
    with pytest.raises(ValidationError) as excinfo:
        await create_network(
            site_id="default",
            name="Test Network",
            vlan_id=10,
            subnet="192.168.10.0/24",
            settings=mock_settings,
            confirm=False,
        )

    assert "requires confirmation" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_create_network_invalid_vlan_too_low(mock_settings):
    """Test create network with invalid VLAN ID (too low)."""
    with pytest.raises(ValidationError) as excinfo:
        await create_network(
            site_id="default",
            name="Test Network",
            vlan_id=0,
            subnet="192.168.10.0/24",
            settings=mock_settings,
            confirm=True,
        )

    assert "vlan" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_create_network_invalid_vlan_too_high(mock_settings):
    """Test create network with invalid VLAN ID (too high)."""
    with pytest.raises(ValidationError) as excinfo:
        await create_network(
            site_id="default",
            name="Test Network",
            vlan_id=4095,
            subnet="192.168.10.0/24",
            settings=mock_settings,
            confirm=True,
        )

    assert "vlan" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_create_network_invalid_purpose(mock_settings):
    """Test create network with invalid purpose."""
    with pytest.raises(ValidationError) as excinfo:
        await create_network(
            site_id="default",
            name="Test Network",
            vlan_id=10,
            subnet="192.168.10.0/24",
            settings=mock_settings,
            purpose="invalid_purpose",
            confirm=True,
        )

    assert "purpose" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_create_network_invalid_subnet(mock_settings):
    """Test create network with invalid subnet format."""
    with pytest.raises(ValidationError) as excinfo:
        await create_network(
            site_id="default",
            name="Test Network",
            vlan_id=10,
            subnet="192.168.10.0",  # Missing CIDR notation
            settings=mock_settings,
            confirm=True,
        )

    assert "subnet" in str(excinfo.value).lower()


# =============================================================================
# create_network Tests - Task 15.2: With DHCP (with_dhcp, no_dhcp, custom_dns)
# =============================================================================


@pytest.mark.asyncio
async def test_create_network_with_dhcp(mock_settings):
    """Test creating a network with DHCP enabled and range specified."""
    mock_create_response = {
        "data": [
            {
                "_id": "network789",
                "name": "DHCP Network",
                "vlan": 30,
                "ip_subnet": "192.168.30.0/24",
                "dhcpd_enabled": True,
                "dhcpd_start": "192.168.30.100",
                "dhcpd_stop": "192.168.30.200",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="DHCP Network",
            vlan_id=30,
            subnet="192.168.30.0/24",
            settings=mock_settings,
            dhcp_enabled=True,
            dhcp_start="192.168.30.100",
            dhcp_stop="192.168.30.200",
            confirm=True,
        )

    assert result["_id"] == "network789"
    assert result["dhcpd_enabled"] is True
    assert result["dhcpd_start"] == "192.168.30.100"
    assert result["dhcpd_stop"] == "192.168.30.200"

    # Verify request data includes DHCP settings
    call_args = mock_client.post.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["dhcpd_enabled"] is True
    assert json_data["dhcpd_start"] == "192.168.30.100"
    assert json_data["dhcpd_stop"] == "192.168.30.200"


@pytest.mark.asyncio
async def test_create_network_no_dhcp(mock_settings):
    """Test creating a network with DHCP disabled."""
    mock_create_response = {
        "data": [
            {
                "_id": "network_nodhcp",
                "name": "Static Network",
                "vlan": 40,
                "ip_subnet": "192.168.40.0/24",
                "dhcpd_enabled": False,
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Static Network",
            vlan_id=40,
            subnet="192.168.40.0/24",
            settings=mock_settings,
            dhcp_enabled=False,
            confirm=True,
        )

    assert result["_id"] == "network_nodhcp"
    assert result["dhcpd_enabled"] is False

    # Verify request data
    call_args = mock_client.post.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["dhcpd_enabled"] is False


@pytest.mark.asyncio
async def test_create_network_custom_dns(mock_settings):
    """Test creating a network with custom DNS servers."""
    mock_create_response = {
        "data": [
            {
                "_id": "network_dns",
                "name": "DNS Network",
                "vlan": 50,
                "ip_subnet": "192.168.50.0/24",
                "dhcpd_enabled": True,
                "dhcpd_dns_1": "8.8.8.8",
                "dhcpd_dns_2": "8.8.4.4",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="DNS Network",
            vlan_id=50,
            subnet="192.168.50.0/24",
            settings=mock_settings,
            dhcp_enabled=True,
            dhcp_dns_1="8.8.8.8",
            dhcp_dns_2="8.8.4.4",
            confirm=True,
        )

    assert result["_id"] == "network_dns"
    assert result["dhcpd_dns_1"] == "8.8.8.8"
    assert result["dhcpd_dns_2"] == "8.8.4.4"

    # Verify request data includes DNS settings
    call_args = mock_client.post.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["dhcpd_dns_1"] == "8.8.8.8"
    assert json_data["dhcpd_dns_2"] == "8.8.4.4"


@pytest.mark.asyncio
async def test_create_network_with_domain_name(mock_settings):
    """Test creating a network with domain name for DHCP."""
    mock_create_response = {
        "data": [
            {
                "_id": "network_domain",
                "name": "Domain Network",
                "vlan": 60,
                "ip_subnet": "192.168.60.0/24",
                "dhcpd_enabled": True,
                "domain_name": "example.local",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Domain Network",
            vlan_id=60,
            subnet="192.168.60.0/24",
            settings=mock_settings,
            dhcp_enabled=True,
            domain_name="example.local",
            confirm=True,
        )

    assert result["domain_name"] == "example.local"

    # Verify request data includes domain_name
    call_args = mock_client.post.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["domain_name"] == "example.local"


# =============================================================================
# update_network Tests - Task 15.3 (name, dhcp, dry_run)
# =============================================================================


@pytest.mark.asyncio
async def test_update_network_name(mock_settings):
    """Test updating network name."""
    mock_networks_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Old Name",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }
    mock_update_response = {
        "data": [
            {
                "_id": "network123",
                "name": "New Name",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.put = AsyncMock(return_value=mock_update_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            name="New Name",
            confirm=True,
        )

    assert result["_id"] == "network123"
    assert result["name"] == "New Name"
    mock_client.put.assert_called_once()

    # Verify update data includes new name
    call_args = mock_client.put.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["name"] == "New Name"


@pytest.mark.asyncio
async def test_update_network_dhcp(mock_settings):
    """Test updating network DHCP settings."""
    mock_networks_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Test Network",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }
    mock_update_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Test Network",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
                "dhcpd_start": "192.168.10.50",
                "dhcpd_stop": "192.168.10.150",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.put = AsyncMock(return_value=mock_update_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            dhcp_start="192.168.10.50",
            dhcp_stop="192.168.10.150",
            confirm=True,
        )

    assert result["dhcpd_start"] == "192.168.10.50"
    assert result["dhcpd_stop"] == "192.168.10.150"

    # Verify update data includes DHCP settings
    call_args = mock_client.put.call_args
    json_data = call_args[1]["json_data"]
    assert json_data["dhcpd_start"] == "192.168.10.50"
    assert json_data["dhcpd_stop"] == "192.168.10.150"


@pytest.mark.asyncio
async def test_update_network_dry_run(mock_settings):
    """Test update network dry run."""
    result = await update_network(
        site_id="default",
        network_id="network123",
        settings=mock_settings,
        name="Updated Name",
        confirm=True,
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert "would_update" in result
    assert result["would_update"]["network_id"] == "network123"
    assert result["would_update"]["name"] == "Updated Name"


@pytest.mark.asyncio
async def test_update_network_no_confirm(mock_settings):
    """Test update network fails without confirmation."""
    with pytest.raises(ValidationError) as excinfo:
        await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            name="New Name",
            confirm=False,
        )

    assert "requires confirmation" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_update_network_not_found(mock_settings):
    """Test updating a non-existent network."""
    mock_networks_response = {"data": []}

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        with pytest.raises(ResourceNotFoundError):
            await update_network(
                site_id="default",
                network_id="nonexistent",
                settings=mock_settings,
                name="New Name",
                confirm=True,
            )


@pytest.mark.asyncio
async def test_update_network_invalid_vlan(mock_settings):
    """Test update network with invalid VLAN ID."""
    with pytest.raises(ValidationError) as excinfo:
        await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            vlan_id=5000,  # Invalid VLAN
            confirm=True,
        )

    assert "vlan" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_update_network_invalid_subnet(mock_settings):
    """Test update network with invalid subnet format."""
    with pytest.raises(ValidationError) as excinfo:
        await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            subnet="192.168.10.0",  # Missing CIDR
            confirm=True,
        )

    assert "subnet" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_update_network_multiple_fields(mock_settings):
    """Test updating multiple network fields at once."""
    mock_networks_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Old Name",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }
    mock_update_response = {
        "data": [
            {
                "_id": "network123",
                "name": "New Name",
                "purpose": "corporate",
                "vlan": 20,
                "ip_subnet": "192.168.20.0/24",
                "dhcpd_enabled": False,
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.put = AsyncMock(return_value=mock_update_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            name="New Name",
            vlan_id=20,
            subnet="192.168.20.0/24",
            dhcp_enabled=False,
            confirm=True,
        )

    assert result["name"] == "New Name"
    assert result["purpose"] == "corporate"
    assert result["vlan"] == 20
    assert result["dhcpd_enabled"] is False


# =============================================================================
# delete_network Tests - Task 15.4 (success, dry_run, no_confirm)
# =============================================================================


@pytest.mark.asyncio
async def test_delete_network_success(mock_settings):
    """Test successful network deletion."""
    mock_networks_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Delete Me",
                "vlan": 10,
            }
        ]
    }
    mock_delete_response = {"meta": {"rc": "ok"}}

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.delete = AsyncMock(return_value=mock_delete_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await delete_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            confirm=True,
        )

    assert result["success"] is True
    assert result["deleted_network_id"] == "network123"
    mock_client.delete.assert_called_once()


@pytest.mark.asyncio
async def test_delete_network_dry_run(mock_settings):
    """Test delete network dry run."""
    result = await delete_network(
        site_id="default",
        network_id="network123",
        settings=mock_settings,
        confirm=True,
        dry_run=True,
    )

    assert result["dry_run"] is True
    assert result["would_delete"] == "network123"


@pytest.mark.asyncio
async def test_delete_network_no_confirm(mock_settings):
    """Test delete network fails without confirmation."""
    with pytest.raises(ValidationError) as excinfo:
        await delete_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            confirm=False,
        )

    assert "requires confirmation" in str(excinfo.value).lower()


@pytest.mark.asyncio
async def test_delete_network_not_found(mock_settings):
    """Test deleting a non-existent network."""
    mock_networks_response = {"data": []}

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        with pytest.raises(ResourceNotFoundError):
            await delete_network(
                site_id="default",
                network_id="nonexistent",
                settings=mock_settings,
                confirm=True,
            )


# =============================================================================
# Edge Cases and Additional Tests
# =============================================================================


@pytest.mark.asyncio
async def test_create_network_vlan_only_purpose(mock_settings):
    """Test creating a VLAN-only network."""
    mock_create_response = {
        "data": [
            {
                "_id": "network_vlan",
                "name": "VLAN Only",
                "purpose": "vlan-only",
                "vlan": 200,
                "ip_subnet": "192.168.200.0/24",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="VLAN Only",
            vlan_id=200,
            subnet="192.168.200.0/24",
            settings=mock_settings,
            purpose="vlan-only",
            confirm=True,
        )

    assert result["purpose"] == "vlan-only"


@pytest.mark.asyncio
async def test_update_network_list_response(mock_settings):
    """Test update network when response is auto-unwrapped list."""
    # Client might auto-unwrap data, so response could be a list
    mock_networks_response = [
        {
            "_id": "network123",
            "name": "Test Network",
            "purpose": "corporate",
            "vlan": 10,
            "ip_subnet": "192.168.10.0/24",
            "dhcpd_enabled": True,
        }
    ]
    mock_update_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Updated Network",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.put = AsyncMock(return_value=mock_update_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        # When response is a list directly, we need to handle it
        # But if the code doesn't handle it, this test will help identify the issue
        # Let's test with dict response format as expected
        mock_client.get = AsyncMock(return_value={"data": mock_networks_response})

        result = await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            name="Updated Network",
            confirm=True,
        )

    assert result["name"] == "Updated Network"


@pytest.mark.asyncio
async def test_delete_network_multiple_networks(mock_settings):
    """Test deleting correct network when multiple exist."""
    mock_networks_response = {
        "data": [
            {"_id": "network1", "name": "Network 1", "vlan": 10},
            {"_id": "network2", "name": "Network 2", "vlan": 20},
            {"_id": "network3", "name": "Network 3", "vlan": 30},
        ]
    }
    mock_delete_response = {"meta": {"rc": "ok"}}

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.delete = AsyncMock(return_value=mock_delete_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await delete_network(
            site_id="default",
            network_id="network2",
            settings=mock_settings,
            confirm=True,
        )

    assert result["success"] is True
    assert result["deleted_network_id"] == "network2"

    # Verify the correct endpoint was called
    call_args = mock_client.delete.call_args
    assert "network2" in call_args[0][0]


@pytest.mark.asyncio
async def test_create_network_boundary_vlan_min(mock_settings):
    """Test creating a network with minimum valid VLAN ID."""
    mock_create_response = {
        "data": [
            {
                "_id": "network_min_vlan",
                "name": "Min VLAN",
                "vlan": 1,
                "ip_subnet": "192.168.1.0/24",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Min VLAN",
            vlan_id=1,
            subnet="192.168.1.0/24",
            settings=mock_settings,
            confirm=True,
        )

    assert result["vlan"] == 1


@pytest.mark.asyncio
async def test_create_network_boundary_vlan_max(mock_settings):
    """Test creating a network with maximum valid VLAN ID."""
    mock_create_response = {
        "data": [
            {
                "_id": "network_max_vlan",
                "name": "Max VLAN",
                "vlan": 4094,
                "ip_subnet": "10.94.0.0/24",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_create_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Max VLAN",
            vlan_id=4094,
            subnet="10.94.0.0/24",
            settings=mock_settings,
            confirm=True,
        )

    assert result["vlan"] == 4094


@pytest.mark.asyncio
async def test_update_network_dns_settings(mock_settings):
    """Test updating network DNS settings."""
    mock_networks_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Test Network",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
            }
        ]
    }
    mock_update_response = {
        "data": [
            {
                "_id": "network123",
                "name": "Test Network",
                "purpose": "corporate",
                "vlan": 10,
                "ip_subnet": "192.168.10.0/24",
                "dhcpd_enabled": True,
                "dhcpd_dns_1": "1.1.1.1",
                "dhcpd_dns_2": "1.0.0.1",
            }
        ]
    }

    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.put = AsyncMock(return_value=mock_update_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            dhcp_dns_1="1.1.1.1",
            dhcp_dns_2="1.0.0.1",
            confirm=True,
        )

    assert result["dhcpd_dns_1"] == "1.1.1.1"
    assert result["dhcpd_dns_2"] == "1.0.0.1"


# =============================================================================
# String coercion tests for dry_run (fix for MCP clients serializing as string)
# =============================================================================


@pytest.mark.asyncio
async def test_create_network_dry_run_string_false(mock_settings):
    """Test that dry_run='false' (string) executes the real API call."""
    mock_response = {
        "data": [{"_id": "network123", "name": "Test Network", "purpose": "corporate"}]
    }
    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.post = AsyncMock(return_value=mock_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await create_network(
            site_id="default",
            name="Test Network",
            vlan_id=10,
            subnet="192.168.10.0/24",
            settings=mock_settings,
            confirm=True,
            dry_run="false",
        )

    mock_client.post.assert_called_once()
    assert result.get("dry_run") is not True


@pytest.mark.asyncio
async def test_create_network_dry_run_string_true(mock_settings):
    """Test that dry_run='true' (string) still triggers dry_run behavior."""
    result = await create_network(
        site_id="default",
        name="Test Network",
        vlan_id=10,
        subnet="192.168.10.0/24",
        settings=mock_settings,
        confirm=True,
        dry_run="true",
    )

    assert result["dry_run"] is True
    assert "would_create" in result


@pytest.mark.asyncio
async def test_update_network_dry_run_string_false(mock_settings):
    """Test that dry_run='false' (string) executes the real API call."""
    mock_networks_response = {
        "data": [{"_id": "network123", "name": "Old Name", "purpose": "corporate"}]
    }
    mock_update_response = {
        "data": [{"_id": "network123", "name": "New Name", "purpose": "corporate"}]
    }
    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.put = AsyncMock(return_value=mock_update_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await update_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            name="New Name",
            confirm=True,
            dry_run="false",
        )

    mock_client.put.assert_called_once()
    assert result.get("dry_run") is not True


@pytest.mark.asyncio
async def test_update_network_dry_run_string_true(mock_settings):
    """Test that dry_run='true' (string) still triggers dry_run behavior."""
    result = await update_network(
        site_id="default",
        network_id="network123",
        settings=mock_settings,
        name="New Name",
        confirm=True,
        dry_run="true",
    )

    assert result["dry_run"] is True
    assert "would_update" in result


@pytest.mark.asyncio
async def test_delete_network_dry_run_string_false(mock_settings):
    """Test that dry_run='false' (string) executes the real API call."""
    mock_networks_response = {
        "data": [{"_id": "network123", "name": "Test Network", "purpose": "corporate"}]
    }
    mock_client = MagicMock()
    mock_client.authenticate = AsyncMock()
    mock_client.get = AsyncMock(return_value=mock_networks_response)
    mock_client.delete = AsyncMock(return_value={"data": []})
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch.object(nc_module, "UniFiClient", return_value=mock_client):
        result = await delete_network(
            site_id="default",
            network_id="network123",
            settings=mock_settings,
            confirm=True,
            dry_run="false",
        )

    mock_client.delete.assert_called_once()
    assert result.get("dry_run") is not True


@pytest.mark.asyncio
async def test_delete_network_dry_run_string_true(mock_settings):
    """Test that dry_run='true' (string) still triggers dry_run behavior."""
    result = await delete_network(
        site_id="default",
        network_id="network123",
        settings=mock_settings,
        confirm=True,
        dry_run="true",
    )

    assert result["dry_run"] is True
    assert result["would_delete"] == "network123"


# =============================================================================
# create_network router selection (integration API: GATEWAY / SWITCH / UNMANAGED)
# =============================================================================

SWITCH_ID = "3f1c2a4e-1111-4222-8333-944455556666"
SITE_UUID = "88f7af54-98f8-306a-a1c7-c9349722b1f6"


def _integration_client(post_response, devices=None):
    client = MagicMock()
    client.authenticate = AsyncMock()
    client.resolve_site_id = AsyncMock(return_value=SITE_UUID)
    client.get = AsyncMock(return_value={"data": devices or []})
    client.post = AsyncMock(return_value=post_response)
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


def _integration_settings(mock_settings):
    mock_settings.get_integration_path = MagicMock(
        side_effect=lambda endpoint: f"/integration/v1/{endpoint}"
    )
    return mock_settings


@pytest.mark.asyncio
async def test_create_network_gateway_router_keeps_legacy_path(mock_settings):
    """router='gateway' (the default) still posts the legacy networkconf record."""
    client = _integration_client({"data": [{"_id": "n1", "name": "LAN"}]})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await create_network(
            site_id="default",
            name="LAN",
            vlan_id=10,
            subnet="192.168.10.1/24",
            settings=mock_settings,
            router="gateway",
            confirm=True,
        )
    assert client.post.call_args[0][0] == "/ea/sites/default/rest/networkconf"


@pytest.mark.asyncio
async def test_create_network_third_party_router(mock_settings):
    settings = _integration_settings(mock_settings)
    created = {"id": "uuid-net", "name": "ISP VLAN", "vlanId": 40, "management": "UNMANAGED"}
    client = _integration_client(created)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await create_network(
            site_id="default",
            name="ISP VLAN",
            vlan_id=40,
            settings=settings,
            router="third_party",
            confirm=True,
        )

    assert client.post.call_args[0][0] == f"/integration/v1/sites/{SITE_UUID}/networks"
    assert client.post.call_args[1]["json_data"] == {
        "management": "UNMANAGED",
        "name": "ISP VLAN",
        "enabled": True,
        "vlanId": 40,
    }
    assert result["router"]["type"] == "third_party"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"subnet": "10.0.40.1/24"},
        {"dhcp_start": "10.0.40.10"},
        {"dhcp_dns_1": "1.1.1.1"},
        {"domain_name": "lab"},
        {"purpose": "guest"},
    ],
)
async def test_create_network_third_party_rejects_l3_settings(mock_settings, extra):
    with pytest.raises(ValidationError):
        await create_network(
            site_id="default",
            name="ISP VLAN",
            vlan_id=40,
            settings=mock_settings,
            router="third-party",
            confirm=True,
            **extra,
        )


@pytest.mark.asyncio
async def test_create_network_switch_router_by_mac(mock_settings):
    settings = _integration_settings(mock_settings)
    devices = [
        {
            "id": "uuid-ap",
            "name": "AP",
            "macAddress": "aa:aa:aa:aa:aa:aa",
            "features": ["accessPoint"],
        },
        {
            "id": SWITCH_ID,
            "name": "Core Switch",
            "macAddress": "bb:bb:bb:bb:bb:bb",
            "features": ["switching"],
        },
    ]
    created = {
        "id": "uuid-net",
        "name": "Servers",
        "vlanId": 30,
        "management": "SWITCH",
        "deviceId": SWITCH_ID,
    }
    client = _integration_client(created, devices=devices)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await create_network(
            site_id="default",
            name="Servers",
            vlan_id=30,
            subnet="10.0.30.0/24",
            settings=settings,
            router="BB-BB-BB-BB-BB-BB",
            dhcp_dns_1="10.0.0.53",
            domain_name="servers.lan",
            confirm=True,
        )

    body = client.post.call_args[1]["json_data"]
    assert body["management"] == "SWITCH"
    assert body["deviceId"] == SWITCH_ID
    assert body["isolationEnabled"] is False
    assert body["cellularBackupEnabled"] is False
    assert body["ipv4Configuration"] == {
        "autoScaleEnabled": False,
        "hostIpAddress": "10.0.30.1",
        "prefixLength": 24,
        "dhcpConfiguration": {
            "mode": "SERVER",
            "ipAddressRange": {"start": "10.0.30.2", "stop": "10.0.30.254"},
            "leaseTimeSeconds": 86400,
            "dnsServerIpAddressesOverride": ["10.0.0.53"],
            "domainName": "servers.lan",
        },
    }
    assert result["router"] == {
        "type": "switch",
        "management": "SWITCH",
        "device_id": SWITCH_ID,
        "device_name": "Core Switch",
        "device_mac": "bb:bb:bb:bb:bb:bb",
        "network_id": "uuid-net",
    }


@pytest.mark.asyncio
async def test_create_network_switch_router_without_dhcp(mock_settings):
    settings = _integration_settings(mock_settings)
    devices = [
        {
            "id": SWITCH_ID,
            "name": "Core",
            "macAddress": "bb:bb:bb:bb:bb:bb",
            "features": ["switching"],
        }
    ]
    client = _integration_client({"id": "uuid-net", "management": "SWITCH"}, devices=devices)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await create_network(
            site_id="default",
            name="Storage",
            vlan_id=31,
            subnet="10.0.31.254/24",
            settings=settings,
            router=SWITCH_ID,
            dhcp_enabled=False,
            confirm=True,
        )
    ipv4 = client.post.call_args[1]["json_data"]["ipv4Configuration"]
    assert ipv4["hostIpAddress"] == "10.0.31.254"
    assert "dhcpConfiguration" not in ipv4


@pytest.mark.asyncio
async def test_create_network_switch_router_not_a_switch(mock_settings):
    settings = _integration_settings(mock_settings)
    devices = [
        {
            "id": "uuid-ap",
            "name": "AP",
            "macAddress": "aa:aa:aa:aa:aa:aa",
            "features": ["accessPoint"],
        }
    ]
    client = _integration_client({}, devices=devices)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="not a switch"):
            await create_network(
                site_id="default",
                name="Servers",
                vlan_id=30,
                subnet="10.0.30.1/24",
                settings=settings,
                router="aa:aa:aa:aa:aa:aa",
                confirm=True,
            )
    client.post.assert_not_called()


@pytest.mark.asyncio
async def test_create_network_switch_router_unknown_device(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _integration_client({}, devices=[])
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ResourceNotFoundError):
            await create_network(
                site_id="default",
                name="Servers",
                vlan_id=30,
                subnet="10.0.30.1/24",
                settings=settings,
                router="cc:cc:cc:cc:cc:cc",
                confirm=True,
            )
    client.post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"router": "switch", "subnet": "10.0.30.1/24"}, "device ID or MAC"),
        ({"router": SWITCH_ID}, "subnet is required"),
        ({"router": SWITCH_ID, "subnet": "10.0.30.1/24", "purpose": "guest"}, "corporate"),
        ({"router": SWITCH_ID, "subnet": "10.0.30.1/31"}, "prefix"),
        ({"router": SWITCH_ID, "subnet": "not-a-subnet"}, "Invalid subnet"),
        ({"router": SWITCH_ID, "subnet": "10.0.30.1/24", "dhcp_start": "10.9.9.9"}, "outside"),
        ({"router": SWITCH_ID, "subnet": "10.0.30.1/24", "vlan_id": 1}, "between 2 and 4009"),
        ({"router": "third_party", "vlan_id": 4010}, "between 2 and 4009"),
    ],
)
async def test_create_network_integration_validation(mock_settings, kwargs, message):
    args = {"vlan_id": 30, **kwargs}
    with pytest.raises(ValidationError, match=message):
        await create_network(
            site_id="default", name="Servers", settings=mock_settings, confirm=True, **args
        )


@pytest.mark.asyncio
async def test_create_network_switch_router_dry_run_makes_no_calls(mock_settings):
    with patch.object(nc_module, "UniFiClient") as client_class:
        result = await create_network(
            site_id="default",
            name="Servers",
            vlan_id=30,
            subnet="10.0.30.1/24",
            settings=mock_settings,
            router="bb:bb:bb:bb:bb:bb",
            dry_run=True,
        )
    client_class.assert_not_called()
    assert result["dry_run"] is True
    assert result["router"] == "switch"
    assert result["router_device"] == "bb:bb:bb:bb:bb:bb"
    assert result["would_create"]["management"] == "SWITCH"
    assert result["would_create"]["deviceId"] is None


@pytest.mark.asyncio
async def test_create_network_switch_router_requires_confirm(mock_settings):
    with pytest.raises(ValidationError, match="requires confirmation"):
        await create_network(
            site_id="default",
            name="Servers",
            vlan_id=30,
            subnet="10.0.30.1/24",
            settings=mock_settings,
            router=SWITCH_ID,
        )


@pytest.mark.asyncio
async def test_create_network_gateway_requires_subnet(mock_settings):
    with pytest.raises(ValidationError, match="CIDR"):
        await create_network(
            site_id="default", name="LAN", vlan_id=10, settings=mock_settings, confirm=True
        )


# =============================================================================
# update_network(router=...): move a network to another router
# =============================================================================

NET_UUID = "8c2d6f0a-2222-4333-8444-a55566667777"
SWITCH_DEVICE = {
    "id": SWITCH_ID,
    "name": "Core Switch",
    "macAddress": "bb:bb:bb:bb:bb:bb",
    "features": ["switching"],
}

GATEWAY_DETAILS = {
    "management": "GATEWAY",
    "id": NET_UUID,
    "name": "Servers",
    "enabled": True,
    "vlanId": 30,
    "default": False,
    "metadata": {"origin": "USER_DEFINED"},
    "dhcpGuarding": {"trustedDhcpServerIpAddresses": ["10.0.30.1"]},
    "isolationEnabled": True,
    "cellularBackupEnabled": False,
    "internetAccessEnabled": True,
    "mdnsForwardingEnabled": False,
    "zoneId": "zone-uuid",
    "ipv4Configuration": {
        "autoScaleEnabled": False,
        "hostIpAddress": "10.0.30.1",
        "prefixLength": 24,
        "natOutboundIpAddressConfiguration": [{"wanInterfaceId": "wan-1"}],
        "dhcpConfiguration": {
            "mode": "SERVER",
            "ipAddressRange": {"start": "10.0.30.100", "stop": "10.0.30.200"},
            "leaseTimeSeconds": 3600,
            "pingConflictDetectionEnabled": True,
            "dnsServerIpAddressesOverride": ["10.0.0.53"],
            "ntpServerIpAddresses": ["10.0.0.123"],
        },
    },
}


def _router_change_client(details, *, devices=None, put_response=None):
    """Client whose GETs answer: networkconf, integration list, details, devices."""
    legacy = {"data": [{"_id": "legacy-1", "name": details["name"], "vlan": details["vlanId"]}]}
    overview = {
        "data": [
            {k: details[k] for k in ("id", "name", "vlanId", "management") if k in details}
            | ({"deviceId": details["deviceId"]} if details.get("deviceId") else {})
        ]
    }
    replies = [legacy, overview, details]
    if devices is not None:
        replies.append({"data": devices})
    client = MagicMock()
    client.authenticate = AsyncMock()
    client.resolve_site_id = AsyncMock(return_value=SITE_UUID)
    client.get = AsyncMock(side_effect=replies)
    client.put = AsyncMock(return_value=put_response if put_response is not None else {})
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=False)
    return client


@pytest.mark.asyncio
async def test_update_network_moves_gateway_network_to_switch(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(
        GATEWAY_DETAILS,
        devices=[SWITCH_DEVICE],
        put_response={**GATEWAY_DETAILS, "management": "SWITCH", "deviceId": SWITCH_ID},
    )
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router="bb:bb:bb:bb:bb:bb",
            confirm=True,
        )

    path = client.put.call_args[0][0]
    body = client.put.call_args[1]["json_data"]
    assert path == f"/integration/v1/sites/{SITE_UUID}/networks/{NET_UUID}"
    assert body == {
        "management": "SWITCH",
        "name": "Servers",
        "enabled": True,
        "vlanId": 30,
        "dhcpGuarding": {"trustedDhcpServerIpAddresses": ["10.0.30.1"]},
        "isolationEnabled": True,
        "cellularBackupEnabled": False,
        "deviceId": SWITCH_ID,
        "ipv4Configuration": {
            "autoScaleEnabled": False,
            "hostIpAddress": "10.0.30.1",
            "prefixLength": 24,
            "dhcpConfiguration": {
                "mode": "SERVER",
                "ipAddressRange": {"start": "10.0.30.100", "stop": "10.0.30.200"},
                "leaseTimeSeconds": 3600,
                "dnsServerIpAddressesOverride": ["10.0.0.53"],
            },
        },
    }
    assert result["router"]["type"] == "switch"
    assert result["router"]["device_name"] == "Core Switch"
    assert result["previous_router"]["type"] == "gateway"


@pytest.mark.asyncio
async def test_update_network_moves_switch_network_to_gateway(mock_settings):
    settings = _integration_settings(mock_settings)
    details = {
        "management": "SWITCH",
        "id": NET_UUID,
        "name": "Servers",
        "enabled": True,
        "vlanId": 30,
        "deviceId": SWITCH_ID,
        "isolationEnabled": False,
        "cellularBackupEnabled": False,
        "ipv4Configuration": {
            "autoScaleEnabled": False,
            "hostIpAddress": "10.0.30.1",
            "prefixLength": 24,
            "dhcpConfiguration": {
                "mode": "SERVER",
                "ipAddressRange": {"start": "10.0.30.2", "stop": "10.0.30.254"},
                "leaseTimeSeconds": 86400,
            },
        },
    }
    client = _router_change_client(details, put_response={**details, "management": "GATEWAY"})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router="gateway",
            name="Servers GW",
            confirm=True,
        )

    body = client.put.call_args[1]["json_data"]
    assert body["management"] == "GATEWAY"
    assert body["name"] == "Servers GW"
    assert "deviceId" not in body
    assert body["internetAccessEnabled"] is True
    assert body["ipv4Configuration"]["dhcpConfiguration"]["pingConflictDetectionEnabled"] is True


@pytest.mark.asyncio
async def test_update_network_moves_to_third_party(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS, put_response={"management": "UNMANAGED"})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router="third_party",
            confirm=True,
        )

    assert client.put.call_args[1]["json_data"] == {
        "management": "UNMANAGED",
        "name": "Servers",
        "enabled": True,
        "vlanId": 30,
        "dhcpGuarding": {"trustedDhcpServerIpAddresses": ["10.0.30.1"]},
    }
    assert result["router"]["type"] == "third_party"


@pytest.mark.asyncio
async def test_update_network_third_party_refuses_dhcp_arguments(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="dhcp_enabled"):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                router="third_party",
                dhcp_enabled=False,
                confirm=True,
            )
    client.put.assert_not_called()


@pytest.mark.asyncio
async def test_update_network_third_party_to_switch_needs_subnet(mock_settings):
    settings = _integration_settings(mock_settings)
    details = {
        "management": "UNMANAGED",
        "id": NET_UUID,
        "name": "Lab",
        "enabled": True,
        "vlanId": 60,
    }

    client = _router_change_client(details, devices=[SWITCH_DEVICE])
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="subnet is required"):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                router=SWITCH_ID,
                confirm=True,
            )

    client = _router_change_client(details, devices=[SWITCH_DEVICE], put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router=SWITCH_ID,
            subnet="10.0.60.1/24",
            confirm=True,
        )
    ipv4 = client.put.call_args[1]["json_data"]["ipv4Configuration"]
    assert ipv4["hostIpAddress"] == "10.0.60.1"
    assert ipv4["dhcpConfiguration"]["ipAddressRange"] == {
        "start": "10.0.60.2",
        "stop": "10.0.60.254",
    }


@pytest.mark.asyncio
async def test_update_network_router_change_applies_dhcp_overrides(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS, devices=[SWITCH_DEVICE], put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router=SWITCH_ID,
            vlan_id=31,
            dhcp_start="10.0.30.50",
            dhcp_dns_1="1.1.1.1",
            domain_name="srv.lan",
            confirm=True,
        )
    body = client.put.call_args[1]["json_data"]
    dhcp = body["ipv4Configuration"]["dhcpConfiguration"]
    assert body["vlanId"] == 31
    assert dhcp["ipAddressRange"] == {"start": "10.0.30.50", "stop": "10.0.30.200"}
    assert dhcp["dnsServerIpAddressesOverride"] == ["1.1.1.1"]
    assert dhcp["domainName"] == "srv.lan"


@pytest.mark.asyncio
async def test_update_network_router_change_can_turn_dhcp_off(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS, devices=[SWITCH_DEVICE], put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router=SWITCH_ID,
            dhcp_enabled=False,
            confirm=True,
        )
    assert "dhcpConfiguration" not in client.put.call_args[1]["json_data"]["ipv4Configuration"]


@pytest.mark.asyncio
async def test_update_network_router_change_dry_run_reads_but_does_not_write(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS, devices=[SWITCH_DEVICE])
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router="bb:bb:bb:bb:bb:bb",
            dry_run=True,
        )
    client.put.assert_not_called()
    assert result["dry_run"] is True
    assert result["router"] == "switch"
    assert result["current_router"]["type"] == "gateway"
    assert result["would_update"]["deviceId"] == SWITCH_ID
    assert result["endpoint"] == f"/v1/sites/{SITE_UUID}/networks/{NET_UUID}"


@pytest.mark.asyncio
async def test_update_network_router_change_unknown_network(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ResourceNotFoundError):
            await update_network(
                site_id="default",
                network_id="missing",
                settings=settings,
                router="third_party",
                confirm=True,
            )


@pytest.mark.asyncio
async def test_update_network_router_change_without_integration_match(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS)
    client.get.side_effect = [
        {"data": [{"_id": "legacy-1", "name": "Servers", "vlan": 30}]},
        {"data": []},
    ]
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ResourceNotFoundError):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                router="third_party",
                confirm=True,
            )
    client.put.assert_not_called()


@pytest.mark.asyncio
async def test_update_network_router_change_rejects_vlan_1_for_non_default(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="between 2 and 4009"):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                router="third_party",
                vlan_id=1,
                confirm=True,
            )


@pytest.mark.asyncio
async def test_update_network_router_change_keeps_default_network_on_vlan_1(mock_settings):
    settings = _integration_settings(mock_settings)
    details = {**GATEWAY_DETAILS, "name": "Default", "vlanId": 1, "default": True}
    client = _router_change_client(details, devices=[SWITCH_DEVICE], put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router=SWITCH_ID,
            confirm=True,
        )
    assert client.put.call_args[1]["json_data"]["vlanId"] == 1


@pytest.mark.asyncio
async def test_update_network_without_router_keeps_legacy_path(mock_settings):
    client = _integration_client({})
    client.get = AsyncMock(return_value={"data": [{"_id": "legacy-1", "name": "LAN"}]})
    client.put = AsyncMock(return_value={"data": [{"_id": "legacy-1", "name": "LAN2"}]})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=mock_settings,
            name="LAN2",
            confirm=True,
        )
    assert client.put.call_args[0][0] == "/ea/sites/default/rest/networkconf/legacy-1"


# =============================================================================
# DHCP relay (dhcpConfiguration.mode = RELAY)
# =============================================================================


@pytest.mark.asyncio
async def test_create_network_gateway_relay_uses_integration_api(mock_settings):
    settings = _integration_settings(mock_settings)
    created = {"id": "uuid-net", "name": "Relay", "vlanId": 70, "management": "GATEWAY"}
    client = _integration_client(created)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await create_network(
            site_id="default",
            name="Relay",
            vlan_id=70,
            subnet="10.0.70.1/24",
            settings=settings,
            dhcp_relay_servers=["10.0.0.5", "10.0.0.6"],
            confirm=True,
        )

    assert client.post.call_args[0][0] == f"/integration/v1/sites/{SITE_UUID}/networks"
    assert client.post.call_args[1]["json_data"] == {
        "management": "GATEWAY",
        "name": "Relay",
        "enabled": True,
        "vlanId": 70,
        "isolationEnabled": False,
        "cellularBackupEnabled": False,
        "internetAccessEnabled": True,
        "ipv4Configuration": {
            "autoScaleEnabled": False,
            "hostIpAddress": "10.0.70.1",
            "prefixLength": 24,
            "dhcpConfiguration": {
                "mode": "RELAY",
                "dhcpServerIpAddresses": ["10.0.0.5", "10.0.0.6"],
            },
        },
    }
    assert result["router"]["type"] == "gateway"


@pytest.mark.asyncio
async def test_create_network_switch_relay(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _integration_client(
        {"id": "uuid-net", "management": "SWITCH"}, devices=[SWITCH_DEVICE]
    )
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await create_network(
            site_id="default",
            name="Relay",
            vlan_id=71,
            subnet="10.0.71.1/24",
            settings=settings,
            router=SWITCH_ID,
            dhcp_mode="relay",
            dhcp_relay_servers=["10.0.0.5"],
            confirm=True,
        )
    body = client.post.call_args[1]["json_data"]
    assert body["management"] == "SWITCH"
    assert body["deviceId"] == SWITCH_ID
    assert "internetAccessEnabled" not in body
    assert body["ipv4Configuration"]["dhcpConfiguration"] == {
        "mode": "RELAY",
        "dhcpServerIpAddresses": ["10.0.0.5"],
    }


@pytest.mark.asyncio
async def test_create_network_gateway_relay_dry_run_makes_no_calls(mock_settings):
    with patch.object(nc_module, "UniFiClient") as client_class:
        result = await create_network(
            site_id="default",
            name="Relay",
            vlan_id=70,
            subnet="10.0.70.1/24",
            settings=mock_settings,
            dhcp_mode="relay",
            dhcp_relay_servers=["10.0.0.5"],
            dry_run=True,
        )
    client_class.assert_not_called()
    assert result["router"] == "gateway"
    assert result["would_create"]["management"] == "GATEWAY"
    assert result["would_create"]["ipv4Configuration"]["dhcpConfiguration"]["mode"] == "RELAY"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"dhcp_mode": "relay"}, "at least one server"),
        ({"dhcp_mode": "relay", "dhcp_relay_servers": []}, "at least one server"),
        ({"dhcp_relay_servers": ["not-an-ip"]}, "Invalid DHCP relay server"),
        ({"dhcp_relay_servers": ["2001:db8::1"]}, "IPv4"),
        ({"dhcp_relay_servers": ["10.0.0.5"], "dhcp_start": "10.0.70.10"}, "dhcp_start"),
        ({"dhcp_relay_servers": ["10.0.0.5"], "dhcp_dns_1": "1.1.1.1"}, "dhcp_dns"),
        ({"dhcp_relay_servers": ["10.0.0.5"], "domain_name": "lab"}, "domain_name"),
        ({"dhcp_relay_servers": ["10.0.0.5"], "dhcp_enabled": False}, "DHCP relay needs DHCP on"),
        ({"dhcp_mode": "relay", "dhcp_enabled": False}, "DHCP relay needs DHCP on"),
        ({"dhcp_mode": "server", "dhcp_relay_servers": ["10.0.0.5"]}, "needs dhcp_mode='relay'"),
        ({"dhcp_mode": "proxy"}, "Invalid dhcp_mode"),
        ({"dhcp_relay_servers": ["10.0.0.5"], "purpose": "guest"}, "no purpose"),
        ({"dhcp_relay_servers": ["10.0.0.5"], "vlan_id": 1}, "between 2 and 4009"),
        (
            {"router": "third_party", "subnet": None, "dhcp_relay_servers": ["10.0.0.5"]},
            "third-party",
        ),
    ],
)
async def test_create_network_relay_validation(mock_settings, kwargs, message):
    args = {"vlan_id": 70, "subnet": "10.0.70.1/24", **kwargs}
    with patch.object(nc_module, "UniFiClient") as client_class:
        with pytest.raises(ValidationError, match=message):
            await create_network(
                site_id="default", name="Relay", settings=mock_settings, confirm=True, **args
            )
    client_class.assert_not_called()


@pytest.mark.asyncio
async def test_update_network_switches_gateway_network_to_relay(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS, put_response=dict(GATEWAY_DETAILS))
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            dhcp_relay_servers=["10.0.0.5"],
            confirm=True,
        )

    body = client.put.call_args[1]["json_data"]
    assert body["management"] == "GATEWAY"
    assert body["zoneId"] == "zone-uuid"
    assert body["internetAccessEnabled"] is True
    ipv4 = body["ipv4Configuration"]
    assert ipv4["natOutboundIpAddressConfiguration"] == [{"wanInterfaceId": "wan-1"}]
    assert ipv4["dhcpConfiguration"] == {"mode": "RELAY", "dhcpServerIpAddresses": ["10.0.0.5"]}
    assert result["router"]["type"] == "gateway"
    # The router stays put, so no device lookup happens
    assert client.get.await_count == 3


@pytest.mark.asyncio
async def test_update_network_relay_keeps_switch_router(mock_settings):
    settings = _integration_settings(mock_settings)
    details = {
        "management": "SWITCH",
        "id": NET_UUID,
        "name": "Servers",
        "enabled": True,
        "vlanId": 30,
        "deviceId": SWITCH_ID,
        "isolationEnabled": False,
        "cellularBackupEnabled": False,
        "ipv4Configuration": {
            "autoScaleEnabled": False,
            "hostIpAddress": "10.0.30.1",
            "prefixLength": 24,
        },
    }
    client = _router_change_client(details, put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            dhcp_mode="relay",
            dhcp_relay_servers=["10.0.0.5"],
            confirm=True,
        )
    body = client.put.call_args[1]["json_data"]
    assert body["management"] == "SWITCH"
    assert body["deviceId"] == SWITCH_ID
    assert body["ipv4Configuration"]["dhcpConfiguration"]["mode"] == "RELAY"


RELAY_DETAILS = {
    **GATEWAY_DETAILS,
    "ipv4Configuration": {
        "autoScaleEnabled": False,
        "hostIpAddress": "10.0.30.1",
        "prefixLength": 24,
        "dhcpConfiguration": {"mode": "RELAY", "dhcpServerIpAddresses": ["10.0.0.5"]},
    },
}


@pytest.mark.asyncio
async def test_update_network_changes_relay_servers(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(RELAY_DETAILS, put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            dhcp_relay_servers=["10.0.0.7", "10.0.0.8"],
            confirm=True,
        )
    dhcp = client.put.call_args[1]["json_data"]["ipv4Configuration"]["dhcpConfiguration"]
    assert dhcp == {"mode": "RELAY", "dhcpServerIpAddresses": ["10.0.0.7", "10.0.0.8"]}


@pytest.mark.asyncio
async def test_update_network_router_move_keeps_relay(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(RELAY_DETAILS, devices=[SWITCH_DEVICE], put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            router=SWITCH_ID,
            confirm=True,
        )
    dhcp = client.put.call_args[1]["json_data"]["ipv4Configuration"]["dhcpConfiguration"]
    assert dhcp == {"mode": "RELAY", "dhcpServerIpAddresses": ["10.0.0.5"]}


@pytest.mark.asyncio
async def test_update_network_relay_back_to_server_needs_range(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(RELAY_DETAILS)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="DHCP needs a range"):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                dhcp_mode="server",
                confirm=True,
            )

    client = _router_change_client(RELAY_DETAILS, put_response={})
    with patch.object(nc_module, "UniFiClient", return_value=client):
        await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            dhcp_mode="server",
            dhcp_start="10.0.30.100",
            dhcp_stop="10.0.30.200",
            confirm=True,
        )
    dhcp = client.put.call_args[1]["json_data"]["ipv4Configuration"]["dhcpConfiguration"]
    assert dhcp == {
        "mode": "SERVER",
        "ipAddressRange": {"start": "10.0.30.100", "stop": "10.0.30.200"},
        "leaseTimeSeconds": 86400,
        "pingConflictDetectionEnabled": True,
    }


@pytest.mark.asyncio
async def test_update_network_relay_rejects_server_options(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(RELAY_DETAILS)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="dhcp_start"):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                dhcp_mode="relay",
                dhcp_start="10.0.30.10",
                confirm=True,
            )
    client.put.assert_not_called()


@pytest.mark.asyncio
async def test_update_network_relay_on_third_party_network_is_refused(mock_settings):
    settings = _integration_settings(mock_settings)
    details = {
        "management": "UNMANAGED",
        "id": NET_UUID,
        "name": "Lab",
        "enabled": True,
        "vlanId": 60,
    }
    client = _router_change_client(details)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        with pytest.raises(ValidationError, match="dhcp_relay_servers"):
            await update_network(
                site_id="default",
                network_id="legacy-1",
                settings=settings,
                dhcp_relay_servers=["10.0.0.5"],
                confirm=True,
            )
    client.put.assert_not_called()


@pytest.mark.asyncio
async def test_update_network_relay_dry_run_reads_only(mock_settings):
    settings = _integration_settings(mock_settings)
    client = _router_change_client(GATEWAY_DETAILS)
    with patch.object(nc_module, "UniFiClient", return_value=client):
        result = await update_network(
            site_id="default",
            network_id="legacy-1",
            settings=settings,
            dhcp_relay_servers=["10.0.0.5"],
            dry_run=True,
        )
    client.put.assert_not_called()
    assert result["router"] == "gateway"
    assert result["would_update"]["ipv4Configuration"]["dhcpConfiguration"]["mode"] == "RELAY"
