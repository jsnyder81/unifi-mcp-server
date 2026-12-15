"""Network information MCP tools."""

from typing import Any

from ..api import UniFiClient
from ..config import Settings
from ..models import Network
from ..utils import (
    APIError,
    AuthenticationError,
    NetworkError,
    ResourceNotFoundError,
    get_logger,
    sanitize_log_message,
    validate_limit_offset,
    validate_site_id,
)
from ..utils.tool_kind import read_tool
from .devices import _list_integration_devices

#: Integration API ``management`` values and the router each one means.
ROUTER_TYPES: dict[str, str] = {
    "GATEWAY": "gateway",
    "SWITCH": "switch",
    "UNMANAGED": "third_party",
}

_INTEGRATION_NETWORK_PAGE_SIZE = 200


async def _list_integration_networks(
    client: UniFiClient, settings: Settings, site_id: str
) -> list[dict[str, Any]]:
    """List every network of a site through the integration API.

    The integration API (``/v1/sites/{siteId}/networks``) is the only documented
    source of a network's router: its ``management`` field and, for a network
    routed by a Layer 3 switch, ``deviceId``. The legacy ``rest/networkconf``
    record does not document either.

    Args:
        client: Authenticated UniFi client
        settings: Application settings
        site_id: Site identifier, resolved to the controller's UUID first

    Returns:
        Network overview records in the integration API's shape
    """
    resolved_site_id = await client.resolve_site_id(site_id)
    networks: list[dict[str, Any]] = []
    offset = 0
    while True:
        response = await client.get(
            settings.get_integration_path(f"sites/{resolved_site_id}/networks"),
            params={"offset": offset, "limit": _INTEGRATION_NETWORK_PAGE_SIZE},
        )
        batch = response if isinstance(response, list) else response.get("data", [])
        if not batch:
            break
        networks.extend(batch)
        if len(batch) < _INTEGRATION_NETWORK_PAGE_SIZE:
            break
        offset += len(batch)
    return networks


def _match_integration_network(
    legacy: dict[str, Any], integration_networks: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Find the integration API record for a legacy ``networkconf`` record.

    The two APIs use different IDs, so the match is on name and VLAN. The
    default network has no VLAN in the legacy record and ``vlanId`` 1 in the
    integration API.

    Args:
        legacy: Raw ``rest/networkconf`` record
        integration_networks: Records from ``_list_integration_networks``

    Returns:
        The matching integration record, or None
    """
    name = legacy.get("name")
    raw_vlan = legacy.get("vlan")
    try:
        vlan = int(raw_vlan) if raw_vlan not in (None, "") else 1
    except (TypeError, ValueError):
        vlan = 1
    candidates = [n for n in integration_networks if n.get("name") == name]
    for network in candidates:
        if network.get("vlanId") == vlan:
            return network
    return candidates[0] if len(candidates) == 1 else None


def _router_summary(
    integration_network: dict[str, Any], devices: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Describe which device routes a network.

    Args:
        integration_network: Integration API network record
        devices: Integration API device records, used to name a routing switch

    Returns:
        ``type`` (gateway, switch or third_party), the raw ``management`` value,
        ``device_id``, ``device_name``, ``device_mac`` and the integration
        ``network_id``
    """
    management = str(integration_network.get("management") or "").upper()
    device_id = integration_network.get("deviceId")
    summary: dict[str, Any] = {
        "type": ROUTER_TYPES.get(management, management.lower() or None),
        "management": management or None,
        "device_id": device_id,
        "device_name": None,
        "device_mac": None,
        "network_id": integration_network.get("id"),
    }
    if device_id and devices:
        for device in devices:
            if device.get("id") == device_id:
                summary["device_name"] = device.get("name")
                summary["device_mac"] = device.get("macAddress")
                break
    return summary


async def _lookup_routers(
    client: UniFiClient, settings: Settings, site_id: str, legacy_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Look up the router of each legacy network record with one integration API pass.

    Args:
        client: Authenticated UniFi client
        settings: Application settings
        site_id: Site identifier
        legacy_records: Raw ``rest/networkconf`` records

    Returns:
        One entry per record, in order: ``{"router": {...}}``, or
        ``{"router": None, "router_error": "..."}`` when the integration API
        cannot answer for that record
    """
    if not legacy_records:
        return []
    try:
        integration_networks = await _list_integration_networks(client, settings, site_id)
        matches = [_match_integration_network(r, integration_networks) for r in legacy_records]
        devices = None
        if any(m and m.get("deviceId") for m in matches):
            devices = await _list_integration_devices(client, settings, site_id)
    except (APIError, AuthenticationError, NetworkError) as exc:
        failure = {"router": None, "router_error": f"Integration API lookup failed: {exc}"}
        return [dict(failure) for _ in legacy_records]
    return [
        (
            {"router": _router_summary(match, devices)}
            if match is not None
            else {
                "router": None,
                "router_error": "No integration API network matches this name and VLAN",
            }
        )
        for match in matches
    ]


async def _lookup_dhcp_mode(
    client: UniFiClient, settings: Settings, site_id: str, router: dict[str, Any]
) -> dict[str, Any]:
    """Read a network's DHCP mode from its full integration API record.

    Args:
        client: Authenticated UniFi client
        settings: Application settings
        site_id: Site identifier
        router: The ``{"router": ...}`` entry from ``_lookup_routers``

    Returns:
        ``dhcp_mode`` (server, relay, off, or None) and ``dhcp_relay_servers``
    """
    unknown: dict[str, Any] = {"dhcp_mode": None, "dhcp_relay_servers": []}
    summary = router.get("router")
    if not summary or summary.get("management") not in ("GATEWAY", "SWITCH"):
        return unknown
    try:
        resolved_site_id = await client.resolve_site_id(site_id)
        response = await client.get(
            settings.get_integration_path(
                f"sites/{resolved_site_id}/networks/{summary['network_id']}"
            )
        )
    except (APIError, AuthenticationError, NetworkError):
        return unknown
    record = response.get("data", response) if isinstance(response, dict) else {}
    if isinstance(record, list):
        record = record[0] if record else {}
    if not isinstance(record, dict) or not isinstance(record.get("ipv4Configuration"), dict):
        return unknown
    dhcp = record["ipv4Configuration"].get("dhcpConfiguration")
    if not dhcp:
        return {"dhcp_mode": "off", "dhcp_relay_servers": []}
    if str(dhcp.get("mode", "")).upper() == "RELAY":
        return {
            "dhcp_mode": "relay",
            "dhcp_relay_servers": list(dhcp.get("dhcpServerIpAddresses") or []),
        }
    return {"dhcp_mode": "server", "dhcp_relay_servers": []}


@read_tool
async def get_network_details(site_id: str, network_id: str, settings: Settings) -> dict[str, Any]:
    """Get detailed network configuration, including which device routes it.

    The ``router`` field comes from the integration API
    (``/v1/sites/{siteId}/networks``) and describes who routes the network:

    - ``type``: ``gateway`` (the UniFi gateway), ``switch`` (a Layer 3
      switch) or ``third_party`` (no UniFi router; the integration API calls
      this ``UNMANAGED``)
    - ``management``: the raw integration API value (GATEWAY, SWITCH, UNMANAGED)
    - ``device_id``, ``device_name``, ``device_mac``: the routing switch,
      set only when ``type`` is ``switch``
    - ``network_id``: the network's integration API UUID, which differs from
      the legacy ``id``

    The record is matched to the legacy network on name and VLAN. When the
    integration API cannot answer (older firmware, no match), ``router`` is
    None and ``router_error`` says why.

    ``dhcp_mode`` (``server``, ``relay``, ``off``, or None when unknown or the
    network is third-party routed) and ``dhcp_relay_servers`` come from the
    integration API's full network record, which also covers DHCP relay. The
    legacy ``dhcpd_*`` fields describe only a DHCP server.

    Args:
        site_id: Site identifier
        network_id: Network identifier (the legacy ``_id``)
        settings: Application settings

    Returns:
        Network details dictionary with ``router``

    Raises:
        ResourceNotFoundError: If network not found
    """
    site_id = validate_site_id(site_id)
    logger = get_logger(__name__, settings.log_level)

    async with UniFiClient(settings) as client:
        await client.authenticate()

        response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
        networks_data = response.get("data", []) if isinstance(response, dict) else response

        for network_data in networks_data:
            if network_data.get("_id") == network_id:
                network = Network(**network_data)
                details = network.model_dump()
                (router,) = await _lookup_routers(client, settings, site_id, [network_data])
                details.update(router)
                details.update(await _lookup_dhcp_mode(client, settings, site_id, router))
                logger.info(sanitize_log_message(f"Retrieved network details for {network_id}"))
                return details

        raise ResourceNotFoundError("network", network_id)


@read_tool
async def list_vlans(
    site_id: str,
    settings: Settings,
    limit: int | None = None,
    offset: int | None = None,
) -> list[dict[str, Any]]:
    """List all VLANs in a site, with the router of each.

    Each entry has the ``router`` object that ``get_network_details``
    returns (or ``router: None`` and ``router_error``). The routers come from
    one integration API list, plus a device list when a switch routes any
    network.

    Args:
        site_id: Site identifier
        settings: Application settings
        limit: Maximum number of VLANs to return
        offset: Number of VLANs to skip

    Returns:
        List of VLAN dictionaries
    """
    site_id = validate_site_id(site_id)
    limit, offset = validate_limit_offset(limit, offset)
    logger = get_logger(__name__, settings.log_level)

    async with UniFiClient(settings) as client:
        await client.authenticate()

        response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
        networks_data = response.get("data", []) if isinstance(response, dict) else response

        # Return all networks (not just those with vlan_id set)
        # Local gateway API may not populate vlan_id for all network types
        logger.debug(sanitize_log_message(f"Found {len(networks_data)} networks before pagination"))

        # Apply pagination
        paginated = networks_data[offset : offset + limit]

        # Parse into Network models and add each network's router
        routers = await _lookup_routers(client, settings, site_id, paginated)
        networks = [
            {**Network(**n).model_dump(), **router}
            for n, router in zip(paginated, routers, strict=True)
        ]

        logger.info(sanitize_log_message(f"Retrieved {len(networks)} VLANs for site '{site_id}'"))
        return networks


@read_tool
async def get_subnet_info(site_id: str, network_id: str, settings: Settings) -> dict[str, Any]:
    """Get subnet and DHCP information for a network.

    Args:
        site_id: Site identifier
        network_id: Network identifier
        settings: Application settings

    Returns:
        Subnet and DHCP information dictionary

    Raises:
        ResourceNotFoundError: If network not found
    """
    site_id = validate_site_id(site_id)
    logger = get_logger(__name__, settings.log_level)

    async with UniFiClient(settings) as client:
        await client.authenticate()

        response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
        networks_data = response.get("data", []) if isinstance(response, dict) else response

        for network_data in networks_data:
            if network_data.get("_id") == network_id:
                # Extract subnet and DHCP information
                subnet_info = {
                    "network_id": network_id,
                    "name": network_data.get("name"),
                    "ip_subnet": network_data.get("ip_subnet"),
                    # networkconf stores the VLAN under "vlan"
                    "vlan_id": network_data.get("vlan"),
                    "dhcpd_enabled": network_data.get("dhcpd_enabled", False),
                    "dhcpd_start": network_data.get("dhcpd_start"),
                    "dhcpd_stop": network_data.get("dhcpd_stop"),
                    "dhcpd_leasetime": network_data.get("dhcpd_leasetime"),
                    "dhcpd_dns_1": network_data.get("dhcpd_dns_1"),
                    "dhcpd_dns_2": network_data.get("dhcpd_dns_2"),
                    "dhcpd_dns_3": network_data.get("dhcpd_dns_3"),
                    "dhcpd_dns_4": network_data.get("dhcpd_dns_4"),
                    "dhcpd_gateway": network_data.get("dhcpd_gateway"),
                    "domain_name": network_data.get("domain_name"),
                }
                logger.info(sanitize_log_message(f"Retrieved subnet info for network {network_id}"))
                return subnet_info

        raise ResourceNotFoundError("network", network_id)


@read_tool
async def get_network_statistics(site_id: str, settings: Settings) -> dict[str, Any]:
    """Retrieve network usage statistics for a site.

    Args:
        site_id: Site identifier
        settings: Application settings

    Returns:
        Network statistics dictionary
    """
    site_id = validate_site_id(site_id)
    logger = get_logger(__name__, settings.log_level)

    async with UniFiClient(settings) as client:
        await client.authenticate()

        # Get network configurations
        networks_response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
        networks_data = (
            networks_response.get("data", [])
            if isinstance(networks_response, dict)
            else networks_response
        )

        # Get active clients to count usage per network
        clients_response = await client.get(f"/ea/sites/{site_id}/sta")
        clients_data = (
            clients_response.get("data", [])
            if isinstance(clients_response, dict)
            else clients_response
        )

        # Calculate statistics per network
        network_stats = []
        for network in networks_data:
            network_id = network.get("_id")
            # networkconf stores the VLAN under "vlan"; reading the
            # non-existent "vlan_id" made every network's VLAN None, and the
            # old vlan-based client match then paired None == None — every
            # untagged client counted against every network, so each row
            # reported the site total. Match on network_id, which both the
            # networkconf and the sta records actually carry.
            vlan_id = network.get("vlan")

            clients_on_network = [c for c in clients_data if c.get("network_id") == network_id]

            # Wired clients report their counters under the "wired-" keys,
            # not tx_bytes/rx_bytes — without the fallback a network of
            # servers reports zero traffic.
            total_tx = sum(
                c.get("tx_bytes") or c.get("wired-tx_bytes") or 0 for c in clients_on_network
            )
            total_rx = sum(
                c.get("rx_bytes") or c.get("wired-rx_bytes") or 0 for c in clients_on_network
            )

            network_stats.append(
                {
                    "network_id": network_id,
                    "name": network.get("name"),
                    "vlan_id": vlan_id,
                    "client_count": len(clients_on_network),
                    "total_tx_bytes": total_tx,
                    "total_rx_bytes": total_rx,
                    "total_bytes": total_tx + total_rx,
                }
            )

        logger.info(sanitize_log_message(f"Retrieved network statistics for site '{site_id}'"))
        return {"site_id": site_id, "networks": network_stats}
