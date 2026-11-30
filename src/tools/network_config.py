"""Network configuration MCP tools."""

import ipaddress
import re
from typing import Any, cast

from ..api import UniFiClient
from ..config import Settings
from ..utils import (
    ResourceNotFoundError,
    ValidationError,
    coerce_bool,
    get_logger,
    log_audit,
    sanitize_log_message,
    validate_confirmation,
    validate_site_id,
)
from ..utils.tool_kind import write_tool
from .devices import _list_integration_devices
from .networks import (
    ROUTER_TYPES,
    _list_integration_networks,
    _match_integration_network,
    _router_summary,
)

_ROUTER_GATEWAY = "gateway"
_ROUTER_THIRD_PARTY = "third_party"
_ROUTER_ALIASES = {
    "gateway": _ROUTER_GATEWAY,
    "default": _ROUTER_GATEWAY,
    "third_party": _ROUTER_THIRD_PARTY,
    "third-party": _ROUTER_THIRD_PARTY,
    "thirdparty": _ROUTER_THIRD_PARTY,
    "unmanaged": _ROUTER_THIRD_PARTY,
}
_MANAGEMENT_FOR_ROUTER = {v: k for k, v in ROUTER_TYPES.items()}
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
_DEFAULT_LEASE_SECONDS = 86400
# Integration API network limits (UniFi Network API 11.1.58, ``Create or update Network``)
_INTEGRATION_VLAN_MIN = 2
_INTEGRATION_VLAN_MAX = 4009


def _normalize_mac(value: str) -> str:
    return re.sub(r"[^0-9a-f]", "", value.lower())


def _ipv4_configuration_from_subnet(
    subnet: str,
    dhcp_enabled: bool,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
    *,
    gateway: bool = False,
) -> dict[str, Any]:
    """Build the ``ipv4Configuration`` of a switch- or gateway-routed network.

    Args:
        subnet: The switch's address and prefix (``10.0.20.1/24``). A network
            address (``10.0.20.0/24``) gives the switch the first host address.
        dhcp_enabled: Run a DHCP server on the switch
        dhcp_start: DHCP range start; defaults to the first free host address
        dhcp_stop: DHCP range stop; defaults to the last free host address
        dns_servers: DNS servers handed out by DHCP (at most 4)
        domain_name: Domain name handed out by DHCP
        gateway: Build the gateway variant, whose DHCP server also needs
            ``pingConflictDetectionEnabled``

    Returns:
        The ``Switch Managed`` or ``Gateway Managed IPv4 Configuration`` object

    Raises:
        ValidationError: If the subnet or DHCP range is invalid
    """
    try:
        interface = ipaddress.ip_interface(subnet)
    except ValueError as exc:
        raise ValidationError(f"Invalid subnet '{subnet}': {exc}") from exc
    if interface.version != 4:
        raise ValidationError(f"Invalid subnet '{subnet}'. Must be an IPv4 CIDR")
    network = interface.network
    if not 8 <= network.prefixlen <= 30:
        raise ValidationError(f"Invalid prefix /{network.prefixlen}. Must be between /8 and /30")
    host = interface.ip
    if host == network.network_address:
        host = network.network_address + 1
    if host == network.broadcast_address:
        raise ValidationError(f"Invalid subnet '{subnet}'. The router address is the broadcast")

    config: dict[str, Any] = {
        "autoScaleEnabled": False,
        "hostIpAddress": str(host),
        "prefixLength": network.prefixlen,
    }
    if not dhcp_enabled:
        return config

    first = network.network_address + 1
    if first == host:
        first += 1
    last = network.broadcast_address - 1
    if last == host:
        last -= 1
    start = dhcp_start or str(first)
    stop = dhcp_stop or str(last)
    for label, value in (("dhcp_start", start), ("dhcp_stop", stop)):
        try:
            address = ipaddress.ip_address(value)
        except ValueError as exc:
            raise ValidationError(f"Invalid {label} '{value}': {exc}") from exc
        if address not in network:
            raise ValidationError(f"{label} '{value}' is outside the subnet {network}")

    dhcp: dict[str, Any] = {
        "mode": "SERVER",
        "ipAddressRange": {"start": start, "stop": stop},
        "leaseTimeSeconds": _DEFAULT_LEASE_SECONDS,
    }
    if gateway:
        dhcp["pingConflictDetectionEnabled"] = True
    if dns_servers:
        dhcp["dnsServerIpAddressesOverride"] = dns_servers
    if domain_name:
        dhcp["domainName"] = domain_name
    config["dhcpConfiguration"] = dhcp
    return config


async def _resolve_routing_switch(
    client: UniFiClient, settings: Settings, site_id: str, identifier: str
) -> dict[str, Any]:
    """Find the switch named as a network's router.

    Args:
        client: Authenticated UniFi client
        settings: Application settings
        site_id: Site identifier
        identifier: The switch's integration API device ID or its MAC address

    Returns:
        The integration API device record

    Raises:
        ResourceNotFoundError: If no device has that ID or MAC
        ValidationError: If the device is not a switch
    """
    devices = await _list_integration_devices(client, settings, site_id)
    wanted_mac = _normalize_mac(identifier)
    for device in devices:
        mac = device.get("macAddress") or device.get("mac") or ""
        if device.get("id") == identifier or (
            len(wanted_mac) == 12 and _normalize_mac(mac) == wanted_mac
        ):
            features = {str(name).lower() for name in device.get("features") or []}
            if "switching" not in features:
                raise ValidationError(
                    f"Device '{device.get('name') or identifier}' is not a switch, so it "
                    "cannot route a network. Use router='gateway' or router='third_party'"
                )
            return device
    raise ResourceNotFoundError("device", identifier)


@write_tool
async def create_network(
    site_id: str,
    name: str,
    vlan_id: int,
    settings: Settings,
    subnet: str | None = None,
    router: str = "gateway",
    purpose: str = "corporate",
    dhcp_enabled: bool = True,
    dhcp_start: str | None = None,
    dhcp_stop: str | None = None,
    dhcp_dns_1: str | None = None,
    dhcp_dns_2: str | None = None,
    dhcp_dns_3: str | None = None,
    dhcp_dns_4: str | None = None,
    domain_name: str | None = None,
    confirm: bool | str = False,
    dry_run: bool | str = False,
) -> dict[str, Any]:
    """Create a new network/VLAN and choose which device routes it.

    ``router`` picks the router, as the Router menu in the UniFi UI does:

    - ``"gateway"`` (default): the UniFi gateway routes the network. Uses the
      legacy ``rest/networkconf`` API, so ``purpose`` and every DHCP option apply,
      and the reply is the raw legacy record.
    - ``"third_party"``: a router outside UniFi routes it, and UniFi only
      carries the VLAN. Creates an integration API ``UNMANAGED`` network. Do not
      pass ``subnet``, DHCP ranges, DNS or ``domain_name``.
    - A switch's device ID (from ``list_devices``) or MAC address: that
      Layer 3 switch routes the network. Creates an integration API ``SWITCH``
      network; ``subnet`` is the switch's address on it. ``purpose`` must be
      ``corporate``. The controller rejects a switch without Layer 3 routing.

    Third-party and switch routers use ``POST /v1/sites/{siteId}/networks``
    (UniFi Network API 11.0+), allow VLAN 2-4009 and return the integration
    API record (camelCase) with a ``router`` summary added. Verified against
    the 11.1.58 spec and mocks only, not on hardware.

    Args:
        site_id: Site identifier
        name: Network name
        vlan_id: VLAN ID (1-4094 for the gateway, 2-4009 otherwise)
        settings: Application settings
        subnet: Network subnet in CIDR notation (e.g., "192.168.1.1/24").
            Required for the gateway and switch routers.
        router: "gateway", "third_party", or a switch's device ID or MAC
        purpose: Network purpose (corporate, guest, vlan-only, wan). Gateway only.
        dhcp_enabled: Enable DHCP server
        dhcp_start: DHCP range start IP
        dhcp_stop: DHCP range stop IP
        dhcp_dns_1: Primary DNS server
        dhcp_dns_2: Secondary DNS server
        dhcp_dns_3: Tertiary DNS server
        dhcp_dns_4: Quaternary DNS server
        domain_name: Domain name for DHCP
        confirm: Confirmation flag (must be True to execute)
        dry_run: If True, validate but don't create the network

    Returns:
        Created network dictionary or dry-run result

    Raises:
        ConfirmationRequiredError: If confirm is not True
        ValidationError: If validation fails
    """
    site_id = validate_site_id(site_id)
    validate_confirmation(confirm, "network configuration operation", dry_run)
    dry_run = coerce_bool(dry_run)
    logger = get_logger(__name__, settings.log_level)

    router_key = (router or _ROUTER_GATEWAY).strip()
    if router_key.lower() == "switch":
        raise ValidationError(
            "router='switch' needs the switch itself: pass its device ID or MAC address"
        )
    router_type = _ROUTER_ALIASES.get(router_key.lower(), "switch")
    if router_type != _ROUTER_GATEWAY:
        return await _create_integration_network(
            site_id=site_id,
            name=name,
            vlan_id=vlan_id,
            settings=settings,
            subnet=subnet,
            router_type=router_type,
            switch_identifier=router_key if router_type == "switch" else None,
            purpose=purpose,
            dhcp_enabled=dhcp_enabled,
            dhcp_start=dhcp_start,
            dhcp_stop=dhcp_stop,
            dns_servers=[d for d in (dhcp_dns_1, dhcp_dns_2, dhcp_dns_3, dhcp_dns_4) if d],
            domain_name=domain_name,
            dry_run=dry_run,
        )

    # Validate VLAN ID
    if not 1 <= vlan_id <= 4094:
        raise ValidationError(f"Invalid VLAN ID {vlan_id}. Must be between 1 and 4094")

    # Validate purpose
    valid_purposes = ["corporate", "guest", "vlan-only", "wan"]
    if purpose not in valid_purposes:
        raise ValidationError(f"Invalid purpose '{purpose}'. Must be one of: {valid_purposes}")

    # Validate subnet format
    if not subnet or "/" not in subnet:
        raise ValidationError(f"Invalid subnet '{subnet}'. Must be in CIDR notation")

    # Build network data
    network_data = {
        "name": name,
        "purpose": purpose,
        "vlan_enabled": True,
        "vlan": vlan_id,
        "ip_subnet": subnet,
        "dhcpd_enabled": dhcp_enabled,
    }

    if dhcp_enabled:
        if dhcp_start:
            network_data["dhcpd_start"] = dhcp_start
        if dhcp_stop:
            network_data["dhcpd_stop"] = dhcp_stop
        if dhcp_dns_1:
            network_data["dhcpd_dns_1"] = dhcp_dns_1
        if dhcp_dns_2:
            network_data["dhcpd_dns_2"] = dhcp_dns_2
        if dhcp_dns_3:
            network_data["dhcpd_dns_3"] = dhcp_dns_3
        if dhcp_dns_4:
            network_data["dhcpd_dns_4"] = dhcp_dns_4
        if domain_name:
            network_data["domain_name"] = domain_name

    # Log parameters for audit
    parameters = {
        "site_id": site_id,
        "name": name,
        "vlan_id": vlan_id,
        "subnet": subnet,
        "purpose": purpose,
        "dhcp_enabled": dhcp_enabled,
        "dhcp_start": dhcp_start,
        "dhcp_stop": dhcp_stop,
    }

    if dry_run:
        logger.info(
            sanitize_log_message(f"DRY RUN: Would create network '{name}' in site '{site_id}'")
        )
        log_audit(
            operation="create_network",
            parameters=parameters,
            result="dry_run",
            site_id=site_id,
            dry_run=True,
        )
        return {"dry_run": True, "would_create": network_data}

    try:
        async with UniFiClient(settings) as client:
            await client.authenticate()

            response = await client.post(
                f"/ea/sites/{site_id}/rest/networkconf", json_data=network_data
            )
            if isinstance(response, list):
                created_network = response[0] if response else {}
            else:
                _raw = response.get("data", response)
                created_network = _raw[0] if isinstance(_raw, list) else _raw

            logger.info(sanitize_log_message(f"Created network '{name}' in site '{site_id}'"))
            log_audit(
                operation="create_network",
                parameters=parameters,
                result="success",
                site_id=site_id,
            )

            return cast(dict[str, Any], created_network)

    except Exception as e:
        logger.error(sanitize_log_message(f"Failed to create network '{name}': {e}"))
        log_audit(
            operation="create_network",
            parameters=parameters,
            result="failed",
            site_id=site_id,
        )
        raise


async def _create_integration_network(
    *,
    site_id: str,
    name: str,
    vlan_id: int,
    settings: Settings,
    subnet: str | None,
    router_type: str,
    switch_identifier: str | None,
    purpose: str,
    dhcp_enabled: bool,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Create a third-party or switch-routed network through the integration API.

    The caller has already checked ``confirm`` and resolved ``dry_run``.

    Returns:
        The created integration API record with a ``router`` summary, or the
        dry-run plan
    """
    logger = get_logger(__name__, settings.log_level)
    if not _INTEGRATION_VLAN_MIN <= vlan_id <= _INTEGRATION_VLAN_MAX:
        raise ValidationError(
            f"Invalid VLAN ID {vlan_id}. A {router_type} network needs a VLAN between "
            f"{_INTEGRATION_VLAN_MIN} and {_INTEGRATION_VLAN_MAX}"
        )

    body: dict[str, Any] = {
        "management": _MANAGEMENT_FOR_ROUTER[router_type],
        "name": name,
        "enabled": True,
        "vlanId": vlan_id,
    }

    if router_type == _ROUTER_THIRD_PARTY:
        if purpose not in ("corporate", "vlan-only"):
            raise ValidationError(
                f"purpose '{purpose}' needs the UniFi gateway as router. A third-party "
                "router network only carries the VLAN"
            )
        unused = {
            "subnet": subnet,
            "dhcp_start": dhcp_start,
            "dhcp_stop": dhcp_stop,
            "dhcp_dns": dns_servers or None,
            "domain_name": domain_name,
        }
        given = [key for key, value in unused.items() if value]
        if given:
            raise ValidationError(
                f"{', '.join(given)} cannot be set when a third-party router routes the "
                "network; configure addressing and DHCP on that router"
            )
    else:
        if purpose != "corporate":
            raise ValidationError(
                f"purpose '{purpose}' needs the UniFi gateway as router. A switch-routed "
                "network must be 'corporate'"
            )
        if not subnet:
            raise ValidationError("subnet is required when a switch routes the network")
        if len(dns_servers) > 4:
            raise ValidationError("At most 4 DHCP DNS servers are allowed")
        body["deviceId"] = (
            switch_identifier if switch_identifier and _UUID_RE.match(switch_identifier) else None
        )
        body["isolationEnabled"] = False
        body["cellularBackupEnabled"] = False
        body["ipv4Configuration"] = _ipv4_configuration_from_subnet(
            subnet, dhcp_enabled, dhcp_start, dhcp_stop, dns_servers, domain_name
        )

    if dry_run:
        logger.info(
            sanitize_log_message(
                f"DRY RUN: Would create {router_type}-routed network '{name}' in site '{site_id}'"
            )
        )
        plan: dict[str, Any] = {
            "dry_run": True,
            "router": router_type,
            "endpoint": f"/v1/sites/{site_id}/networks",
            "would_create": body,
        }
        if router_type == "switch" and body["deviceId"] is None:
            plan["router_device"] = switch_identifier
            plan["note"] = "deviceId is resolved from the switch's MAC address at run time"
        return plan

    async with UniFiClient(settings) as client:
        await client.authenticate()
        devices: list[dict[str, Any]] | None = None
        if router_type == "switch" and switch_identifier:
            switch = await _resolve_routing_switch(client, settings, site_id, switch_identifier)
            body["deviceId"] = switch.get("id")
            devices = [switch]
        resolved_site_id = await client.resolve_site_id(site_id)
        response = await client.post(
            settings.get_integration_path(f"sites/{resolved_site_id}/networks"),
            json_data=body,
        )
        raw = response.get("data", response) if isinstance(response, dict) else response
        created = raw[0] if isinstance(raw, list) and raw else raw
        created = dict(created) if isinstance(created, dict) else {}
        if created:
            created.setdefault("management", body["management"])
            if router_type == "switch":
                created.setdefault("deviceId", body["deviceId"])
            created["router"] = _router_summary(created, devices)
        logger.info(
            sanitize_log_message(
                f"Created {router_type}-routed network '{name}' in site '{site_id}'"
            )
        )
        return created


# Fields each router type's ``ipv4Configuration`` and DHCP server accept (11.1.58 spec)
_SWITCH_IPV4_FIELDS = (
    "autoScaleEnabled",
    "hostIpAddress",
    "prefixLength",
    "additionalHostIpSubnets",
)
_GATEWAY_IPV4_FIELDS = (*_SWITCH_IPV4_FIELDS, "natOutboundIpAddressConfiguration")
_SWITCH_DHCP_SERVER_FIELDS = (
    "ipAddressRange",
    "gatewayIpAddressOverride",
    "dnsServerIpAddressesOverride",
    "leaseTimeSeconds",
    "domainName",
)
_GATEWAY_DHCP_SERVER_FIELDS = (
    *_SWITCH_DHCP_SERVER_FIELDS,
    "pingConflictDetectionEnabled",
    "pxeConfiguration",
    "ntpServerIpAddresses",
    "option43Value",
    "tftpServerAddress",
    "timeOffsetSeconds",
    "wpadUrl",
    "winsServerIpAddresses",
)
_GATEWAY_ONLY_FIELDS = ("zoneId", "mdnsForwardingEnabled", "ipv6Configuration")


def _convert_ipv4_configuration(
    current: dict[str, Any],
    *,
    gateway: bool,
    dhcp_enabled: bool | None,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
) -> dict[str, Any]:
    """Carry an existing ``ipv4Configuration`` over to another router type.

    Fields the target type does not accept are dropped, and the DHCP
    arguments given to ``update_network`` are applied on top.

    Raises:
        ValidationError: If DHCP is turned on without a range to use
    """
    allowed = _GATEWAY_IPV4_FIELDS if gateway else _SWITCH_IPV4_FIELDS
    config = {key: current[key] for key in allowed if key in current}
    config.setdefault("autoScaleEnabled", False)

    dhcp_current = current.get("dhcpConfiguration") or None
    wants_dhcp = dhcp_enabled if dhcp_enabled is not None else dhcp_current is not None
    if not wants_dhcp:
        return config

    if dhcp_current and str(dhcp_current.get("mode", "")).upper() == "RELAY":
        dhcp: dict[str, Any] = {
            "mode": "RELAY",
            "dhcpServerIpAddresses": list(dhcp_current.get("dhcpServerIpAddresses") or []),
        }
    else:
        server_fields = _GATEWAY_DHCP_SERVER_FIELDS if gateway else _SWITCH_DHCP_SERVER_FIELDS
        dhcp = {"mode": "SERVER"}
        dhcp.update(
            {k: dhcp_current[k] for k in server_fields if dhcp_current and k in dhcp_current}
        )
        dhcp.setdefault("leaseTimeSeconds", _DEFAULT_LEASE_SECONDS)
        if gateway:
            dhcp.setdefault("pingConflictDetectionEnabled", True)
        address_range = dict(dhcp.get("ipAddressRange") or {})
        if dhcp_start:
            address_range["start"] = dhcp_start
        if dhcp_stop:
            address_range["stop"] = dhcp_stop
        if not address_range.get("start") or not address_range.get("stop"):
            raise ValidationError(
                "DHCP needs a range: pass dhcp_start and dhcp_stop, or a subnet to derive one"
            )
        dhcp["ipAddressRange"] = address_range
        if dns_servers:
            dhcp["dnsServerIpAddressesOverride"] = dns_servers
        if domain_name:
            dhcp["domainName"] = domain_name
    config["dhcpConfiguration"] = dhcp
    return config


def _router_change_body(
    current: dict[str, Any],
    *,
    router_type: str,
    device_id: str | None,
    name: str | None,
    vlan_id: int | None,
    subnet: str | None,
    dhcp_enabled: bool | None,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
) -> dict[str, Any]:
    """Build the integration API PUT body that moves a network to a new router.

    Args:
        current: The network's integration API details (``GET /networks/{id}``)
        router_type: ``gateway``, ``switch`` or ``third_party``
        device_id: The routing switch's device ID, for ``switch``
        name: New name, or None to keep it
        vlan_id: New VLAN ID, or None to keep it
        subnet: New router address and prefix; required when the network has
            no IPv4 configuration yet (a third-party network)
        dhcp_enabled: Turn DHCP on or off, or None to keep the current state
        dhcp_start: New DHCP range start
        dhcp_stop: New DHCP range stop
        dns_servers: DNS servers handed out by DHCP; empty keeps the current ones
        domain_name: Domain name handed out by DHCP

    Returns:
        The full ``Create or update Network`` body for the new router

    Raises:
        ValidationError: If the change is not possible with the given values
    """
    new_vlan = vlan_id if vlan_id is not None else current.get("vlanId")
    is_default = bool(current.get("default"))
    minimum = 1 if is_default else _INTEGRATION_VLAN_MIN
    if not isinstance(new_vlan, int) or not minimum <= new_vlan <= _INTEGRATION_VLAN_MAX:
        raise ValidationError(
            f"Invalid VLAN ID {new_vlan}. Must be between {minimum} and {_INTEGRATION_VLAN_MAX}"
        )

    body: dict[str, Any] = {
        "management": _MANAGEMENT_FOR_ROUTER[router_type],
        "name": name if name is not None else current.get("name"),
        "enabled": current.get("enabled", True),
        "vlanId": new_vlan,
    }
    if current.get("dhcpGuarding"):
        body["dhcpGuarding"] = current["dhcpGuarding"]

    if router_type == _ROUTER_THIRD_PARTY:
        given = [
            key
            for key, value in {
                "subnet": subnet,
                "dhcp_enabled": dhcp_enabled,
                "dhcp_start": dhcp_start,
                "dhcp_stop": dhcp_stop,
                "dhcp_dns": dns_servers or None,
                "domain_name": domain_name,
            }.items()
            if value is not None
        ]
        if given:
            raise ValidationError(
                f"{', '.join(given)} cannot be set when a third-party router routes the "
                "network; configure addressing and DHCP on that router"
            )
        return body

    gateway = router_type == _ROUTER_GATEWAY
    if len(dns_servers) > 4:
        raise ValidationError("At most 4 DHCP DNS servers are allowed")
    current_ipv4 = current.get("ipv4Configuration") or None
    if subnet:
        wants_dhcp = (
            dhcp_enabled
            if dhcp_enabled is not None
            else bool(current_ipv4 and current_ipv4.get("dhcpConfiguration"))
            or current_ipv4 is None
        )
        ipv4 = _ipv4_configuration_from_subnet(
            subnet, wants_dhcp, dhcp_start, dhcp_stop, dns_servers, domain_name, gateway=gateway
        )
    elif current_ipv4:
        ipv4 = _convert_ipv4_configuration(
            current_ipv4,
            gateway=gateway,
            dhcp_enabled=dhcp_enabled,
            dhcp_start=dhcp_start,
            dhcp_stop=dhcp_stop,
            dns_servers=dns_servers,
            domain_name=domain_name,
        )
    else:
        raise ValidationError(
            f"subnet is required to move a third-party router network to the {router_type}"
        )

    body["isolationEnabled"] = bool(current.get("isolationEnabled", False))
    body["cellularBackupEnabled"] = bool(current.get("cellularBackupEnabled", False))
    body["ipv4Configuration"] = ipv4
    if gateway:
        body["internetAccessEnabled"] = bool(current.get("internetAccessEnabled", True))
        if str(current.get("management", "")).upper() == "GATEWAY":
            body.update({k: current[k] for k in _GATEWAY_ONLY_FIELDS if current.get(k) is not None})
    else:
        body["deviceId"] = device_id
    return body


async def _change_network_router(
    *,
    site_id: str,
    network_id: str,
    settings: Settings,
    router: str,
    name: str | None,
    vlan_id: int | None,
    subnet: str | None,
    dhcp_enabled: bool | None,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Move a network to another router through the integration API.

    Reads the legacy record, finds its integration API network, reads that
    network in full and PUTs the converted object back. A dry run makes the
    same GET requests and returns the PUT body without sending it.

    Returns:
        The updated integration API record with a ``router`` summary, or the
        dry-run plan
    """
    logger = get_logger(__name__, settings.log_level)
    router_key = router.strip()
    if router_key.lower() == "switch":
        raise ValidationError(
            "router='switch' needs the switch itself: pass its device ID or MAC address"
        )
    router_type = _ROUTER_ALIASES.get(router_key.lower(), "switch")

    async with UniFiClient(settings) as client:
        await client.authenticate()

        response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
        legacy_networks = response if isinstance(response, list) else response.get("data", [])
        legacy = next((n for n in legacy_networks if n.get("_id") == network_id), None)
        if legacy is None:
            raise ResourceNotFoundError("network", network_id)

        match = _match_integration_network(
            legacy, await _list_integration_networks(client, settings, site_id)
        )
        if match is None or not match.get("id"):
            raise ResourceNotFoundError("integration API network", network_id)
        resolved_site_id = await client.resolve_site_id(site_id)
        path = settings.get_integration_path(f"sites/{resolved_site_id}/networks/{match['id']}")
        details = await client.get(path)
        current = details.get("data", details) if isinstance(details, dict) else {}
        if isinstance(current, list):
            current = current[0] if current else {}
        current = {**match, **(current or {})}

        devices: list[dict[str, Any]] | None = None
        device_id = None
        if router_type == "switch":
            switch = await _resolve_routing_switch(client, settings, site_id, router_key)
            device_id = switch.get("id")
            devices = [switch]

        body = _router_change_body(
            current,
            router_type=router_type,
            device_id=device_id,
            name=name,
            vlan_id=vlan_id,
            subnet=subnet,
            dhcp_enabled=dhcp_enabled,
            dhcp_start=dhcp_start,
            dhcp_stop=dhcp_stop,
            dns_servers=dns_servers,
            domain_name=domain_name,
        )
        previous = _router_summary(current)

        if dry_run:
            logger.info(
                sanitize_log_message(
                    f"DRY RUN: Would move network '{network_id}' to a {router_type} router"
                )
            )
            return {
                "dry_run": True,
                "router": router_type,
                "current_router": previous,
                "endpoint": f"/v1/sites/{resolved_site_id}/networks/{match['id']}",
                "would_update": body,
            }

        updated = await client.put(path, json_data=body)
        raw = updated.get("data", updated) if isinstance(updated, dict) else updated
        result = raw[0] if isinstance(raw, list) and raw else raw
        result = dict(result) if isinstance(result, dict) else {}
        result.setdefault("management", body["management"])
        if device_id:
            result.setdefault("deviceId", device_id)
        result.setdefault("id", match["id"])
        result["router"] = _router_summary(result, devices)
        result["previous_router"] = previous
        logger.info(sanitize_log_message(f"Moved network '{network_id}' to a {router_type} router"))
        return result


@write_tool
async def update_network(
    site_id: str,
    network_id: str,
    settings: Settings,
    name: str | None = None,
    vlan_id: int | None = None,
    subnet: str | None = None,
    dhcp_enabled: bool | None = None,
    dhcp_start: str | None = None,
    dhcp_stop: str | None = None,
    dhcp_dns_1: str | None = None,
    dhcp_dns_2: str | None = None,
    dhcp_dns_3: str | None = None,
    dhcp_dns_4: str | None = None,
    domain_name: str | None = None,
    router: str | None = None,
    confirm: bool | str = False,
    dry_run: bool | str = False,
) -> dict[str, Any]:
    """Update an existing network, or move it to another router.

    Note: Network purpose (corporate, guest, vlan-only) cannot be changed after
    creation. To change purpose, delete and recreate the network.

    Without ``router`` the tool updates the legacy ``rest/networkconf``
    record, as before. With ``router`` (``"gateway"``, ``"third_party"``, or a
    Layer 3 switch's device ID or MAC) it moves the network to that router
    through the integration API (``PUT /v1/sites/{siteId}/networks/{id}``),
    applying the other arguments in the same request:

    - The current integration record is read and converted: the address,
      prefix, DHCP range, DNS, isolation and cellular backup settings carry
      over, and fields the new router type does not accept are dropped.
    - Moving a third-party network to the gateway or a switch needs ``subnet``.
      Moving to a third-party router refuses subnet and DHCP arguments.
    - A dry run reads the network (GET only) and returns the PUT body.
    - The reply is the integration record (camelCase) with ``router`` and
      ``previous_router`` summaries.

    The router change is verified against the UniFi Network API 11.1.58 spec
    and mocks only, not on hardware; the controller may refuse some moves.

    Args:
        site_id: Site identifier
        network_id: Network ID
        settings: Application settings
        name: New network name
        vlan_id: New VLAN ID (1-4094)
        subnet: New subnet in CIDR notation
        dhcp_enabled: Enable/disable DHCP
        dhcp_start: New DHCP range start IP
        dhcp_stop: New DHCP range stop IP
        dhcp_dns_1: New primary DNS server
        dhcp_dns_2: New secondary DNS server
        dhcp_dns_3: New tertiary DNS server
        dhcp_dns_4: New quaternary DNS server
        domain_name: New domain name
        router: Move the network to this router: "gateway", "third_party", or a
            switch's device ID or MAC. None (default) keeps the router.
        confirm: Confirmation flag (must be True to execute)
        dry_run: If True, validate but don't update the network

    Returns:
        Updated network dictionary or dry-run result

    Raises:
        ConfirmationRequiredError: If confirm is not True
        ResourceNotFoundError: If network not found
    """
    site_id = validate_site_id(site_id)
    validate_confirmation(confirm, "network configuration operation", dry_run)
    dry_run = coerce_bool(dry_run)
    logger = get_logger(__name__, settings.log_level)

    # Validate VLAN ID if provided
    if vlan_id is not None and not 1 <= vlan_id <= 4094:
        raise ValidationError(f"Invalid VLAN ID {vlan_id}. Must be between 1 and 4094")

    # Validate subnet format if provided
    if subnet is not None and "/" not in subnet:
        raise ValidationError(f"Invalid subnet '{subnet}'. Must be in CIDR notation")

    if router is not None:
        return await _change_network_router(
            site_id=site_id,
            network_id=network_id,
            settings=settings,
            router=router,
            name=name,
            vlan_id=vlan_id,
            subnet=subnet,
            dhcp_enabled=dhcp_enabled,
            dhcp_start=dhcp_start,
            dhcp_stop=dhcp_stop,
            dns_servers=[d for d in (dhcp_dns_1, dhcp_dns_2, dhcp_dns_3, dhcp_dns_4) if d],
            domain_name=domain_name,
            dry_run=dry_run,
        )

    parameters = {
        "site_id": site_id,
        "network_id": network_id,
        "name": name,
        "vlan_id": vlan_id,
        "subnet": subnet,
        "dhcp_enabled": dhcp_enabled,
        "dhcp_start": dhcp_start,
        "dhcp_stop": dhcp_stop,
        "dhcp_dns_1": dhcp_dns_1,
        "dhcp_dns_2": dhcp_dns_2,
        "dhcp_dns_3": dhcp_dns_3,
        "dhcp_dns_4": dhcp_dns_4,
        "domain_name": domain_name,
    }

    if dry_run:
        logger.info(
            sanitize_log_message(
                f"DRY RUN: Would update network '{network_id}' in site '{site_id}'"
            )
        )
        log_audit(
            operation="update_network",
            parameters=parameters,
            result="dry_run",
            site_id=site_id,
            dry_run=True,
        )
        return {"dry_run": True, "would_update": parameters}

    try:
        async with UniFiClient(settings) as client:
            await client.authenticate()

            # Get existing network
            response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
            networks_data: list[dict[str, Any]] = (
                response if isinstance(response, list) else response.get("data", [])
            )

            existing_network = None
            for network in networks_data:
                if network.get("_id") == network_id:
                    existing_network = network
                    break

            if not existing_network:
                raise ResourceNotFoundError("network", network_id)

            # Build update data
            update_data = existing_network.copy()

            if name is not None:
                update_data["name"] = name
            if vlan_id is not None:
                update_data["vlan_enabled"] = True
                update_data["vlan"] = vlan_id
            if subnet is not None:
                update_data["ip_subnet"] = subnet
            if dhcp_enabled is not None:
                update_data["dhcpd_enabled"] = dhcp_enabled
            if dhcp_start is not None:
                update_data["dhcpd_start"] = dhcp_start
            if dhcp_stop is not None:
                update_data["dhcpd_stop"] = dhcp_stop
            if dhcp_dns_1 is not None:
                update_data["dhcpd_dns_1"] = dhcp_dns_1
            if dhcp_dns_2 is not None:
                update_data["dhcpd_dns_2"] = dhcp_dns_2
            if dhcp_dns_3 is not None:
                update_data["dhcpd_dns_3"] = dhcp_dns_3
            if dhcp_dns_4 is not None:
                update_data["dhcpd_dns_4"] = dhcp_dns_4
            if domain_name is not None:
                update_data["domain_name"] = domain_name

            response = await client.put(
                f"/ea/sites/{site_id}/rest/networkconf/{network_id}", json_data=update_data
            )
            if isinstance(response, list):
                updated_network = response[0] if response else {}
            else:
                _raw = response.get("data", response)
                updated_network = _raw[0] if isinstance(_raw, list) else _raw

            logger.info(sanitize_log_message(f"Updated network '{network_id}' in site '{site_id}'"))
            log_audit(
                operation="update_network",
                parameters=parameters,
                result="success",
                site_id=site_id,
            )

            return cast(dict[str, Any], updated_network)

    except Exception as e:
        logger.error(sanitize_log_message(f"Failed to update network '{network_id}': {e}"))
        log_audit(
            operation="update_network",
            parameters=parameters,
            result="failed",
            site_id=site_id,
        )
        raise


@write_tool
async def delete_network(
    site_id: str,
    network_id: str,
    settings: Settings,
    confirm: bool | str = False,
    dry_run: bool | str = False,
) -> dict[str, Any]:
    """Delete a network.

    Args:
        site_id: Site identifier
        network_id: Network ID
        settings: Application settings
        confirm: Confirmation flag (must be True to execute)
        dry_run: If True, validate but don't delete the network

    Returns:
        Deletion result dictionary

    Raises:
        ConfirmationRequiredError: If confirm is not True
        ResourceNotFoundError: If network not found
    """
    site_id = validate_site_id(site_id)
    validate_confirmation(confirm, "network configuration operation", dry_run)
    dry_run = coerce_bool(dry_run)
    logger = get_logger(__name__, settings.log_level)

    parameters = {"site_id": site_id, "network_id": network_id}

    if dry_run:
        logger.info(
            sanitize_log_message(
                f"DRY RUN: Would delete network '{network_id}' from site '{site_id}'"
            )
        )
        log_audit(
            operation="delete_network",
            parameters=parameters,
            result="dry_run",
            site_id=site_id,
            dry_run=True,
        )
        return {"dry_run": True, "would_delete": network_id}

    try:
        async with UniFiClient(settings) as client:
            await client.authenticate()

            # Verify network exists before deleting
            response = await client.get(f"/ea/sites/{site_id}/rest/networkconf")
            networks_data: list[dict[str, Any]] = (
                response if isinstance(response, list) else response.get("data", [])
            )

            network_exists = any(net.get("_id") == network_id for net in networks_data)
            if not network_exists:
                raise ResourceNotFoundError("network", network_id)

            response = await client.delete(f"/ea/sites/{site_id}/rest/networkconf/{network_id}")

            logger.info(
                sanitize_log_message(f"Deleted network '{network_id}' from site '{site_id}'")
            )
            log_audit(
                operation="delete_network",
                parameters=parameters,
                result="success",
                site_id=site_id,
            )

            return {"success": True, "deleted_network_id": network_id}

    except Exception as e:
        logger.error(sanitize_log_message(f"Failed to delete network '{network_id}': {e}"))
        log_audit(
            operation="delete_network",
            parameters=parameters,
            result="failed",
            site_id=site_id,
        )
        raise
