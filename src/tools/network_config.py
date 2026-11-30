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
    relay_servers: list[str] | None = None,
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
        relay_servers: Relay DHCP to these servers (``mode: RELAY``) instead of
            running a DHCP server; the range, DNS and domain are then unused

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
    if relay_servers:
        config["dhcpConfiguration"] = {"mode": "RELAY", "dhcpServerIpAddresses": relay_servers}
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


def _resolve_dhcp_mode(
    dhcp_mode: str | None,
    relay_servers: list[str] | None,
    *,
    current_dhcp: dict[str, Any] | None,
    dhcp_enabled: bool | None,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
) -> tuple[str, list[str]]:
    """Work out and check the DHCP mode of a gateway- or switch-routed network.

    Args:
        dhcp_mode: ``"server"``, ``"relay"``, or None to keep the current mode
            (``server`` for a new network, or when ``relay_servers`` implies relay)
        relay_servers: DHCP servers to relay to; giving them implies ``relay``
        current_dhcp: The network's current integration ``dhcpConfiguration``
        dhcp_enabled: The ``dhcp_enabled`` argument
        dhcp_start: The ``dhcp_start`` argument
        dhcp_stop: The ``dhcp_stop`` argument
        dns_servers: The DHCP DNS arguments
        domain_name: The ``domain_name`` argument

    Returns:
        ``(mode, relay_servers)``: mode is ``server`` or ``relay``, and the
        server list is empty for ``server``

    Raises:
        ValidationError: If the mode, the servers or the other DHCP arguments
            do not fit together
    """
    explicit = dhcp_mode.strip().lower() if dhcp_mode else None
    if explicit not in (None, "server", "relay"):
        raise ValidationError(f"Invalid dhcp_mode '{dhcp_mode}'. Must be 'server' or 'relay'")
    if explicit is None and relay_servers:
        explicit = "relay"
    current_mode = None
    if current_dhcp:
        current_mode = "relay" if str(current_dhcp.get("mode", "")).upper() == "RELAY" else "server"
    mode = explicit or current_mode or "server"

    if mode == "server":
        if relay_servers:
            raise ValidationError("dhcp_relay_servers needs dhcp_mode='relay'")
        return mode, []

    if dhcp_enabled is False:
        raise ValidationError(
            "dhcp_enabled=False turns DHCP off; DHCP relay needs DHCP on. Drop one of the two"
        )
    server_only = {
        "dhcp_start": dhcp_start,
        "dhcp_stop": dhcp_stop,
        "dhcp_dns": dns_servers or None,
        "domain_name": domain_name,
    }
    given = [key for key, value in server_only.items() if value]
    if given:
        raise ValidationError(
            f"{', '.join(given)} apply to a DHCP server, not to DHCP relay; set them on "
            "the relay target"
        )
    if relay_servers is not None:
        servers = list(relay_servers)
    elif current_mode == "relay" and current_dhcp:
        servers = list(current_dhcp.get("dhcpServerIpAddresses") or [])
    else:
        servers = []
    if not servers:
        raise ValidationError("DHCP relay needs at least one server in dhcp_relay_servers")
    for server in servers:
        try:
            address = ipaddress.ip_address(server)
        except ValueError as exc:
            raise ValidationError(f"Invalid DHCP relay server '{server}': {exc}") from exc
        if address.version != 4:
            raise ValidationError(f"DHCP relay server '{server}' must be an IPv4 address")
    return mode, servers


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
    dhcp_mode: str | None = None,
    dhcp_relay_servers: list[str] | None = None,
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

    ``dhcp_mode="relay"`` (or just ``dhcp_relay_servers``) relays DHCP to
    other servers instead of running a DHCP server, on a gateway- or
    switch-routed network. A gateway network with relay is created through
    the integration API too (``management: GATEWAY``, ``purpose`` must be
    ``corporate``, internet access on, isolation and cellular backup off).
    Relay refuses ``dhcp_start``, ``dhcp_stop``, DNS and ``domain_name``.

    Third-party, switch and relay networks use
    ``POST /v1/sites/{siteId}/networks`` (UniFi Network API 11.0+), allow
    VLAN 2-4009 and return the integration API record (camelCase) with a
    ``router`` summary added. Verified against the 11.1.58 spec and mocks
    only, not on hardware.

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
        dhcp_mode: "server" (default) or "relay"
        dhcp_relay_servers: IPv4 DHCP servers to relay to; implies "relay"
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
    dns_servers = [d for d in (dhcp_dns_1, dhcp_dns_2, dhcp_dns_3, dhcp_dns_4) if d]
    relay_servers: list[str] = []
    if router_type == _ROUTER_THIRD_PARTY:
        if dhcp_mode is not None or dhcp_relay_servers:
            raise ValidationError(
                "dhcp_mode and dhcp_relay_servers cannot be set when a third-party router "
                "routes the network; configure DHCP on that router"
            )
    elif dhcp_enabled:
        _mode, relay_servers = _resolve_dhcp_mode(
            dhcp_mode,
            dhcp_relay_servers,
            current_dhcp=None,
            dhcp_enabled=dhcp_enabled,
            dhcp_start=dhcp_start,
            dhcp_stop=dhcp_stop,
            dns_servers=dns_servers,
            domain_name=domain_name,
        )
    elif dhcp_relay_servers or (dhcp_mode or "").strip().lower() == "relay":
        raise ValidationError(
            "dhcp_enabled=False turns DHCP off; DHCP relay needs DHCP on. Drop one of the two"
        )
    if router_type != _ROUTER_GATEWAY or relay_servers:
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
            dns_servers=dns_servers,
            domain_name=domain_name,
            relay_servers=relay_servers,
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
    relay_servers: list[str],
    dry_run: bool,
) -> dict[str, Any]:
    """Create a network through the integration API.

    Used for third-party and switch routers, and for a gateway network that
    relays DHCP. The caller has already checked ``confirm``, resolved
    ``dry_run`` and checked the DHCP mode (``relay_servers`` is empty for a
    DHCP server).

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
        gateway = router_type == _ROUTER_GATEWAY
        if purpose != "corporate":
            reason = (
                "A gateway network with DHCP relay is created through the integration API, "
                "which has no purpose"
                if gateway
                else "A switch-routed network must be 'corporate'"
            )
            raise ValidationError(f"purpose '{purpose}' is not available here. {reason}")
        if not subnet:
            raise ValidationError(f"subnet is required when the {router_type} routes the network")
        if len(dns_servers) > 4:
            raise ValidationError("At most 4 DHCP DNS servers are allowed")
        if not gateway:
            body["deviceId"] = (
                switch_identifier
                if switch_identifier and _UUID_RE.match(switch_identifier)
                else None
            )
        body["isolationEnabled"] = False
        body["cellularBackupEnabled"] = False
        if gateway:
            body["internetAccessEnabled"] = True
        body["ipv4Configuration"] = _ipv4_configuration_from_subnet(
            subnet,
            dhcp_enabled,
            dhcp_start,
            dhcp_stop,
            dns_servers,
            domain_name,
            gateway=gateway,
            relay_servers=relay_servers,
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
    dhcp_mode: str,
    relay_servers: list[str],
) -> dict[str, Any]:
    """Carry an existing ``ipv4Configuration`` over to another router type.

    Fields the target type does not accept are dropped, and the DHCP
    arguments given to ``update_network`` are applied on top. ``dhcp_mode``
    and ``relay_servers`` come from ``_resolve_dhcp_mode``.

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

    current_is_server = (
        dhcp_current is not None and str(dhcp_current.get("mode", "")).upper() != "RELAY"
    )
    if dhcp_mode == "relay":
        dhcp: dict[str, Any] = {"mode": "RELAY", "dhcpServerIpAddresses": relay_servers}
    else:
        server_fields = _GATEWAY_DHCP_SERVER_FIELDS if gateway else _SWITCH_DHCP_SERVER_FIELDS
        dhcp = {"mode": "SERVER"}
        if dhcp_current and current_is_server:
            dhcp.update({k: dhcp_current[k] for k in server_fields if k in dhcp_current})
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
    dhcp_mode: str | None = None,
    relay_servers: list[str] | None = None,
) -> dict[str, Any]:
    """Build the integration API PUT body for a network's (new) router.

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
        dhcp_mode: "server", "relay", or None to keep the current mode
        relay_servers: DHCP relay servers; None keeps the current ones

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
                "dhcp_mode": dhcp_mode,
                "dhcp_relay_servers": relay_servers,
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
    current_dhcp = (current_ipv4 or {}).get("dhcpConfiguration") or None
    mode_requested = dhcp_mode is not None or bool(relay_servers)
    if mode_requested and dhcp_enabled is None:
        dhcp_enabled = True
    mode: str = "server"
    servers: list[str] = []
    if dhcp_enabled is not False or mode_requested:
        mode, servers = _resolve_dhcp_mode(
            dhcp_mode,
            relay_servers,
            current_dhcp=current_dhcp,
            dhcp_enabled=dhcp_enabled,
            dhcp_start=dhcp_start,
            dhcp_stop=dhcp_stop,
            dns_servers=dns_servers,
            domain_name=domain_name,
        )
    if subnet:
        wants_dhcp = (
            dhcp_enabled if dhcp_enabled is not None else bool(current_dhcp) or current_ipv4 is None
        )
        ipv4 = _ipv4_configuration_from_subnet(
            subnet,
            wants_dhcp,
            dhcp_start,
            dhcp_stop,
            dns_servers,
            domain_name,
            gateway=gateway,
            relay_servers=servers if mode == "relay" else None,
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
            dhcp_mode=mode,
            relay_servers=servers,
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
    router: str | None,
    name: str | None,
    vlan_id: int | None,
    subnet: str | None,
    dhcp_enabled: bool | None,
    dhcp_start: str | None,
    dhcp_stop: str | None,
    dns_servers: list[str],
    domain_name: str | None,
    dhcp_mode: str | None,
    relay_servers: list[str] | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Update a network through the integration API, optionally on a new router.

    Reads the legacy record, finds its integration API network, reads that
    network in full and PUTs the converted object back. With ``router``
    None the network keeps its router (used for DHCP relay changes). A dry
    run makes the same GET requests and returns the PUT body without
    sending it.

    Returns:
        The updated integration API record with a ``router`` summary, or the
        dry-run plan
    """
    logger = get_logger(__name__, settings.log_level)
    router_key = router.strip() if router is not None else None
    router_type: str | None = None
    if router_key is not None:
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
        if router_type is None:
            management = str(current.get("management") or "").upper()
            router_type = ROUTER_TYPES.get(management)
            if router_type is None:
                raise ValidationError(
                    f"Network '{network_id}' has an unknown router type '{management}'"
                )
            device_id = current.get("deviceId")
        elif router_type == "switch" and router_key:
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
            dhcp_mode=dhcp_mode,
            relay_servers=relay_servers,
        )
        previous = _router_summary(current)
        action = (
            f"move network '{network_id}' to a {router_type} router"
            if router_key is not None
            else f"update network '{network_id}' ({router_type} router)"
        )

        if dry_run:
            logger.info(sanitize_log_message(f"DRY RUN: Would {action}"))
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
        logger.info(sanitize_log_message(f"Done: {action}"))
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
    dhcp_mode: str | None = None,
    dhcp_relay_servers: list[str] | None = None,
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

    ``dhcp_mode`` ("server" or "relay") and ``dhcp_relay_servers`` switch a
    gateway- or switch-routed network between a DHCP server and DHCP relay,
    or change the relay servers. They always use the integration API path
    above; without ``router`` the network keeps its router. Moving from relay
    back to a server needs ``dhcp_start`` and ``dhcp_stop`` (or ``subnet``).

    The router change and DHCP relay are verified against the UniFi Network
    API 11.1.58 spec and mocks only, not on hardware; the controller may
    refuse some moves.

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
        dhcp_mode: "server" or "relay"; None keeps the current mode
        dhcp_relay_servers: IPv4 DHCP servers to relay to; implies "relay"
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

    if router is not None or dhcp_mode is not None or dhcp_relay_servers is not None:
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
            dhcp_mode=dhcp_mode,
            relay_servers=dhcp_relay_servers,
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
