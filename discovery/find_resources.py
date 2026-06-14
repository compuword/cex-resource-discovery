"""
find_resources.py -- CEX resource discovery service.

Scans LAN for all GPU and NPU inference servers.
Aggregates compute inventory into a unified resource registry.
Used by the orchestrator to decide which backend to route inference to.

Discovered resources:
  - NPU servers  (ARM Linux, cex-npu-linux, port 7474)
  - GPU servers  (Windows/Linux, cex-orchestrator GPU, port 7478)
  - Local GPU    (DirectML / CUDA / ROCm on this machine)
  - Local NPU    (Windows NPU via WDDM driver, if present)

Output:
  - JSON file:   .cex/resources.json  (or CEX_RESOURCE_FILE env var)
  - HTTP API:    GET /resources  GET /compute  GET /health  (port 7480)
  - Stdout:      human-readable summary

Usage:
  # One-shot scan:
  python find_resources.py --scan --subnet 192.168.1.0/24

  # Daemon mode (scans every 30s):
  python find_resources.py --daemon --subnet 192.168.1.0/24

  # Query current state:
  python find_resources.py --query
"""

import argparse
import http.server
import ipaddress
import json
import logging
import os
import pathlib
import platform
import socket
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

log = logging.getLogger("find_resources")

# ---------------------------------------------------------------
# Port definitions (mirrors network_config.yaml + ports_and_stack.md)
# ---------------------------------------------------------------
PORTS = {
    "npu_rx":       7474,
    "npu_health":   7476,
    "npu_tx":       7475,   # watchdog API
    "gpu_rx":       7478,
    "gpu_health":   7479,
    "discovery":    7480,   # this service's own HTTP API
    "llama_rpc":    50052,  # llama.cpp RPC compute node
    "llama_server": 8080,   # llama-server OpenAI-compatible API
}

RESOURCE_FILE = pathlib.Path(
    os.environ.get("CEX_RESOURCE_FILE", ".cex/resources.json")
)

SCAN_TIMEOUT   = float(os.environ.get("CEX_SCAN_TIMEOUT",   "0.5"))
SCAN_INTERVAL  = int(os.environ.get("CEX_SCAN_INTERVAL",    "30"))
HEALTH_TIMEOUT = float(os.environ.get("CEX_HEALTH_TIMEOUT", "2.0"))
AUTH_KEY       = os.environ.get("CEX_NET_KEY", "")


# ---------------------------------------------------------------
# Resource record
# ---------------------------------------------------------------

class Resource:
    def __init__(self, host: str, kind: str, rx_port: int, health_port: int):
        self.id           = f"{kind}-{host}"
        self.host         = host
        self.kind         = kind       # "npu" | "gpu" | "local_gpu" | "local_npu"
        self.rx_port      = rx_port
        self.health_port  = health_port
        self.available    = False
        self.capabilities: dict = {}
        self.latency_ms   = 9999.0
        self.last_seen:  Optional[str] = None
        self.fail_streak  = 0

    def probe(self, timeout: float = HEALTH_TIMEOUT) -> bool:
        url = f"http://{self.host}:{self.health_port}/health"
        t0  = time.perf_counter()
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                self.capabilities = json.loads(r.read())
            self.latency_ms  = (time.perf_counter() - t0) * 1000
            self.available   = True
            self.fail_streak = 0
            self.last_seen   = _now()
            return True
        except Exception:
            self.fail_streak += 1
            if self.fail_streak >= 3:
                self.available = False
            return False

    def to_dict(self) -> dict:
        return {
            "id":           self.id,
            "host":         self.host,
            "kind":         self.kind,
            "rx_port":      self.rx_port,
            "health_port":  self.health_port,
            "available":    self.available,
            "latency_ms":   round(self.latency_ms, 1),
            "last_seen":    self.last_seen,
            "capabilities": self.capabilities,
        }


# ---------------------------------------------------------------
# Registry
# ---------------------------------------------------------------

class ResourceRegistry:
    def __init__(self):
        self._resources: Dict[str, Resource] = {}
        self._lock = threading.Lock()

    def add(self, r: Resource) -> None:
        with self._lock:
            if r.id not in self._resources:
                self._resources[r.id] = r
                log.info("Registered: %s @ %s:%d", r.id, r.host, r.rx_port)

    def probe_all(self) -> None:
        with self._lock:
            items = list(self._resources.values())
        with ThreadPoolExecutor(max_workers=32) as pool:
            pool.map(lambda r: r.probe(), items)

    def get_available(self) -> List[Resource]:
        with self._lock:
            return [r for r in self._resources.values() if r.available]

    def all_resources(self) -> List[Resource]:
        with self._lock:
            return list(self._resources.values())

    def total_compute(self) -> dict:
        available = self.get_available()
        npu_servers   = [r for r in available if r.kind in ("npu", "local_npu")]
        gpu_servers   = [r for r in available if r.kind in ("gpu", "local_gpu")]
        llama_rpc     = [r for r in available if r.kind == "llama_rpc"]
        llama_servers = [r for r in available if r.kind == "llama_server"]

        all_providers: List[str] = []
        for r in available:
            p = r.capabilities.get("active_provider") or r.capabilities.get("providers", [])
            if isinstance(p, list):
                all_providers.extend(p)
            elif p:
                all_providers.append(p)
        if llama_rpc:
            all_providers.append("llama.cpp RPC")
        if llama_servers:
            all_providers.append("llama-server")

        return {
            "npu_count":          len(npu_servers),
            "gpu_count":          len(gpu_servers),
            "llama_rpc_count":    len(llama_rpc),
            "llama_server_count": len(llama_servers),
            "total_servers":      len(available),
            "total_registered":   len(self._resources),
            "npu_hosts":          [r.host for r in npu_servers],
            "gpu_hosts":          [r.host for r in gpu_servers],
            "llama_rpc_hosts":    [r.host for r in llama_rpc],
            "providers":          list(set(all_providers)),
            "timestamp":          _now(),
        }

    def snapshot(self) -> dict:
        return {
            "schema_version": "1.0",
            "timestamp":      _now(),
            "scanner":        platform.node(),
            "ports":          PORTS,
            "total_compute":  self.total_compute(),
            "resources":      [r.to_dict() for r in self.all_resources()],
        }

    def save(self, path: pathlib.Path = RESOURCE_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.snapshot(), indent=2), encoding="utf-8")

    def load(self, path: pathlib.Path = RESOURCE_FILE) -> None:
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for rd in data.get("resources", []):
                r = Resource(rd["host"], rd["kind"], rd["rx_port"], rd["health_port"])
                r.available    = rd.get("available", False)
                r.capabilities = rd.get("capabilities", {})
                r.last_seen    = rd.get("last_seen")
                self.add(r)
            log.info("Loaded %d resources from %s", len(data.get("resources", [])), path)
        except Exception as exc:
            log.warning("Could not load registry: %s", exc)


# ---------------------------------------------------------------
# LAN scanner
# ---------------------------------------------------------------

def scan_lan(subnet: str, registry: ResourceRegistry, timeout: float = SCAN_TIMEOUT):
    """Probe all hosts in subnet for NPU (7476) and GPU (7479) health ports."""
    net   = ipaddress.ip_network(subnet, strict=False)
    hosts = [str(h) for h in net.hosts()]
    found = 0

    def probe_host(ip: str):
        results: List[Tuple[str, int, int, str]] = []
        checks = [
            (PORTS["npu_health"],   PORTS["npu_rx"],    "npu"),
            (PORTS["gpu_health"],   PORTS["gpu_rx"],    "gpu"),
            (PORTS["npu_tx"],       PORTS["npu_rx"],    "npu"),   # watchdog API
            (PORTS["llama_rpc"],    PORTS["llama_rpc"], "llama_rpc"),
            (PORTS["llama_server"], PORTS["llama_rpc"], "llama_server"),
        ]
        seen_kinds: set = set()
        for hlt_port, rx_port, kind in checks:
            if kind in seen_kinds:
                continue
            try:
                s = socket.create_connection((ip, hlt_port), timeout=timeout)
                s.close()
                results.append((ip, rx_port, hlt_port, kind))
                seen_kinds.add(kind)
            except OSError:
                pass
        return results

    with ThreadPoolExecutor(max_workers=64) as pool:
        for results in pool.map(probe_host, hosts):
            for ip, rx_port, hlt_port, kind in results:
                r = Resource(ip, kind, rx_port, hlt_port)
                registry.add(r)
                found += 1

    log.info("LAN scan (%s): %d server(s) found", subnet, found)
    return found


def detect_local(registry: ResourceRegistry):
    """Detect GPU/NPU resources on the local machine."""
    # Local GPU via ONNX Runtime
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        for p in providers:
            if p in ("DmlExecutionProvider", "CUDAExecutionProvider", "ROCMExecutionProvider"):
                r = Resource("localhost", "local_gpu", 0, 0)
                r.available    = True
                r.capabilities = {"active_provider": p, "providers": providers}
                r.last_seen    = _now()
                r.latency_ms   = 0.0
                registry.add(r)
                log.info("Local GPU: %s", p)
                break
    except ImportError:
        pass

    # Local NPU (Windows Qualcomm / Intel NPU)
    if platform.system() == "Windows":
        try:
            import onnxruntime as ort
            if "QNNExecutionProvider" in ort.get_available_providers():
                r = Resource("localhost", "local_npu", 0, 0)
                r.available    = True
                r.capabilities = {"active_provider": "QNNExecutionProvider"}
                r.last_seen    = _now()
                r.latency_ms   = 0.0
                registry.add(r)
                log.info("Local NPU: QNNExecutionProvider")
        except ImportError:
            pass

    # Winx64-NPU-using-ARM-on-local-LAN watchdog state file
    state_file = pathlib.Path(r"C:\ProgramData\CexNPU\state.json")
    if state_file.exists():
        try:
            state  = json.loads(state_file.read_text(encoding="utf-8"))
            tc     = state.get("total_compute", {})
            for host in tc.get("servers_online", []):
                r = Resource(host, "npu", PORTS["npu_rx"], PORTS["npu_health"])
                registry.add(r)
            log.info("NPU watchdog state: %d server(s)", tc.get("npu_server_count", 0))
        except Exception as exc:
            log.debug("NPU watchdog state unreadable: %s", exc)


# ---------------------------------------------------------------
# HTTP API for orchestrator queries
# ---------------------------------------------------------------

_registry_ref: Optional[ResourceRegistry] = None


class _ApiHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass

    def do_GET(self):
        routes = {
            "/resources": lambda: _registry_ref.snapshot(),
            "/compute":   lambda: _registry_ref.total_compute(),
            "/health":    lambda: {"status": "ok", "service": "find_resources"},
        }
        handler = routes.get(self.path)
        if handler:
            body = json.dumps(handler(), indent=2).encode()
            self.send_response(200)
        else:
            body = b'{"error":"not found"}'
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_api(port: int = PORTS["discovery"]):
    srv = http.server.HTTPServer(("0.0.0.0", port), _ApiHandler)
    log.info("Resource API: http://0.0.0.0:%d/resources", port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


# ---------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------

def run_once(subnet: str) -> ResourceRegistry:
    """Single scan -- returns populated registry."""
    registry = ResourceRegistry()
    registry.load()
    detect_local(registry)
    scan_lan(subnet, registry)
    registry.probe_all()
    registry.save()
    return registry


def run_daemon(subnet: str, interval: int = SCAN_INTERVAL):
    """Continuous discovery loop. Blocks indefinitely."""
    global _registry_ref
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    log.info("=== CEX Resource Discovery (daemon) ===")
    log.info("Subnet: %s | Interval: %ds", subnet, interval)

    registry = ResourceRegistry()
    registry.load()
    _registry_ref = registry

    _start_api()

    while True:
        detect_local(registry)
        scan_lan(subnet, registry)
        registry.probe_all()
        registry.save()

        tc = registry.total_compute()
        log.info(
            "Inventory: %d NPU  %d GPU  (total registered: %d)",
            tc["npu_count"], tc["gpu_count"], tc["total_registered"],
        )
        time.sleep(interval)


def query(path: pathlib.Path = RESOURCE_FILE) -> dict:
    """Read and return current resource snapshot from file."""
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"error": "No resource file found. Run: python find_resources.py --scan"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------
# CLI
# ---------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="CEX Resource Discovery")
    parser.add_argument("--scan",   action="store_true", help="One-shot scan and exit")
    parser.add_argument("--daemon", action="store_true", help="Run continuous discovery")
    parser.add_argument("--query",  action="store_true", help="Print current state from file")
    parser.add_argument("--subnet", default="192.168.1.0/24")
    parser.add_argument("--interval", type=int, default=SCAN_INTERVAL)
    args = parser.parse_args()

    if args.query:
        print(json.dumps(query(), indent=2))
    elif args.daemon:
        run_daemon(args.subnet, args.interval)
    else:
        reg = run_once(args.subnet)
        tc  = reg.total_compute()
        print(f"\n=== CEX Resource Inventory ===")
        print(f"NPU servers  : {tc['npu_count']}")
        print(f"GPU servers  : {tc['gpu_count']}")
        print(f"Total online : {tc['total_servers']}")
        print(f"Providers    : {', '.join(tc['providers']) or 'none'}")
        print(f"State saved  : {RESOURCE_FILE}")
        if tc["npu_hosts"]:
            print(f"NPU hosts    : {', '.join(tc['npu_hosts'])}")
        if tc["gpu_hosts"]:
            print(f"GPU hosts    : {', '.join(tc['gpu_hosts'])}")
