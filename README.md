# CEX Resource Discovery

Scans the local LAN for GPU and NPU inference servers.
Builds a unified compute inventory that the CEX Orchestrator uses to route inference.

## What it finds

| Resource | Port probed | Kind | Provider |
|----------|-------------|------|----------|
| ARM Linux NPU server (cex-npu-linux) | 7476 (health) | `npu` | QNNExecutionProvider |
| Windows NPU watchdog (Winx64-NPU-using-ARM-on-local-LAN) | 7475 (API) | `npu` | QNNExecutionProvider |
| GPU inference server (cex-orchestrator) | 7479 (health) | `gpu` | DmlExecutionProvider / CUDAExecutionProvider |
| Local GPU (this machine) | onnxruntime query | `local_gpu` | DmlExecutionProvider / CUDA / ROCm |
| Local NPU (Windows Qualcomm/Intel NPU) | onnxruntime query | `local_npu` | QNNExecutionProvider |

No limit on number of servers per type.

## Quick Start

```bash
pip install -r requirements.txt

# One-shot scan (prints inventory, saves .cex/resources.json)
python discovery/find_resources.py --scan --subnet 192.168.1.0/24

# Continuous discovery daemon (re-scans every 30s, serves HTTP API on :7480)
python discovery/find_resources.py --daemon --subnet 192.168.1.0/24

# Query current state from file
python discovery/find_resources.py --query
```

## HTTP API (daemon mode, port 7480)

| Endpoint | Response |
|----------|----------|
| `GET /resources` | Full inventory JSON (all servers + capabilities) |
| `GET /compute` | Aggregate totals (npu_count, gpu_count, providers) |
| `GET /health` | Service liveness check |

Example:
```bash
curl http://localhost:7480/compute
```
```json
{
  "npu_count": 3,
  "gpu_count": 1,
  "total_servers": 4,
  "npu_hosts": ["192.168.1.100", "192.168.1.101", "192.168.1.102"],
  "gpu_hosts": ["192.168.1.50"],
  "providers": ["QNNExecutionProvider", "DmlExecutionProvider"]
}
```

## Resource file (.cex/resources.json)

The orchestrator reads this file to decide routing:

```json
{
  "schema_version": "1.0",
  "timestamp": "2026-06-14T...",
  "total_compute": { ... },
  "resources": [
    {
      "id": "npu-192.168.1.100",
      "host": "192.168.1.100",
      "kind": "npu",
      "rx_port": 7474,
      "health_port": 7476,
      "available": true,
      "latency_ms": 1.2,
      "capabilities": {"active_provider": "QNNExecutionProvider", "npu_available": true}
    },
    ...
  ]
}
```

## Port Map

| Port | Role | Service |
|------|------|---------|
| 7474 | NPU inference RX | cex-npu-linux |
| 7475 | NPU watchdog API | Winx64-NPU-using-ARM-on-local-LAN |
| 7476 | NPU health | cex-npu-linux |
| 7477 | Signal bus | all servers |
| 7478 | GPU inference RX | cex-orchestrator |
| 7479 | GPU health | cex-orchestrator |
| 7480 | Resource discovery API | **this service** |

## Integration with cex-orchestrator

```python
from orchestrator.cex_backend_router import BackendRouter

# Option 1: use resource file
router = BackendRouter.from_resource_file(".cex/resources.json")

# Option 2: use discovery daemon API
router = BackendRouter.from_discovery_api("http://localhost:7480")

# Option 3: built-in scan (no daemon needed)
router = BackendRouter(subnet="192.168.1.0/24")
router.discover()
```

## Related Projects

- [cex-npu-linux](https://github.com/compuword/cex-npu-linux) -- ARM Linux NPU server
- [cex-npu-windows](https://github.com/compuword/cex-npu-windows) -- Windows NPU client
- [Winx64-NPU-using-ARM-on-local-LAN](https://github.com/compuword/Winx64-NPU-using-ARM-on-local-LAN) -- Windows NPU driver + multi-server watchdog
- [cex-orchestrator](https://github.com/compuword/cex-orchestrator) -- GPU/NPU inference orchestrator
