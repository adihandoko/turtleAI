# TurtleAI
**Local Offline Autonomous Coding Agent for Rocky Linux 10**

> *Think locally. Work steadily.*

Prioritas utama: **keselamatan hardware**, **isolasi offline**, dan **kualitas kode**.

## Fitur Utama

- **100% Lokal & Offline**: Inference CPU-only menggunakan `llama.cpp` dan model GGUF lokal (`Qwen2.5-Coder 3B Q4_K_M` default). Tanpa API cloud, tanpa telemetri eksternal, dan memblokir URL remote serta proxy env.
- **Hardware Protection**: Mode `ECO` (maks 1 core), `BALANCED` (maks 2 core), dan `COOL DOWN` dengan hysteresis thermal (`60°C` resume / `65°C` warning / `78°C` pause) serta batas RAM (`70%`). Jika sensor suhu tidak tersedia, otomatis masuk mode konservatif `ECO` dengan peringatan.
- **Mandatory TDD Engine**: Menjalankan siklus `RED -> GREEN -> REFACTOR -> REGRESSION -> REPORT`, memverifikasi kegagalan RED yang relevan (bukan syntax/environment error), dan menghentikan siklus jika test dihapus atau dilemahkan.
- **Podman Sandbox & Command Safety**: Isolasi `--network=none`, `--cap-drop=ALL`, `--read-only`, non-privileged, tanpa mount socket Docker/Podman, serta validasi JSON tool call ketat (`shell=False`).
- **Logging & Crash Recovery**: Audit log JSONL (`logs/audit.jsonl`), log rotasi (`logs/turtleai.log`), state runtime atomik (`logs/runtime_state.json`), dan pemulihan sesi tanpa pernah mengulang command destruktif.

## Struktur Direktori

```
turtleai/
├── agent/      # controller, planner, executor, validator, tdd, memory, safety
├── runtime/    # llama_runtime, model_manager
├── sandbox/    # podman, filesystem
├── hardware/   # cpu_monitor, memory_monitor, thermal_monitor
└── cli/        # commands
```

## Penggunaan CLI

```bash
# Cek kesiapan lokal & offline
/usr/bin/python3 main.py doctor

# Lihat model GGUF lokal
/usr/bin/python3 main.py models

# Jalankan instruksi dalam mode ECO atau BALANCED
/usr/bin/python3 main.py run instructions/example_task.md --workspace ./workspace --mode eco
/usr/bin/python3 main.py run instructions/example_task.md --workspace ./workspace --mode balanced

# Kontrol & pemantauan
/usr/bin/python3 main.py status
/usr/bin/python3 main.py pause
/usr/bin/python3 main.py resume
/usr/bin/python3 main.py stop
/usr/bin/python3 main.py config
/usr/bin/python3 main.py logs --lines 50
/usr/bin/python3 main.py logs --audit --lines 50
```

## Pengujian

```bash
pytest -v
```

## Instalasi Opsional di Rocky Linux 10

Tinjau terlebih dahulu sebelum menjalankan:
```bash
bash scripts/install_rocky10.sh
```
