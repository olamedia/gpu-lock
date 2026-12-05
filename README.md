# gpu-lock

A stdio MCP server that shares one machine's RAM, GPUs and CPU between AI coding agents.

Several agent sessions on one workstation tend to start heavy runs at the same moment: renders, headless browsers, test suites, benchmarks. Together they exhaust the VRAM or the RAM, and the machine stalls. gpu-lock puts every such run through one queue. An agent states the RAM, VRAM and CPU its run needs, the server reserves them in a slot, and several runs go at once as long as their reservations fit. A run that doesn't fit waits its turn, first come first served.

- One Python file, `server.py`, standard library only.
- One server process per session; the processes coordinate through lock files, with no daemon.
- A crashed or closed session frees its slots by itself.
- Agents from different projects share the queue and never see each other's names.

## Requirements

- Linux (it uses `flock` and `/proc/meminfo`).
- Python 3.8 or newer.
- NVIDIA cards with `nvidia-smi` on the `PATH`.
- An MCP client that starts stdio servers, such as Claude Code.

## Install

Clone the repository and register the server once for your user, so every project gets it:

```bash
git clone https://github.com/olamedia/gpu-lock.git
```

```bash
claude mcp add --scope user gpu-lock -- python3 "$PWD/gpu-lock/server.py"
```

Sessions started after registering see the tools. Sessions that were already open pick them up after a restart. To check that it's registered:

```bash
claude mcp list
```

Any other MCP client works the same way: the command is `python3` and the only argument is the path to `server.py`.

## Usage: acquire → run → release

The server sends these steps to the client as its instructions, and each tool's description starts with its own step, so agents get the usage without reading this file.

1. **`acquire`** with the agent's own name, the amounts the run needs, a holder name ("who: what") and a lease covering the run:
   ```json
   {"agent": "renderer", "ram_gb": 16, "vram_gb": 6, "cpu_cores": 4,
    "holder": "renderer: turntable frames", "lease_minutes": 20}
   ```
   Granted:
   ```json
   {"acquired": true, "token": "3f9c1a7b2d4e", "gpu": 1, "ram_gb": 16, "vram_gb": 6,
    "cpu_cores": 4, "expires": "2026-11-18 14:20:00"}
   ```
   Not granted within `wait_seconds`:
   ```json
   {"acquired": false, "error": "requested 10 GB VRAM, at most 7.2 GB is available",
    "available_at": "2026-11-18 14:20:00", "ticket": "…", "place": 1}
   ```
   The agent is now queued. It calls `acquire` again with the same `ticket` within 60 s, with the same or smaller amounts, and repeats until it gets a token. It MUST NOT run while queued.
2. **Run the command** inside a capped scope, with the granted amounts and card, without `flock`:
   ```bash
   systemd-run --user --scope --quiet -p MemoryMax=<ram_gb>G -p MemorySwapMax=0 -p CPUQuota=<cpu_cores × 100>% -p TasksMax=2048 -- timeout 30m env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> <command>
   ```
   `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes CUDA number the cards the way `nvidia-smi` does, so `CUDA_VISIBLE_DEVICES=<gpu>` picks the reserved card. With `gpu: null` no card is reserved and the run uses no GPU. For a run longer than its lease, call `renew` before the lease ends.
3. **`release`** with the token as soon as the run ends, whether it passed, failed or was killed. Each `acquire` covers one run.

## Tools

| tool | arguments | returns |
|---|---|---|
| `acquire` | `agent` (required): a name the agent gives itself<br>`ram_gb` (required): GB<br>`vram_gb`: GB on one card, default 0<br>`cpu_cores`: cores' worth, default 1<br>`holder` (required): who and what<br>`wait_seconds`: 0–590, default 300<br>`lease_minutes`: 1–120, default 30<br>`ticket`: from an earlier call | the grant, or the refusal with a ticket |
| `release` | `token` | `{released: true}` |
| `renew` | `token`<br>`lease_minutes`: 1–120, counted from now | `{renewed: true, expires}` |
| `status` | none | `{lock, project, slots, free_slots, grantable, grants, queue}` |

Amounts are GB and MAY be fractional. `wait_seconds` stays under 590 so one call never outlasts a client's tool-call timeout; a longer wait is repeated calls with the same ticket.

### What `acquire` answers

- **Granted:** the token, the amounts and the card. `gpu` is `null` for a request with 0 VRAM.
- **Does not fit now:** `error` names each resource that doesn't fit, with the amount requested and the amount grantable now. `available_at` is the earliest lease expiry after which the request fits, or `null` when it doesn't fit even after every grant ends.
- **All slots taken:** `error` reads `all 2 slots are taken`, with `available_at`.
- **Fits, but others are ahead:** `error` reads `queued at place N`, without `available_at`.
- **Never fits:** a request above 80% of a pool's total is a tool error at once, without a ticket.
- **Second slot:** an agent that already holds a slot gets a tool error.

A ticket keeps its place when the repeat call asks for the same or smaller amounts. A call without the ticket, or with larger amounts, takes a new place at the back.

## How it works

### Pools and the limit

There are three kinds of pool: RAM, each card's VRAM, and CPU. Each pool grants at most 80% of its total:

```
grantable = 0.8 × total − taken
```

- **RAM and VRAM:** taken is the higher of the measured used memory and the sum of live reservations in that pool. The measurement covers everything outside the lock, and the reservations cover grants that haven't allocated their memory yet.
- **CPU:** the total is the core count, 80% of it rounded down to whole cores, and taken is the sum of live reservations. A machine with 16 cores grants 12 in total. No cores are assigned or pinned; the run's `CPUQuota` enforces the amount.
- **Cards:** a request sits on one card, the one with the most grantable VRAM that fits it. A 12 GB card grants at most 9.6 GB.

Memory is measured at the moment of admission: RAM from `/proc/meminfo`, VRAM from `nvidia-smi` with a 5 s timeout. A failed measurement is a tool error, never a grant.

### Slots

The number of slots caps how many runs go at once, whatever their size. It defaults to 2. Several slots MAY share one card. An agent, identified by its project, its session and the `agent` name, holds at most one slot.

### The queue

- Each waiter writes a ticket file into the queue directory, named by the time it was taken.
- The order is strict FIFO: only the head of the queue is admitted, and a smaller request never jumps a waiting bigger one.
- A ticket leaves the queue when its server's process is gone, when it hasn't been refreshed for 20 s, or when no `acquire` has come back for it within 60 s.

### Leases and crashes

A slot is a real `flock` on its own file, held by the server process for the whole grant. An unreleased slot frees itself when its lease ends. When a session ends, its server exits, the file descriptors close, and its slots are free again.

### Projects and privacy

The server takes the project from its own `CLAUDE_PROJECT_DIR`, or from its working directory without it. Agents can't pass or override it. Nothing the server returns names another project, its agents or its holders: `status`, the queue and the refusal's `ahead` list show names only for the caller's own project, and show other projects' entries as amounts, card and expiry.

## Files

| path | what |
|---|---|
| `~/.gpu.lock` | the admission mutex, flocked only while a grant is decided |
| `~/.gpu.lock.slots/<i>` | one lock file per slot, flocked for the whole grant |
| `~/.gpu.lock.slots/<i>.json` | the grant record: project, agent, holder, amounts, card, start and expiry |
| `~/.gpu.lock.queue/` | one file per waiting ticket |
| `~/.gpu.lock.config.json` | the config file, optional |

Setting `GPU_LOCK=<path>` moves all of them.

## Configuration

`~/.gpu.lock.config.json` sets the number of slots:

```json
{"slots": 3}
```

Without the file there are 2 slots. It's read at every admission, so a change applies without a restart.

## Limits

- **VRAM is reserved, not enforced.** Nothing on Linux caps a process's VRAM. A run that uses more than it asked for still gets the memory; the measurement then lowers what the next request can get on that card.
- **GPU compute isn't limited.** Two runs on one card share it and both slow down.
- **`CUDA_VISIBLE_DEVICES` steers CUDA programs only.** A program that renders through OpenGL, Vulkan or WebGL picks its card by other means, so its VRAM MAY land on a different card than the one reserved.
- **One card per request.** A run that needs two cards can't reserve both.
- **`nvidia-smi` is required for every grant**, including requests with 0 VRAM.

## Tests

The tests use a temporary lock path and fixed measurements, so they don't touch the real lock files or call `nvidia-smi`:

```bash
python3 -m unittest test_server -v
```

## Upgrading from 1.x

Version 1 granted one lock for the whole machine. A session that still runs a version 1 server holds `~/.gpu.lock` for its whole run and ignores slots, so restart every open session after updating. `~/.gpu.lock.holder.json` is no longer written. A plain `flock ~/.gpu.lock …` command no longer excludes running jobs; it delays new grants while it holds the file.

## Troubleshooting

- **A slot seems stuck.** `status` shows the grants with their expiry. A slot frees itself at expiry or when its session ends.
- **A request never fits.** `available_at: null` means memory used outside the lock leaves too little even after every grant ends. `status` shows what each pool can grant now.
- **`acquire` fails with "cannot measure VRAM with nvidia-smi".** The driver or `nvidia-smi` didn't answer within 5 s. Nothing is granted until it does.
- **A queue place keeps getting lost.** The agent is calling `acquire` without `ticket`, with larger amounts, or waiting more than 60 s between calls.
- **The tools don't show up, or show the old arguments.** The session was started before the server was registered or updated. Restart it.
