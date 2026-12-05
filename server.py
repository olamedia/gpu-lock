#!/usr/bin/env python3
"""gpu-lock: a stdio MCP server that shares the machine's RAM, GPUs and CPU between runs, in slots.

Every session that registers it gets its own server process. Each acquire states the RAM, VRAM and CPU
its run needs; the server reserves them in a free slot when they fit, so several runs share the machine
at once. A slot is a real flock on one file (~/.gpu.lock.slots/<i>), held for the whole grant, so a
server that dies frees its slots with its file descriptors.

Pools: RAM is one pool, each card is its own VRAM pool (a grant sits on one card, or on none with 0
VRAM), and CPU is a count of cores' worth. In every pool grantable = 0.8 x total - taken. Taken is the
higher of the measured used memory and the sum of live reservations; for CPU it is the reservations
only, against the total floored to whole cores.

Order: a waiter takes a ticket in the queue directory (~/.gpu.lock.queue/, one file per ticket, named
by the time it was taken), and only the queue's head may be admitted, under a flock on ~/.gpu.lock
(the admission mutex, held only while a grant is decided). The ticket keeps its place across acquire
calls (pass it back, with the same or smaller amounts). A ticket drops out of the queue when its server
dies, or when no acquire call has waited on it for GRACE seconds (an agent that gave up).

Identity: the project is this server's CLAUDE_PROJECT_DIR (else its working directory), the agent is
named in acquire, and one project + server pid + agent holds at most one slot. Nothing returned names
another project, its agents or its holders.

Tools:
  acquire(agent, ram_gb, vram_gb, cpu_cores, holder, wait_seconds, lease_minutes, ticket)
      -> token and card, or what does not fit, available_at, the ticket and its place
  release(token)
  renew(token, lease_minutes)
  status()

A lease expires on its own (at most MAX_LEASE minutes, renewable), and a server that exits drops its
slots with its file descriptors, so a crashed agent never keeps its reservation.

Python standard library only. GPU_LOCK overrides the lock path; <GPU_LOCK>.config.json sets the slot
count as {"slots": N} (default 2).
"""
import fcntl
import json
import math
import os
import subprocess
import sys
import threading
import time
import uuid

LOCK = os.path.expanduser(os.environ.get("GPU_LOCK", "~/.gpu.lock"))
QUEUE = LOCK + ".queue"
SLOTS = LOCK + ".slots"
CONFIG = LOCK + ".config.json"
PROJECT = os.environ.get("CLAUDE_PROJECT_DIR") or os.getcwd()
SHARE = 0.8  # the share of every pool's total that the lock grants
DEFAULT_SLOTS = 2
EPS = 1e-6  # GB / cores; absorbs float noise in the fit checks
MAX_WAIT = 590  # seconds per acquire call; stays under the clients' tool-call timeouts
MAX_LEASE = 120  # minutes
GRACE = 60  # seconds a ticket keeps its place between acquire calls
STALE = 20  # seconds without a heartbeat before others drop a ticket
BEAT = 5
POLL = 0.5
PROTOCOL = "2025-06-18"
SMI = ["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"]
PUBLIC = ("ram_gb", "vram_gb", "cpu_cores", "gpu", "expires")  # what anyone may see of a record
NAMES = ("project", "agent", "holder", "slot", "since")  # shown only for the caller's own project

_out = threading.Lock()
_state = threading.Lock()
held = {}  # token -> {"fd", "slot", "project", "agent", "holder", "ram_gb", "vram_gb", "cpu_cores", "gpu", "since", "expires"}
tickets = {}  # ticket name -> {"holder", "req", "since", "seen": time of the last acquire activity, "busy": waiting now}


def log(msg):
    sys.stderr.write(f"[gpu-lock] {msg}\n")
    sys.stderr.flush()


def send(msg):
    with _out:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


def stamp(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def num(v):
    """An amount for texts: 10 -> '10', 7.25 -> '7.25'."""
    return f"{v:g}"


def floor1(v):
    """An available amount, rounded down to one decimal, never below 0."""
    return max(0.0, math.floor(v * 10 + 1e-9) / 10)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def write_json(path, data):
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def open_lock():
    return os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o666)


def slot_path(i):
    return os.path.join(SLOTS, str(i))


def record_path(i):
    return slot_path(i) + ".json"


def open_slot(i):
    os.makedirs(SLOTS, exist_ok=True)
    return os.open(slot_path(i), os.O_RDWR | os.O_CREAT, 0o666)


def slot_count():
    """The configured number of slots: {"slots": N} in CONFIG, at least 1; missing or unreadable -> 2."""
    try:
        return max(1, int(read_json(CONFIG)["slots"]))
    except (TypeError, KeyError, IndexError, ValueError, OverflowError):
        return DEFAULT_SLOTS


# --- measuring and the pools -----------------------------------------------------------------------

def measure():
    """RAM and every card's VRAM (GB, total and used) and the core count, measured now."""
    try:
        mem = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, _sep, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    mem[key] = int(rest.split()[0]) / 1048576  # kB -> GB
        ram = {"total": mem["MemTotal"], "used": mem["MemTotal"] - mem["MemAvailable"]}
    except (OSError, KeyError, IndexError, ValueError) as e:
        raise RuntimeError(f"cannot read /proc/meminfo: {e!r}") from None
    try:
        run = subprocess.run(SMI, capture_output=True, text=True, timeout=5)
        if run.returncode != 0:
            raise RuntimeError((run.stderr or run.stdout).strip() or f"exit code {run.returncode}")
        gpus = []
        for line in run.stdout.splitlines():
            if line.strip():
                index, total, used = (x.strip() for x in line.split(","))
                gpus.append({"index": int(index), "total": float(total) / 1024, "used": float(used) / 1024})
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as e:
        raise RuntimeError(f"cannot measure VRAM with nvidia-smi: {e}") from None
    return {"ram": ram, "gpus": gpus, "cpus": os.cpu_count() or 1}


def grants():
    """The live grant records of every server, with their slot index; stale ones are removed.

    A record is stale when its slot file can be flocked: its server is gone. A record is written only
    after its slot is flocked, and drop() removes it before unlocking, so this needs no mutex.
    """
    os.makedirs(SLOTS, exist_ok=True)
    out = []
    for name in os.listdir(SLOTS):
        stem, ext = os.path.splitext(name)
        if ext != ".json" or not stem.isdigit():
            continue
        i = int(stem)
        fd = open_slot(i)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            live = True
        else:
            live = False
            remove(record_path(i))
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        rec = read_json(record_path(i)) if live else None
        if isinstance(rec, dict):
            rec["slot"] = i
            out.append(rec)
    out.sort(key=lambda r: r["slot"])
    return out


def free_slots(gs, n):
    return n - len({g["slot"] for g in gs if g["slot"] < n})


def grantable(m, gs):
    """What each pool can grant now: SHARE x total - taken, never below 0. VRAM per card index."""
    ram = m["ram"]
    out = {"ram_gb": max(0.0, SHARE * ram["total"] - max(ram["used"], sum(g.get("ram_gb", 0) for g in gs))),
           "vram_gb": {},
           "cpu_cores": max(0.0, math.floor(SHARE * m["cpus"]) - sum(g.get("cpu_cores", 0) for g in gs))}
    for c in m["gpus"]:
        booked = sum(g.get("vram_gb", 0) for g in gs if g.get("gpu") == c["index"])
        out["vram_gb"][c["index"]] = max(0.0, SHARE * c["total"] - max(c["used"], booked))
    return out


def check(req, m, gs, n):
    """Why req cannot be granted now (an empty list when it can), and the card it would get."""
    g = grantable(m, gs)
    why = []
    if free_slots(gs, n) <= 0:
        why.append(f"all {n} slots are taken")
    if req["ram_gb"] > g["ram_gb"] + EPS:
        why.append(f"requested {num(req['ram_gb'])} GB RAM, at most {num(floor1(g['ram_gb']))} GB is available")
    card = None
    if req["vram_gb"] > 0:
        fit = [(v, -i) for i, v in g["vram_gb"].items() if req["vram_gb"] <= v + EPS]
        if fit:
            _v, neg = max(fit)  # the card with the most grantable VRAM; the lower index on a tie
            card = -neg
        else:
            best = max(g["vram_gb"].values(), default=0.0)
            why.append(f"requested {num(req['vram_gb'])} GB VRAM, at most {num(floor1(best))} GB is available")
    if req["cpu_cores"] > g["cpu_cores"] + EPS:
        why.append(f"requested {num(req['cpu_cores'])} CPU cores, at most {num(floor1(g['cpu_cores']))} are available")
    return why, card


def never_fits(req, m):
    """Why req is above SHARE of a pool's total, so it can never be granted; None when it can be."""
    why = []
    cap = SHARE * m["ram"]["total"]
    if req["ram_gb"] > cap + EPS:
        why.append(f"requested {num(req['ram_gb'])} GB RAM, more than the lock ever grants "
                   f"({num(floor1(cap))} GB, 80% of the total)")
    if req["vram_gb"] > 0:
        cap = max((SHARE * c["total"] for c in m["gpus"]), default=0.0)
        if req["vram_gb"] > cap + EPS:
            why.append(f"requested {num(req['vram_gb'])} GB VRAM, more than the lock ever grants on one card "
                       f"({num(floor1(cap))} GB, 80% of a card)")
    cap = math.floor(SHARE * m["cpus"])
    if req["cpu_cores"] > cap + EPS:
        why.append(f"requested {num(req['cpu_cores'])} CPU cores, more than the lock ever grants "
                   f"({cap}, 80% of the cores)")
    return "; ".join(why) or None


def available_at(req, m, gs, n):
    """The earliest lease expiry after which req fits in a free slot, or None if it never does.

    Releases the grants in expiry order; after each, the measured used memory drops by the released
    reservations (not below 0) and the rest stay reserved.
    """
    order = sorted(gs, key=lambda g: g.get("expires", 0))
    for k, g in enumerate(order):
        gone, rest = order[:k + 1], order[k + 1:]
        after = {"ram": {"total": m["ram"]["total"],
                         "used": max(0.0, m["ram"]["used"] - sum(x.get("ram_gb", 0) for x in gone))},
                 "gpus": [dict(c, used=max(0.0, c["used"] - sum(x.get("vram_gb", 0) for x in gone
                                                                if x.get("gpu") == c["index"])))
                          for c in m["gpus"]],
                 "cpus": m["cpus"]}
        if not check(req, after, rest, n)[0]:
            return g.get("expires")
    return None


def view(rec):
    """A grant or ticket record as an agent may see it: names only for this server's own project."""
    keys = PUBLIC + NAMES if rec.get("project") == PROJECT else PUBLIC
    out = {}
    for k in keys:
        if k in rec:
            v = rec[k]
            out[k] = stamp(v) if k in ("since", "expires") and isinstance(v, (int, float)) else v
    return out


# --- the queue -------------------------------------------------------------------------------------

def queue():
    """The live tickets in FIFO order, as (name, data); dead and abandoned ones are removed."""
    os.makedirs(QUEUE, exist_ok=True)
    out = []
    now = time.time()
    for name in sorted(os.listdir(QUEUE)):
        if name.endswith(".tmp"):
            continue
        path = os.path.join(QUEUE, name)
        data = read_json(path)
        try:
            age = now - os.stat(path).st_mtime
        except OSError:
            continue
        if not data or not alive(int(data.get("pid", 0))) or age > STALE:
            remove(path)
            continue
        out.append((name, data))
    return out


def ticket_data(holder, agent, req, since):
    return dict(req, holder=holder, project=PROJECT, agent=agent, pid=os.getpid(), since=since)


def take_ticket(holder, agent, req):
    os.makedirs(QUEUE, exist_ok=True)
    name = f"{time.time_ns():020d}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    since = stamp(time.time())
    write_json(os.path.join(QUEUE, name), ticket_data(holder, agent, req, since))
    with _state:
        tickets[name] = {"holder": holder, "req": req, "since": since, "seen": time.time(), "busy": True}
    return name


def drop_ticket(name):
    with _state:
        tickets.pop(name, None)
    remove(os.path.join(QUEUE, name))


def heartbeat():
    """Keep this server's tickets alive while an acquire waits on them or within GRACE after."""
    while True:
        time.sleep(BEAT)
        now = time.time()
        with _state:
            mine = list(tickets.items())
        for name, t in mine:
            path = os.path.join(QUEUE, name)
            if t["busy"] or now - t["seen"] <= GRACE:
                try:
                    os.utime(path)
                except OSError:
                    drop_ticket(name)  # removed by another server as stale
            else:
                drop_ticket(name)
                log(f"ticket {name} ({t['holder']}) abandoned")
        t = time.time()
        with _state:
            due = [k for k, r in held.items() if r["expires"] <= t]
        for k in due:
            drop(k, "lease expired")


# --- the slots -------------------------------------------------------------------------------------

def record(token, rec):
    """The grant record written to the slot's .json file."""
    out = {k: v for k, v in rec.items() if k not in ("fd", "slot")}
    out.update(pid=os.getpid(), token=token)
    return out


def owned(agent):
    """The slot this server's project + agent holds, or None."""
    with _state:
        return next((r for r in held.values() if r["project"] == PROJECT and r["agent"] == agent), None)


def take_slot(n):
    """The first free slot below n, flocked: (index, fd), or (None, None)."""
    for i in range(n):
        fd = open_slot(i)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return i, fd
        except BlockingIOError:
            os.close(fd)
    return None, None


def admit(req, agent, holder, lease):
    """Grant req now if it fits, under the admission mutex, in a free slot: (token, rec), else None."""
    mutex = open_lock()
    try:
        try:
            fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return None
        gs, n = grants(), slot_count()
        why, card = check(req, measure(), gs, n)
        if why:
            return None
        slot, fd = take_slot(n)
        if slot is None:
            return None
        t = time.time()
        token = uuid.uuid4().hex[:12]
        rec = dict(req, fd=fd, slot=slot, project=PROJECT, agent=agent, holder=holder, gpu=card,
                   since=t, expires=t + lease * 60)
        with _state:
            clash = any(r["project"] == PROJECT and r["agent"] == agent for r in held.values())
            if not clash:
                held[token] = rec
                write_json(record_path(slot), record(token, rec))
        if clash:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
            raise ValueError(f"agent {agent!r} already holds a slot; release it before acquiring another")
        return token, rec
    finally:
        os.close(mutex)  # closing the only fd drops the mutex


def drop(token, why):
    with _state:
        rec = held.pop(token, None)
    if not rec:
        return False
    path = record_path(rec["slot"])
    on_disk = read_json(path)
    if isinstance(on_disk, dict) and on_disk.get("token") == token:
        remove(path)  # before unlocking, so no record outlives its slot's flock
    fcntl.flock(rec["fd"], fcntl.LOCK_UN)
    os.close(rec["fd"])
    log(f"released {token} ({rec['holder']}): {why}")
    return True


def amount(a, key, default=None, zero=False):
    """A finite number argument, above 0 (or at least 0 with zero=True); required when default is None."""
    v = a.get(key, default)
    if v is None:
        raise ValueError(f"{key} is required")
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ValueError(f"{key} must be a number")
    try:
        v = float(v)
    except ValueError:
        raise ValueError(f"{key} must be a number") from None
    if not math.isfinite(v) or v < 0 or (v == 0 and not zero):
        raise ValueError(f"{key} must be {'at least 0' if zero else 'above 0'}")
    return int(v) if v.is_integer() else v


def refusal(name, q, req):
    """The answer for a request not granted within wait_seconds."""
    place = next((i for i, (n, _d) in enumerate(q) if n == name), len(q)) + 1
    gs, n = grants(), slot_count()
    m = measure()
    why, _card = check(req, m, gs, n)
    out = {"acquired": False}
    if why:
        out["error"] = "; ".join(why)
        at = available_at(req, m, gs, n)
        out["available_at"] = stamp(at) if at is not None else None
    else:
        out["error"] = f"queued at place {place}"
    out.update(ticket=name, place=place, ahead=[view(d) for _n, d in q[:place - 1]],
               next=f"call acquire again with ticket {name!r} within {GRACE} s, with the same or smaller "
                    "amounts, to keep your place; never run without a token")
    return out


def granted(token, rec):
    """The answer for a granted request."""
    gpu = rec["gpu"]
    card = (f"env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu}" if gpu is not None
            else "no GPU (none is reserved for this run)")
    return {"acquired": True, "token": token, "gpu": gpu, "ram_gb": rec["ram_gb"], "vram_gb": rec["vram_gb"],
            "cpu_cores": rec["cpu_cores"], "expires": stamp(rec["expires"]),
            "next": f"run the command in its capped scope with -p MemoryMax={num(rec['ram_gb'])}G "
                    f"-p CPUQuota={num(rec['cpu_cores'] * 100)}% and {card}, WITHOUT flock (your slot is "
                    "held for you), then release(token)"}


def t_acquire(a):
    agent = str(a.get("agent") or "").strip()[:100]
    if not agent:
        raise ValueError("agent is required: a name for yourself, unique within this session")
    req = {"ram_gb": amount(a, "ram_gb"), "vram_gb": amount(a, "vram_gb", 0, zero=True),
           "cpu_cores": amount(a, "cpu_cores", 1)}
    holder = str(a.get("holder") or "unnamed").strip()[:200]
    wait = clamp(int(a.get("wait_seconds", 300)), 0, MAX_WAIT)
    lease = clamp(int(a.get("lease_minutes", 30)), 1, MAX_LEASE)
    name = str(a.get("ticket") or "")
    mine = owned(agent)
    if mine:
        return True, {"acquired": False, "error": f"agent {agent!r} already holds a slot (until "
                      f"{stamp(mine['expires'])}); release it before acquiring another"}
    never = never_fits(req, measure())
    if never:
        return True, {"acquired": False, "error": never}
    since = None
    with _state:
        t = tickets.get(name)
        keep = t is not None and all(req[k] <= t["req"][k] for k in req)
        if t is not None:
            t.update(busy=True, seen=time.time())
        if keep:
            t["req"] = req
            since = t["since"]
    path = os.path.join(QUEUE, name)
    if keep and os.path.exists(path):
        write_json(path, ticket_data(holder, agent, req, since))  # same place, smaller or equal amounts
    else:
        if name:
            drop_ticket(name)
        name = take_ticket(holder, agent, req)
    deadline = time.monotonic() + wait
    got = None
    try:
        while True:
            q = queue()
            if q and q[0][0] == name:
                got = admit(req, agent, holder, lease)
                if got:
                    break
            if time.monotonic() >= deadline:
                return False, refusal(name, q, req)
            time.sleep(POLL)
    except Exception:
        drop_ticket(name)  # a failed measurement or a clash: a tool error, never a grant
        raise
    finally:
        with _state:
            if name in tickets:
                tickets[name].update(busy=False, seen=time.time())
    drop_ticket(name)
    token, rec = got
    log(f"acquired {token} ({holder}, agent {agent}): slot {rec['slot']}, {num(req['ram_gb'])} GB RAM, "
        f"{num(req['vram_gb'])} GB VRAM on card {rec['gpu']}, {num(req['cpu_cores'])} cores, lease {lease} min")
    return False, granted(token, rec)


def t_release(a):
    token = str(a.get("token", ""))
    if drop(token, "released by its holder"):
        return False, {"released": True}
    return True, {"released": False, "error": f"no slot held with token {token!r} (expired or already released)"}


def t_renew(a):
    token = str(a.get("token", ""))
    lease = clamp(int(a.get("lease_minutes", 30)), 1, MAX_LEASE)
    with _state:
        rec = held.get(token)
        if rec:
            rec["expires"] = time.time() + lease * 60
            write_json(record_path(rec["slot"]), record(token, rec))
    if not rec:
        return True, {"renewed": False, "error": f"no slot held with token {token!r} (expired or already released)"}
    return False, {"renewed": True, "expires": stamp(rec["expires"])}


def t_status(_a):
    gs, n = grants(), slot_count()
    g = grantable(measure(), gs)
    return False, {"lock": LOCK, "project": PROJECT, "slots": n, "free_slots": max(0, free_slots(gs, n)),
                   "grantable": {"ram_gb": floor1(g["ram_gb"]),
                                 "vram_gb": {str(i): floor1(v) for i, v in g["vram_gb"].items()},
                                 "cpu_cores": floor1(g["cpu_cores"])},
                   "grants": [view(r) for r in gs], "queue": [view(d) for _n, d in queue()]}


USAGE = (
    "The machine's RAM, GPUs and CPU, shared in slots and granted in FIFO order across every session and "
    "agent. Every GPU, browser, Blender, render, test, gate or benchmark run MUST be wrapped as "
    "acquire -> run -> release:\n"
    "1. acquire(agent='<your own name>', ram_gb=<RAM the run needs>, vram_gb=<VRAM it needs on one card, "
    "0 for none>, cpu_cores=<cores it needs>, holder='<who>: <what>', lease_minutes=<the run's expected "
    "minutes + margin>).\n"
    "   - Returns {acquired: true, token, gpu, ram_gb, vram_gb, cpu_cores, expires}: the slot is yours, go "
    "to step 2.\n"
    "   - Returns {acquired: false, error, available_at, ticket, place}: you are queued. error says what "
    "does not fit (requested vs available now); available_at is the earliest lease expiry after which it "
    "fits (null: not even after every grant ends). Call acquire again with the same agent and "
    f"ticket=<ticket> within {GRACE} s, with the same or smaller amounts, and repeat until it returns a "
    "token. A new acquire without the ticket, or with larger amounts, loses your place. Never run while "
    "queued.\n"
    "   - A request above 80% of a pool's total (RAM, one card's VRAM, the cores) is a tool error at once.\n"
    "2. Run the script with Bash inside its capped scope with the granted amounts and card: systemd-run "
    "--user --scope --quiet -p MemoryMax=<ram_gb>G -p MemorySwapMax=0 -p CPUQuota=<cpu_cores x 100>% "
    "-p TasksMax=... -- timeout ... env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<gpu> <command>. "
    "CUDA_DEVICE_ORDER=PCI_BUS_ID makes CUDA number the cards as nvidia-smi does, so CUDA_VISIBLE_DEVICES "
    "picks the reserved card; with gpu null no card is reserved and the run uses no GPU. Run WITHOUT "
    "flock: the server holds your slot, and a flock on ~/.gpu.lock only delays everyone's grants. For a "
    "run longer than the lease, call renew(token) before it ends.\n"
    "3. release(token) as soon as the run ends, whether it passed, failed or was killed. One run per "
    "acquire: release before thinking about the result, and acquire again for the next run. Each agent "
    "holds at most one slot.\n"
    "Use status() to see the slots, what each pool can grant now, the grants and the queue."
)

TOOLS = {
    "acquire": (t_acquire, "Step 1 of acquire -> run -> release. States the RAM, VRAM and CPU your run needs "
                "and joins the FIFO queue for a slot, waiting up to wait_seconds (max "
                f"{MAX_WAIT}). If it returns a token, the slot is yours: run your script WITHOUT flock with "
                "MemoryMax=<ram_gb>G, CPUQuota=<cpu_cores x 100>% and env CUDA_DEVICE_ORDER=PCI_BUS_ID "
                "CUDA_VISIBLE_DEVICES=<gpu> (no GPU when gpu is null), then release(token). If it returns "
                "a ticket instead, error says what does not fit and available_at when it should: call "
                f"acquire again with ticket=<ticket> within {GRACE} s, with the same or smaller amounts, and "
                "repeat until you get a token; never run while queued. Set lease_minutes to the run's "
                f"expected length plus a margin (max {MAX_LEASE}); the slot frees itself when the lease "
                "ends.\n\n" + USAGE, {
                    "agent": {"type": "string", "description": "a name for yourself, unique within this "
                              "session, e.g. 'brief 47 implementer'; one agent holds at most one slot"},
                    "ram_gb": {"type": "number", "exclusiveMinimum": 0,
                               "description": "RAM the run needs, GB; run it with MemoryMax=<ram_gb>G"},
                    "vram_gb": {"type": "number", "minimum": 0, "default": 0,
                                "description": "VRAM the run needs on one card, GB; 0 (tests, linting and "
                                "the like) gets no card"},
                    "cpu_cores": {"type": "number", "exclusiveMinimum": 0, "default": 1,
                                  "description": "CPU the run needs, in cores' worth; run it with "
                                  "CPUQuota=<cpu_cores x 100>%"},
                    "holder": {"type": "string", "description": "who and what, e.g. 'brief 47 agent: perf_probe'"},
                    "wait_seconds": {"type": "integer", "minimum": 0, "maximum": MAX_WAIT, "default": 300},
                    "lease_minutes": {"type": "integer", "minimum": 1, "maximum": MAX_LEASE, "default": 30},
                    "ticket": {"type": "string", "description": "the ticket from an earlier acquire that timed out"},
                }, ["agent", "ram_gb", "holder"]),
    "release": (t_release, "Step 3 of acquire -> run -> release. Frees your slot and its reservation for the "
                "next agent in the queue. Call it with the token from acquire as soon as the run ends, "
                "whether it passed, failed or was killed, before reading or acting on the result. One run "
                "per acquire.", {
                    "token": {"type": "string", "description": "the token acquire returned"}}, ["token"]),
    "renew": (t_renew, "Extends the lease of the slot you hold, for a run that will outlast it. Call it "
              "during step 2, before the lease ends (acquire and earlier renews return the expiry time).", {
                  "token": {"type": "string", "description": "the token acquire returned"},
                  "lease_minutes": {"type": "integer", "minimum": 1, "maximum": MAX_LEASE, "default": 30,
                                    "description": "minutes from now"}}, ["token"]),
    "status": (t_status, "Read-only: the slots (total and free), what each pool (RAM, every card's VRAM, "
               "CPU) can grant now, the grants with their amounts, cards and expiries, and the queue in "
               "order. Names appear only for your own project. Never a substitute for acquire: a free slot "
               "must still be acquired before a run.", {}, []),
}


# --- MCP over stdio --------------------------------------------------------------------------------

def call(msg):
    p = msg.get("params") or {}
    name = p.get("name")
    try:
        if name not in TOOLS:
            raise ValueError(f"unknown tool {name!r}")
        err, out = TOOLS[name][0](p.get("arguments") or {})
    except Exception as e:  # bad arguments end as a tool error, never a dead server
        err, out = True, {"error": str(e)}
    send({"jsonrpc": "2.0", "id": msg["id"],
          "result": {"content": [{"type": "text", "text": json.dumps(out, indent=1)}], "isError": err}})


def handle(msg):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return  # notifications
    if method == "initialize":
        ver = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": ver, "capabilities": {"tools": {}},
            "serverInfo": {"name": "gpu-lock", "version": "2.0.0"}, "instructions": USAGE}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": n, "description": d, "inputSchema": {"type": "object", "properties": props, "required": req}}
            for n, (_f, d, props, req) in TOOLS.items()]}})
    elif method == "tools/call":
        threading.Thread(target=call, args=(msg,), daemon=True).start()  # acquire may wait minutes
    elif method == "ping":
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    else:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}})


def main():
    threading.Thread(target=heartbeat, daemon=True).start()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
            continue
        handle(msg)
    # stdin closed: the client is gone; exiting closes the fds (freeing every slot still held) and its
    # tickets drop out of the queue as their pid is gone


if __name__ == "__main__":
    main()
