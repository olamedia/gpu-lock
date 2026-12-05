"""Tests for server.py: slots, pools, FIFO, leases and privacy, with measure() replaced by fixed numbers.

Run from this folder:  python3 -m unittest test_server -v

GPU_LOCK points into a fresh temporary directory before server.py is imported, so the real ~/.gpu.lock
files are never touched, and nvidia-smi is never called.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

TMP = tempfile.mkdtemp(prefix="gpu-lock-test-")
os.environ["GPU_LOCK"] = os.path.join(TMP, "gpu.lock")
os.environ["CLAUDE_PROJECT_DIR"] = "/projects/alpha"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import server  # noqa: E402

assert server.LOCK.startswith(TMP + os.sep), server.LOCK
REAL_MEASURE = server.measure


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


def machine(gpus=((12, 0), (12, 0)), ram=(100, 0), cpus=16):
    """A fixed measure() result: cards as (total, used) GB, RAM as (total, used) GB."""
    return {"ram": {"total": ram[0], "used": ram[1]},
            "gpus": [{"index": i, "total": t, "used": u} for i, (t, u) in enumerate(gpus)],
            "cpus": cpus}


class Stop(Exception):
    pass


class GpuLockTest(unittest.TestCase):
    def setUp(self):
        self.reset()
        self.patch("log", lambda _msg: None)
        self.use(machine())
        self.addCleanup(self.reset)

    def reset(self):
        for token in list(server.held):
            server.drop(token, "test cleanup")
        for name in list(server.tickets):
            server.drop_ticket(name)
        shutil.rmtree(server.QUEUE, ignore_errors=True)
        shutil.rmtree(server.SLOTS, ignore_errors=True)
        server.remove(server.CONFIG)

    def patch(self, attr, value):
        patcher = mock.patch.object(server, attr, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def use(self, m):
        self.patch("measure", lambda: m)

    def slots(self, n):
        server.write_json(server.CONFIG, {"slots": n})

    def acquire(self, agent, ram_gb=1, **kw):
        kw.setdefault("wait_seconds", 0)
        kw.setdefault("holder", f"{agent}: test run")
        return server.t_acquire(dict(agent=agent, ram_gb=ram_gb, **kw))

    def granted(self, agent, **kw):
        err, out = self.acquire(agent, **kw)
        self.assertFalse(err, out)
        self.assertTrue(out["acquired"], out)
        return out

    def queued(self, agent, **kw):
        err, out = self.acquire(agent, **kw)
        self.assertFalse(err, out)
        self.assertFalse(out["acquired"], out)
        self.assertIn("ticket", out)
        return out

    def test_two_fitting_requests_run_at_once_on_expected_cards(self):
        self.use(machine(gpus=((12, 2), (12, 1))))
        a = self.granted("a", vram_gb=4)
        b = self.granted("b", vram_gb=4)
        self.assertEqual(a["gpu"], 1)  # card 1: 9.6 - 1 = 8.6 beats card 0: 9.6 - 2 = 7.6
        self.assertEqual(b["gpu"], 0)  # card 1 now: 9.6 - max(1, 4) = 5.6; card 0 still 7.6
        self.assertEqual(sorted(r["agent"] for r in server.grants()), ["a", "b"])
        self.assertEqual(len(server.held), 2)

    def test_over_grantable_request_gets_error_and_available_at(self):
        self.use(machine(gpus=((12, 0),)))
        a = self.granted("a", vram_gb=8, lease_minutes=10)
        b = self.queued("b", vram_gb=4)
        self.assertEqual(b["error"], "requested 4 GB VRAM, at most 1.6 GB is available")
        self.assertEqual(b["available_at"], a["expires"])
        self.assertEqual(b["place"], 1)

    def test_available_at_is_null_when_grants_ending_does_not_help(self):
        self.use(machine(gpus=((12, 8),)))  # 8 GB used outside the lock: 9.6 - 8 = 1.6 grantable
        self.granted("a", vram_gb=1)
        b = self.queued("b", vram_gb=4)
        self.assertEqual(b["error"], "requested 4 GB VRAM, at most 1.6 GB is available")
        self.assertIsNone(b["available_at"])

    def test_request_above_80_percent_of_a_card_errors_at_once(self):
        err, out = self.acquire("a", vram_gb=10)
        self.assertTrue(err)
        self.assertFalse(out["acquired"])
        self.assertIn("requested 10 GB VRAM", out["error"])
        self.assertNotIn("ticket", out)
        self.assertEqual(server.queue(), [])
        self.assertEqual(server.tickets, {})
        self.assertEqual(server.grants(), [])

    def test_cpu_granted_up_to_80_percent_of_cores_then_cpu_error(self):
        self.use(machine(cpus=10))  # floor(0.8 x 10) = 8 cores for all agents together
        self.slots(4)
        self.granted("a", cpu_cores=3)
        big = self.queued("big", cpu_cores=8)
        self.assertEqual(big["error"], "requested 8 CPU cores, at most 5 are available")
        server.drop_ticket(big["ticket"])
        self.granted("b", cpu_cores=5)
        c = self.queued("c", cpu_cores=1)
        self.assertEqual(c["error"], "requested 1 CPU cores, at most 0 are available")

    def test_second_acquire_from_same_agent_is_refused(self):
        a = self.granted("a")
        err, again = self.acquire("a")
        self.assertTrue(err)
        self.assertFalse(again["acquired"])
        self.assertIn("already holds a slot", again["error"])
        self.assertNotIn("ticket", again)
        self.assertEqual(len(server.held), 1)
        self.assertEqual(server.t_release({"token": a["token"]}), (False, {"released": True}))
        self.granted("a")

    def test_no_vram_gets_no_card_and_vram_gets_exactly_one(self):
        a = self.granted("a")
        self.assertEqual(a["vram_gb"], 0)
        self.assertIsNone(a["gpu"])
        b = self.granted("b", vram_gb=1)
        self.assertIsInstance(b["gpu"], int)
        self.assertIn(b["gpu"], (0, 1))
        records = {r["agent"]: r for r in server.grants()}
        self.assertIsNone(records["a"]["gpu"])
        self.assertEqual(records["b"]["gpu"], b["gpu"])
        vram = server.t_status({})[1]["grantable"]["vram_gb"]
        self.assertEqual(vram[str(b["gpu"])], 8.6)
        self.assertEqual(vram[str(1 - b["gpu"])], 9.6)

    def test_fresh_grant_counts_as_taken_before_memory_is_used(self):
        self.use(machine(gpus=((12, 0),), ram=(100, 0)))
        self.granted("a", ram_gb=50, vram_gb=6)
        g = server.t_status({})[1]["grantable"]
        self.assertEqual(g["ram_gb"], 30)  # 80 - max(0 used, 50 reserved)
        self.assertEqual(g["vram_gb"]["0"], 3.6)  # 9.6 - max(0 used, 6 reserved)
        b = self.queued("b", vram_gb=4)
        self.assertEqual(b["error"], "requested 4 GB VRAM, at most 3.6 GB is available")
        server.drop_ticket(b["ticket"])
        c = self.queued("c", ram_gb=31)
        self.assertEqual(c["error"], "requested 31 GB RAM, at most 30 GB is available")

    def test_fifo_small_request_does_not_jump_a_waiting_large_one(self):
        self.use(machine(gpus=((12, 0),)))
        self.granted("a", vram_gb=8)
        big = self.queued("big", vram_gb=6)
        self.assertEqual(big["place"], 1)
        small = self.queued("small", ram_gb=1)  # would fit now, but big waits ahead of it
        self.assertEqual(small["place"], 2)
        self.assertEqual(small["error"], "queued at place 2")
        self.assertNotIn("available_at", small)
        self.assertEqual([t["agent"] for t in small["ahead"]], ["big"])
        self.assertEqual([r["agent"] for r in server.grants()], ["a"])
        again = self.granted("big", vram_gb=1, ticket=big["ticket"])  # same place, smaller amount
        self.assertEqual(again["vram_gb"], 1)

    def test_repeat_keeps_place_only_with_same_or_smaller_amounts(self):
        self.use(machine(gpus=((12, 0),)))
        self.granted("a", vram_gb=8)
        big = self.queued("big", vram_gb=6)
        smaller = self.queued("big", vram_gb=5, ticket=big["ticket"])
        self.assertEqual(smaller["ticket"], big["ticket"])
        self.assertEqual(server.read_json(os.path.join(server.QUEUE, big["ticket"]))["vram_gb"], 5)
        larger = self.queued("big", vram_gb=7, ticket=big["ticket"])
        self.assertNotEqual(larger["ticket"], big["ticket"])
        self.assertFalse(os.path.exists(os.path.join(server.QUEUE, big["ticket"])))

    def test_expired_lease_frees_its_slot_and_reservation(self):
        self.use(machine(gpus=((12, 0),)))
        a = self.granted("a", vram_gb=6)
        self.granted("b", ram_gb=1)
        c = self.queued("c", vram_gb=5)
        self.assertEqual(c["error"], "all 2 slots are taken; requested 5 GB VRAM, at most 3.6 GB is available")
        self.assertEqual(c["available_at"], a["expires"])
        with server._state:
            server.held[a["token"]]["expires"] = time.time() - 1
        with mock.patch.object(server.time, "sleep", side_effect=[None, Stop()]):
            with self.assertRaises(Stop):
                server.heartbeat()  # one pass: drops the expired lease
        self.assertNotIn(a["token"], server.held)
        self.assertEqual([r["agent"] for r in server.grants()], ["b"])
        c2 = self.granted("c", vram_gb=5, ticket=c["ticket"])
        self.assertEqual(c2["gpu"], 0)

    def test_failed_measurement_is_a_tool_error_and_drops_the_ticket(self):
        calls = iter([machine(), RuntimeError("cannot measure VRAM with nvidia-smi: test")])

        def flaky():
            v = next(calls)
            if isinstance(v, Exception):
                raise v
            return v

        self.patch("measure", flaky)
        with self.assertRaises(RuntimeError):
            server.t_acquire({"agent": "a", "ram_gb": 1, "holder": "a: test", "wait_seconds": 0})
        self.assertEqual(server.queue(), [])
        self.assertEqual(server.tickets, {})
        self.assertEqual(server.held, {})

    def test_status_shows_no_names_from_another_project(self):
        self.use(machine(gpus=((12, 0),)))
        ours = self.granted("alpha-agent", ram_gb=2)
        with mock.patch.object(server, "PROJECT", "/projects/beta"):
            theirs = self.granted("beta-agent", vram_gb=9, holder="beta-agent: secret run")
            self.queued("beta-waiter", vram_gb=5, holder="beta-waiter: queued run")
        waiting = self.queued("alpha-waiter", ram_gb=1)
        _err, st = server.t_status({})
        text = json.dumps(st) + json.dumps(waiting)
        for secret in ("/projects/beta", "beta-agent", "beta-waiter", "secret run", "queued run",
                       theirs["token"], ours["token"]):
            self.assertNotIn(secret, text)
        mine = [g for g in st["grants"] if g.get("agent") == "alpha-agent"]
        anon = [g for g in st["grants"] if "agent" not in g]
        self.assertEqual(len(mine), 1)
        self.assertEqual(len(anon), 1)
        self.assertEqual(set(anon[0]), {"ram_gb", "vram_gb", "cpu_cores", "gpu", "expires"})
        self.assertEqual((anon[0]["vram_gb"], anon[0]["gpu"]), (9, 0))
        self.assertEqual(set(st["queue"][0]), {"ram_gb", "vram_gb", "cpu_cores"})
        self.assertEqual(st["queue"][1]["agent"], "alpha-waiter")
        self.assertEqual(set(waiting["ahead"][0]), {"ram_gb", "vram_gb", "cpu_cores"})
        with mock.patch.object(server, "PROJECT", "/projects/beta"):
            _err, theirs_view = server.t_status({})
        text = json.dumps(theirs_view)
        for secret in ("/projects/alpha", "alpha-agent", "alpha-waiter"):
            self.assertNotIn(secret, text)
        self.assertIn("beta-agent", text)

    def test_measure_parses_nvidia_smi_without_running_it(self):
        out = subprocess.CompletedProcess(server.SMI, 0, stdout="0, 12288, 1796\n1, 12288, 3\n", stderr="")
        with mock.patch.object(server.subprocess, "run", return_value=out):
            m = REAL_MEASURE()
        self.assertEqual(m["gpus"], [{"index": 0, "total": 12.0, "used": 1796 / 1024},
                                     {"index": 1, "total": 12.0, "used": 3 / 1024}])
        self.assertGreater(m["ram"]["total"], 0)
        self.assertGreaterEqual(m["cpus"], 1)
        failed = subprocess.CompletedProcess(server.SMI, 9, stdout="", stderr="no devices")
        with mock.patch.object(server.subprocess, "run", return_value=failed):
            with self.assertRaises(RuntimeError):
                REAL_MEASURE()


if __name__ == "__main__":
    unittest.main()
