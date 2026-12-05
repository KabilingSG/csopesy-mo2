"""CSOPESY MO2 - Multitasking OS (MO1 scheduler + demand paging + backing store).

Entry point: main() in this file (run `python csopesy.py`).
See README.txt for details.
"""
import os
import random
import sys
import threading
import time
from collections import deque

# ---------------------------------------------------------------------------
# Emulator constants (these are the "emulator changes" some quiz items ask for)
# ---------------------------------------------------------------------------
TICKS_PER_SECOND = 100      # real-time speed of the CPU tick counter
GEN_CYCLE_TICKS = 10        # one "batch-process-freq" unit, in CPU ticks
ALTERNATING_MODE = False    # True => PRINT("Value from: "+x) / ADD(x,x,[1-10]) alternating
UINT16_MAX = 65535
MAX_FOR_DEPTH = 3
MAX_LOGS = 1000
SMI_LOG_LINES = 50
LIVE_FEED_SECONDS = 1.0     # how often an attached process screen shows new output
LOG_FILE = "csopesy-log.txt"
STORE_FILE = "csopesy-backing-store.txt"
SYMTAB_BYTES = 64           # symbol table segment (32 x uint16)
MAX_VARS = 32
UINT32_MAX = 2 ** 32

BANNER = r"""
  ____ ____   ___  ____  _____ ______   __
 / ___/ ___| / _ \|  _ \| ____/ ___\ \ / /
| |   \___ \| | | | |_) |  _| \___ \\ V /
| |___ ___) | |_| |  __/| |___ ___) || |
 \____|____/ \___/|_|   |_____|____/ |_|
"""


def stamp():
    return time.strftime("%m/%d/%Y %I:%M:%S%p")


def clamp16(v):
    return max(0, min(UINT16_MAX, v))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
class Config:
    def __init__(self):
        self.num_cpu = 4
        self.scheduler = "fcfs"
        self.quantum = 5
        self.batch_freq = 1
        self.min_ins = 1000
        self.max_ins = 2000
        self.delay = 0
        self.gen_cycle = GEN_CYCLE_TICKS
        self.alternating = ALTERNATING_MODE
        self.max_mem = 4096
        self.frame_size = 64
        self.min_mem = 64
        self.max_mem_proc = 64


def find_config():
    for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        p = os.path.join(base, "config.txt")
        if os.path.isfile(p):
            return p
    return None


def load_config():
    """Returns (Config, None) or (None, error message)."""
    path = find_config()
    if not path:
        return None, "config.txt not found."
    raw = {}
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                raw[parts[0].lower()] = parts[1].strip().strip('"').strip("'").strip()
    aliases = {"delays-per-exec": "delay-per-exec", "max-memper-proc": "max-mem-per-proc",
               "min-memper-proc": "min-mem-per-proc", "max-overallmem": "max-overall-mem",
               "mem-perframe": "mem-per-frame"}
    for a, b in aliases.items():
        if a in raw and b not in raw:
            raw[b] = raw[a]
    required = ["num-cpu", "scheduler", "quantum-cycles", "batch-process-freq",
                "min-ins", "max-ins", "delay-per-exec", "max-overall-mem", "mem-per-frame",
                "min-mem-per-proc", "max-mem-per-proc"]
    for k in required:
        if k not in raw:
            return None, "config.txt is missing parameter '%s'." % k

    def num(key, lo, hi):
        try:
            v = int(raw[key])
        except ValueError:
            raise ValueError("'%s' must be an integer." % key)
        if not lo <= v <= hi:
            raise ValueError("'%s' must be in range [%d, %d]." % (key, lo, hi))
        return v

    c = Config()
    try:
        c.num_cpu = num("num-cpu", 1, 128)
        c.scheduler = raw["scheduler"].lower()
        if c.scheduler not in ("fcfs", "rr"):
            raise ValueError("'scheduler' must be \"fcfs\" or \"rr\".")
        c.quantum = num("quantum-cycles", 1, UINT32_MAX)
        c.batch_freq = num("batch-process-freq", 1, UINT32_MAX)
        c.min_ins = num("min-ins", 1, UINT32_MAX)
        c.max_ins = num("max-ins", 1, UINT32_MAX)
        c.delay = num("delay-per-exec", 0, UINT32_MAX)
        if c.min_ins > c.max_ins:
            raise ValueError("'min-ins' must not exceed 'max-ins'.")
        # MO2 memory parameters (quiz configs use values outside the nominal range, so only >= 1)
        c.max_mem = num("max-overall-mem", 1, UINT32_MAX)
        c.frame_size = num("mem-per-frame", 1, UINT32_MAX)
        c.min_mem = num("min-mem-per-proc", 1, UINT32_MAX)
        c.max_mem_proc = max(c.min_mem, num("max-mem-per-proc", 1, UINT32_MAX))
        if c.frame_size > c.max_mem:
            raise ValueError("'mem-per-frame' must not exceed 'max-overall-mem'.")
        # optional, not part of the base spec
        if "gen-cycle-ticks" in raw:
            c.gen_cycle = num("gen-cycle-ticks", 1, UINT32_MAX)
        if "instruction-mode" in raw:
            m = raw["instruction-mode"].lower()
            if m not in ("random", "alternating"):
                raise ValueError("'instruction-mode' must be random or alternating.")
            c.alternating = (m == "alternating")
    except ValueError as e:
        return None, "Invalid config.txt: %s" % e
    return c, None


# ---------------------------------------------------------------------------
# Instruction generation
#   Instruction tuples:
#     ("PRINT", prefix, var|None)   ("DECLARE", var, value)
#     ("ADD", dst, a, b)  ("SUBTRACT", dst, a, b)   (a/b: variable name or int)
#     ("SLEEP", ticks)
#   FOR([body], repeats) is expanded lazily while the generator is consumed,
#   every executed instruction counts as one line of code. Nesting <= 3.
# ---------------------------------------------------------------------------
VAR_POOL = ["a", "b", "c", "d", "x", "y", "z"]


def _simple(rng, name, mem):
    kind = rng.choices(["PRINT", "DECLARE", "ADD", "SUBTRACT", "SLEEP", "READ", "WRITE"],
                       weights=[4, 2, 3, 3, 1, 2, 2])[0]
    if kind == "READ":
        return ("READ", rng.choice(VAR_POOL), rng.randrange(0, mem - 1, 2))
    if kind == "WRITE":
        return ("WRITE", rng.randrange(0, mem - 1, 2),
                rng.choice(VAR_POOL) if rng.random() < 0.5 else rng.randint(0, 1000))
    if kind == "PRINT":
        return ("PRINT", "Hello world from %s!" % name, None)
    if kind == "DECLARE":
        return ("DECLARE", rng.choice(VAR_POOL), rng.randint(0, 1000))
    if kind == "SLEEP":
        return ("SLEEP", rng.randint(1, 10))

    def operand():
        return rng.choice(VAR_POOL) if rng.random() < 0.5 else rng.randint(0, 100)
    return (kind, rng.choice(VAR_POOL), operand(), operand())


def _block(budget, depth, rng, name, mem):
    while budget > 0:
        if depth < MAX_FOR_DEPTH and budget >= 2 and rng.random() < 0.08:
            body_len = rng.randint(1, min(5, budget // 2))
            repeats = rng.randint(2, max(2, min(5, budget // body_len)))
            body = list(_block(body_len, depth + 1, rng, name, mem))
            for _ in range(repeats):
                yield from body
            budget -= body_len * repeats
        else:
            yield _simple(rng, name, mem)
            budget -= 1


def make_program(total, name, rng, alternating, mem=64):
    if alternating:
        def alt():
            for i in range(total):
                if i % 2 == 0:
                    yield ("PRINT", "Value from: ", "x")
                else:
                    yield ("ADD", "x", "x", rng.randint(1, 10))
        return alt()
    return _block(total, 0, rng, name, mem)


# ---------------------------------------------------------------------------
# screen -c  user-defined instruction parser
# ---------------------------------------------------------------------------
def _split_outside_quotes(text, sep):
    out, cur, q = [], [], False
    for ch in text:
        if ch == '"':
            q = not q
        if ch == sep and not q:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return out


def _operand(tok):
    try:
        return int(tok, 0)
    except ValueError:
        return tok if tok and not tok[0].isdigit() else None


def parse_user_program(body):
    """Returns a list of instruction tuples, or None if invalid (1-50 instructions)."""
    prog = []
    for raw in _split_outside_quotes(body, ";"):
        raw = raw.strip()
        if not raw:
            continue
        kw = raw.replace("(", " ", 1).split(None, 1)[0].upper()
        toks = raw.split()
        if kw == "PRINT":
            inner = raw[raw.upper().index("PRINT") + 5:].strip()
            if inner.startswith("("):
                inner = inner[1:]
            if inner.endswith(")"):
                inner = inner[:-1]
            parts = [t.strip() for t in _split_outside_quotes(inner, "+")]
            prefix, var = "", None
            for k, t in enumerate(parts):
                if t.startswith('"') and t.endswith('"') and len(t) >= 2 and var is None and k == 0:
                    prefix = t[1:-1]
                elif t and not t.startswith('"') and var is None and not t[0].isdigit():
                    var = t
                else:
                    return None
            prog.append(("PRINT", prefix, var))
        elif kw == "DECLARE" and len(toks) == 3 and _operand(toks[2]) is not None \
                and isinstance(_operand(toks[1]), str) and isinstance(_operand(toks[2]), int):
            prog.append(("DECLARE", toks[1], clamp16(_operand(toks[2]))))
        elif kw in ("ADD", "SUBTRACT") and len(toks) == 4:
            a, b, c = toks[1], _operand(toks[2]), _operand(toks[3])
            if not isinstance(_operand(a), str) or b is None or c is None:
                return None
            prog.append((kw, a, b, c))
        elif kw == "READ" and len(toks) == 3 and isinstance(_operand(toks[1]), str) \
                and _operand(toks[2]) is not None:
            prog.append(("READ", toks[1], _operand(toks[2])))
        elif kw == "WRITE" and len(toks) == 3 and _operand(toks[1]) is not None \
                and _operand(toks[2]) is not None:
            prog.append(("WRITE", _operand(toks[1]), _operand(toks[2])))
        elif kw == "SLEEP" and len(toks) == 2 and isinstance(_operand(toks[1]), int):
            prog.append(("SLEEP", _operand(toks[1])))
        else:
            return None
    return prog if 1 <= len(prog) <= 50 else None


# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------
class Process:
    def __init__(self, pid, name, total, alternating, rng, mem_size=64, frame_size=64, program=None):
        self.pid = pid
        self.name = name
        self.total = total
        self.executed = 0
        self.vars = {"x": 0} if alternating and program is None else {}
        self.mem_size = max(SYMTAB_BYTES, mem_size)
        self.pages = -(-self.mem_size // frame_size)
        self.program = program if program is not None else make_program(
            total, name, rng, alternating, self.mem_size)
        self.pending = None          # next instruction (peeked before page-fault handling)
        self.logs = deque(maxlen=MAX_LOGS)
        self.created = stamp()
        self.finished_at = None
        self.core = None
        self.finished = False
        self.delay_left = 0
        self.quantum_used = 0
        self.wake_tick = 0
        # MO2 memory state
        self.frame_of = None         # page -> frame (-1 = not resident)
        self.in_store = None         # page -> 0 untouched / 1 resident / 2 in backing store
        self.resident = 0
        self.mem = {}                # emulated memory: address -> uint16
        self.violated = False
        self.vtime = None
        self.vaddr = None

    def peek(self):
        if self.pending is None:
            self.pending = next(self.program)
        return self.pending

    def _val(self, o):
        if isinstance(o, int):
            return clamp16(o)
        return self.vars.get(o, 0)

    def addr_of(self, o):
        return o if isinstance(o, int) else self.vars.get(o, 0)

    def set_var(self, name, v):
        if name in self.vars or len(self.vars) < MAX_VARS:   # symbol table holds 32 vars
            self.vars[name] = clamp16(v)

    def execute(self, core):
        """Executes the pending instruction. Returns the instruction tuple."""
        ins = self.pending
        self.pending = None
        op = ins[0]
        if op == "PRINT":
            text = ins[1]
            if ins[2] is not None:
                text += str(self._val(ins[2]))
            self.logs.append("(%s) Core:%d \"%s\"" % (stamp(), core, text))
        elif op == "DECLARE":
            self.set_var(ins[1], ins[2])
        elif op == "ADD":
            self.set_var(ins[1], self._val(ins[2]) + self._val(ins[3]))
        elif op == "SUBTRACT":
            self.set_var(ins[1], self._val(ins[2]) - self._val(ins[3]))
        elif op == "READ":
            self.set_var(ins[1], self.mem.get(self.addr_of(ins[2]), 0))
        elif op == "WRITE":
            self.mem[self.addr_of(ins[1])] = self._val(ins[2])
        self.executed += 1
        return ins


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
class Scheduler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lock = threading.RLock()
        self.rng = random.Random()
        self.tick = 0
        self.cores = [None] * cfg.num_cpu
        self.ready = deque()
        self.sleeping = []
        self.processes = {}      # name -> Process (all, incl. finished)
        self.finished = []
        self.next_pid = 1
        self.auto_counter = 0
        self.generating = False
        self.stop_flag = False
        self.gen_period = cfg.batch_freq * cfg.gen_cycle
        # MO2: memory manager state
        self.terminated = []     # processes killed by memory access violation
        self.memwait = []        # processes larger than total memory (can never be admitted)
        self.total_frames = cfg.max_mem // cfg.frame_size
        n = self.total_frames
        self.f_owner = [None] * n
        self.f_page = [0] * n
        self.f_stamp = [0] * n
        self.f_used = [False] * n
        self.free_frames = list(range(n - 1, -1, -1))
        self.fifo = deque()      # (frame, stamp) in allocation order -> FIFO page replacement
        self.stamp_ctr = 0
        self.used_frames = 0
        self.store_pages = 0
        self.paged_in = 0
        self.paged_out = 0
        self.idle_ticks = 0
        self.active_ticks = 0
        self.store_dirty = True

    # -- process creation --
    def roll_mem(self):
        lo = 0
        while (1 << lo) < self.cfg.min_mem:
            lo += 1
        hi = 0
        while (1 << (hi + 1)) <= self.cfg.max_mem_proc:
            hi += 1
        return self.cfg.min_mem if lo > hi else 1 << self.rng.randint(lo, hi)

    def create(self, name, mem_size=None, program=None):
        if program is not None:
            total = len(program)
        else:
            total = self.rng.randint(self.cfg.min_ins, self.cfg.max_ins)
        if mem_size is None:
            mem_size = self.roll_mem()
        p = Process(self.next_pid, name, total, self.cfg.alternating, self.rng,
                    mem_size, self.cfg.frame_size, iter(program) if program is not None else None)
        self.next_pid += 1
        self.processes[name] = p
        self.ready.append(p)
        self._assign()
        return p

    def auto_name(self):
        while True:
            self.auto_counter += 1
            n = "p%02d" % self.auto_counter
            if n not in self.processes:
                return n

    # -- one CPU tick --
    def step(self):
        with self.lock:
            self.tick += 1
            if self.sleeping:
                still = []
                for p in self.sleeping:
                    if self.tick >= p.wake_tick:
                        self.ready.append(p)
                    else:
                        still.append(p)
                self.sleeping = still
            if self.generating and self.tick % self.gen_period == 0:
                self.create(self.auto_name())
            self._assign()
            rr = self.cfg.scheduler == "rr"
            for i, p in enumerate(self.cores):
                if p is None:
                    self.idle_ticks += 1
                    continue
                p.quantum_used += 1
                self.active_ticks += 1
                if p.delay_left > 0:
                    p.delay_left -= 1
                else:
                    res = self._prepare(p, p.peek())   # demand paging happens here
                    if res == "viol":
                        self._terminate(p, i)
                        continue
                    if res == "stall":                  # could not get a valid frame this tick
                        self.active_ticks -= 1
                        self.idle_ticks += 1
                    else:
                        ins = p.execute(i)
                        if p.executed >= p.total:
                            p.finished = True
                            p.finished_at = stamp()
                            p.core = None
                            self.cores[i] = None
                            self.finished.append(p)
                            self._release(p)
                            continue
                        p.delay_left = self.cfg.delay
                        if ins[0] == "SLEEP":
                            p.wake_tick = self.tick + ins[1] + 1
                            p.core = None
                            p.quantum_used = 0
                            self.cores[i] = None
                            if ins[1] > 0:
                                self.sleeping.append(p)
                            else:
                                self.ready.append(p)
                            continue
                if rr and p.quantum_used >= self.cfg.quantum:
                    p.quantum_used = 0
                    if self.ready:
                        p.core = None
                        self.cores[i] = None
                        self.ready.append(p)
            self._assign()

    # -- MO2 memory manager --
    def _terminate(self, p, core):
        p.violated = True
        p.finished = True
        p.vtime = time.strftime("%H:%M:%S")
        p.core = None
        self.cores[core] = None
        self.terminated.append(p)
        self._release(p)

    def _release(self, p):
        if p.frame_of is not None:
            for pg in range(len(p.frame_of)):
                f = p.frame_of[pg]
                if f >= 0:
                    self.f_used[f] = False
                    self.free_frames.append(f)
                    self.used_frames -= 1
                    p.frame_of[pg] = -1
                if p.in_store[pg] == 2:
                    self.store_pages -= 1
                p.in_store[pg] = 0
        p.resident = 0
        p.mem = {}
        self.store_dirty = True

    def _prepare(self, p, ins):
        """Brings every page the instruction touches into physical memory.
        Returns 'ok', 'stall' (no frame available yet) or 'viol' (invalid address)."""
        fs = self.cfg.frame_size
        need = {0}
        op = ins[0]

        def vp(name, dest):
            if name in p.vars:
                idx = list(p.vars).index(name)
            elif dest and len(p.vars) < MAX_VARS:
                idx = len(p.vars)
            else:
                return
            need.add(idx * 2 // fs)

        addr = None
        if op == "PRINT":
            if ins[2] is not None:
                vp(ins[2], False)
        elif op == "DECLARE":
            vp(ins[1], True)
        elif op in ("ADD", "SUBTRACT"):
            vp(ins[1], True)
            for o in ins[2:4]:
                if isinstance(o, str):
                    vp(o, False)
        elif op == "READ":
            vp(ins[1], True)
            addr = p.addr_of(ins[2])
            if isinstance(ins[2], str):
                vp(ins[2], False)
        elif op == "WRITE":
            addr = p.addr_of(ins[1])
            for o in ins[1:3]:
                if isinstance(o, str):
                    vp(o, False)
        if addr is not None:
            if addr + 2 > p.mem_size:
                p.vaddr = "0x%X" % addr
                return "viol"
            need.add(addr // fs)
            need.add((addr + 1) // fs)
        pin = sorted(need)
        for pg in pin:
            if not self._ensure(p, pg, pin):
                return "stall"
        return "ok"

    def _ensure(self, p, pg, pin):
        if p.frame_of[pg] >= 0:
            return True
        evicted = False
        if self.free_frames:
            f = self.free_frames.pop()
        else:
            f = -1
            defer = []
            while self.fifo:                     # page replacement: FIFO victim
                fr, st = self.fifo.popleft()
                if not self.f_used[fr] or self.f_stamp[fr] != st:
                    continue
                owner, vpg = self.f_owner[fr], self.f_page[fr]
                if owner is p and vpg in pin:    # never evict a page this instruction needs
                    defer.append((fr, st))
                    continue
                owner.frame_of[vpg] = -1         # victim goes to the backing store
                owner.resident -= 1
                owner.in_store[vpg] = 2
                self.store_pages += 1
                self.paged_out += 1
                self.store_dirty = True
                self.f_used[fr] = False
                f = fr
                evicted = True
                break
            self.fifo.extend(defer)
            if f < 0:
                return False
        self.stamp_ctr += 1
        self.f_used[f] = True
        self.f_owner[f] = p
        self.f_page[f] = pg
        self.f_stamp[f] = self.stamp_ctr
        self.fifo.append((f, self.stamp_ctr))
        p.frame_of[pg] = f
        p.resident += 1
        if p.in_store[pg] == 2:
            self.store_pages -= 1
        p.in_store[pg] = 1
        self.paged_in += 1                       # page fault serviced
        if not evicted:
            self.used_frames += 1
        return True

    def flush_store(self):
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), STORE_FILE)
        fs = self.cfg.frame_size
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("CSOPESY BACKING STORE (pages currently swapped out)\n")
                f.write("frame size: %d bytes | pages in store: %d | total paged out: %d | "
                        "total paged in: %d\n\n" % (fs, self.store_pages, self.paged_out, self.paged_in))
                lines = 0
                for p in self.processes.values():
                    if p.finished or p.in_store is None:
                        continue
                    words = {}
                    for a, v in p.mem.items():
                        words.setdefault(a // fs, []).append("0x%X=%d" % (a, v))
                    for pg, st in enumerate(p.in_store):
                        if st != 2:
                            continue
                        lines += 1
                        if lines > 20000:
                            f.write("... truncated ...\n")
                            self.store_dirty = False
                            return
                        f.write("pid=%d name=%s page=%d data=[%s]\n" % (
                            p.pid, p.name, pg, " ".join(words.get(pg, ["zeros"]))))
            self.store_dirty = False
        except OSError:
            pass

    def vmstat(self):
        with self.lock:
            self.flush_store()
            fs = self.cfg.frame_size
            used = self.used_frames * fs
            rows = [(self.cfg.max_mem, "bytes total memory"), (used, "bytes used memory"),
                    (used, "bytes active memory"),
                    (self.store_pages * fs, "bytes inactive memory (in backing store)"),
                    (self.cfg.max_mem - used, "bytes free memory"),
                    (self.idle_ticks, "idle cpu ticks"), (self.active_ticks, "active cpu ticks"),
                    (self.idle_ticks + self.active_ticks, "total cpu ticks"),
                    (self.paged_in, "num paged in"), (self.paged_out, "num paged out")]
            return "\n".join("%14d %s" % r for r in rows)

    @staticmethod
    def _fmt(b):
        if b >= 1 << 20 and b % (1 << 20) == 0:
            return "%dMiB" % (b >> 20)
        if b >= 1024 and b % 1024 == 0:
            return "%dKiB" % (b >> 10)
        return "%dB" % b

    def process_smi(self):
        with self.lock:
            fs = self.cfg.frame_size
            used = self.used_frames * fs
            util = int(round(100.0 * sum(1 for c in self.cores if c) / len(self.cores)))
            lines = ["--------------------------------------------",
                     "| PROCESS-SMI V01.00 Driver Version: 01.00 |",
                     "--------------------------------------------",
                     "CPU-Util: %d%%" % util,
                     "Memory Usage: %s / %s" % (self._fmt(used), self._fmt(self.cfg.max_mem)),
                     "Memory Util: %d%%" % (100 * used // self.cfg.max_mem),
                     "",
                     "============================================",
                     "Running processes and memory usage:",
                     "--------------------------------------------"]
            shown = 0
            for p in self.cores:
                if p is not None and shown < 40:
                    lines.append("%-12s %s   [running on core %d]" % (p.name, self._fmt(p.resident * fs), p.core))
                    shown += 1
            if not shown:
                lines.append("(no running processes)")
            if self.memwait:
                lines.append("Processes waiting for memory (larger than total memory): %d" % len(self.memwait))
            lines.append("--------------------------------------------")
            return "\n".join(lines)

    def _assign(self):
        for i in range(len(self.cores)):
            if self.cores[i] is not None:
                continue
            while self.ready:
                p = self.ready.popleft()
                if p.pages > self.total_frames:      # can never fit in memory: stays waiting
                    self.memwait.append(p)
                    continue
                if p.frame_of is None:
                    p.frame_of = [-1] * p.pages
                    p.in_store = [0] * p.pages
                p.core = i
                p.quantum_used = 0
                self.cores[i] = p
                break

    # -- reporting --
    def report(self):
        with self.lock:
            used = sum(1 for c in self.cores if c is not None)
            total = len(self.cores)
            util = int(round(100.0 * used / total))
            lines = ["CPU utilization: %d%%" % util,
                     "Cores used: %d" % used,
                     "Cores available: %d" % (total - used),
                     "",
                     "--------------------------------------",
                     "Running processes:"]
            for i, p in enumerate(self.cores):
                if p is not None:
                    lines.append("%-12s (%s)   Core: %d   %d / %d" %
                                 (p.name, p.created, i, p.executed, p.total))
            waiting = len(self.ready) + len(self.sleeping)
            if waiting:
                lines.append("(%d more process(es) waiting for a core)" % waiting)
            if self.memwait:
                lines.append("(%d process(es) waiting for memory - larger than total memory)" % len(self.memwait))
            lines += ["", "Finished processes:"]
            for p in self.finished:
                lines.append("%-12s (%s)   Finished   %d / %d" %
                             (p.name, p.finished_at, p.total, p.total))
            for p in self.terminated:
                lines.append("%-12s (%s)   Terminated (memory access violation at %s)" %
                             (p.name, p.vtime, p.vaddr))
            lines.append("--------------------------------------")
            return "\n".join(lines)

    def find_live(self, name):
        with self.lock:
            p = self.processes.get(name)
            return p if p and not p.finished else None

    def smi(self, p):
        with self.lock:
            lines = ["Process name: %s" % p.name, "ID: %d" % p.pid, "Logs:"]
            logs = list(p.logs)[-SMI_LOG_LINES:]
            lines += logs if logs else ["(no output yet)"]
            lines.append("")
            if p.finished:
                lines.append("Finished!")
            else:
                lines.append("Current instruction line: %d" % p.executed)
                lines.append("Lines of code: %d" % p.total)
            return "\n".join(lines)

    # -- clock thread --
    def run_clock(self):
        period = 1.0 / TICKS_PER_SECOND
        nxt = time.perf_counter()
        last_flush = nxt
        while not self.stop_flag:
            now = time.perf_counter()
            if self.store_dirty and now - last_flush > 2.0:
                with self.lock:
                    self.flush_store()
                last_flush = now
            if now >= nxt:
                self.step()
                nxt += period
                if now - nxt > 0.25:     # fell behind; don't spiral
                    nxt = now
            else:
                time.sleep(min(nxt - now, 0.002))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def clear():
    os.system("cls" if os.name == "nt" else "clear")


def print_header():
    clear()
    print(BANNER)
    print("Welcome to CSOPESY Emulator!")
    print("Type 'initialize' to begin, 'exit' to quit.\n")


def live_feed(sched, p, stop):
    """Prints the process's newest PRINT output about once a second while attached."""
    prompt = "[%s] root:\\> " % p.name
    last = p.logs[-1] if p.logs else None
    while not stop.wait(LIVE_FEED_SECONDS):
        with sched.lock:
            newest = p.logs[-1] if p.logs else None
            done = p.finished
        if newest is not None and newest != last:
            last = newest
            print("\n" + newest + "\n" + prompt, end="", flush=True)
        if done:
            print("\nFinished!\n" + prompt, end="", flush=True)
            return


def process_screen(sched, p):
    clear()
    print(sched.smi(p))
    print()
    stop = threading.Event()
    threading.Thread(target=live_feed, args=(sched, p, stop), daemon=True).start()
    try:
        _process_loop(sched, p)
    finally:
        stop.set()


def _process_loop(sched, p):
    while True:
        try:
            line = input("[%s] root:\\> " % p.name).strip()
        except (EOFError, KeyboardInterrupt):
            return
        cmd = line.lower()
        if cmd == "process-smi":
            print(sched.smi(p))
        elif cmd == "exit":
            clear()
            return
        elif cmd == "":
            continue
        elif cmd in ("screen -ls", "screen-ls"):
            print(sched.report())
        elif cmd.split()[:2] == ["screen", "-r"] and line.split()[2:3] == [p.name]:
            clear()
            print(sched.smi(p))
        else:
            print("Unknown command. Available: process-smi, screen -ls, screen -r %s, exit" % p.name)


def valid_mem(tok):
    try:
        v = int(tok)
    except ValueError:
        return None
    return v if 64 <= v <= 65536 and v & (v - 1) == 0 else None


def cmd_screen(sched, args, line):
    usage = ("Usage: screen -s <name> <mem> | screen -c <name> <mem> \"<instructions>\" "
             "| screen -r <name> | screen -ls")
    if not args:
        print(usage)
        return
    flag = args[0].lower()
    if flag == "-ls":
        print(sched.report())
    elif flag == "-r":
        if len(args) < 2:
            print("Usage: screen -r <process name>")
            return
        name = args[1]
        with sched.lock:
            q = sched.processes.get(name)
            if q is not None and q.violated:
                print("Process %s shut down due to memory access violation error that occurred "
                      "at %s. %s invalid." % (name, q.vtime, q.vaddr))
                return
        p = sched.find_live(name)
        if p is None:
            print("Process %s not found." % name)
            return
        process_screen(sched, p)
    elif flag in ("-s", "-c"):
        if len(args) < 3:
            print(usage)
            return
        name = args[1]
        mem = valid_mem(args[2])
        if mem is None:
            print("invalid memory allocation")
            return
        program = None
        if flag == "-c":
            q1, q2 = line.find('"'), line.rfind('"')
            if q1 < 0 or q2 <= q1:
                print("invalid command")
                return
            program = parse_user_program(line[q1 + 1:q2].replace('\\"', '"'))
            if program is None:
                print("invalid command")
                return
        with sched.lock:
            if name in sched.processes:
                print("Process %s already exists." % name)
                return
            sched.create(name, mem, program)
        print("Process %s created. Use 'screen -r %s' to view it." % (name, name))
    else:
        print("Unknown screen option '%s'." % args[0])


def cmd_report(sched):
    text = sched.report()
    print(text)
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), LOG_FILE)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("\nReport saved to %s" % path)
    except OSError as e:
        print("Could not write %s: %s" % (LOG_FILE, e))


def main():
    sched = None
    print_header()
    try:
        while True:
            try:
                line = input("root:\\> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            parts = line.split()
            cmd, args = parts[0].lower(), parts[1:]
            if cmd == "report" and args and args[0].lower() == "-util":
                cmd, args = "report-util", []
            if cmd == "exit":
                break
            if sched is None:
                if cmd == "initialize":
                    cfg, err = load_config()
                    if err:
                        print(err)
                        continue
                    sched = Scheduler(cfg)
                    threading.Thread(target=sched.run_clock, daemon=True).start()
                    print("Initialized: %d CPU(s), scheduler=%s, quantum-cycles=%d, "
                          "batch-process-freq=%d, min-ins=%d, max-ins=%d, delay-per-exec=%d, "
                          "memory=%d bytes, %d frames x %d bytes"
                          % (cfg.num_cpu, cfg.scheduler, cfg.quantum, cfg.batch_freq,
                             cfg.min_ins, cfg.max_ins, cfg.delay, cfg.max_mem,
                             sched.total_frames, cfg.frame_size))
                else:
                    print("Please run 'initialize' first.")
                continue
            if cmd == "initialize":
                print("Already initialized.")
            elif cmd == "screen":
                cmd_screen(sched, args, line)
            elif cmd == "screen-ls":
                print(sched.report())
            elif cmd in ("scheduler-start", "scheduler-test"):
                if sched.generating:
                    print("Scheduler is already generating processes.")
                else:
                    sched.generating = True
                    print("Process generation started.")
            elif cmd == "scheduler-stop":
                if not sched.generating:
                    print("Scheduler is not generating processes.")
                else:
                    sched.generating = False
                    with sched.lock:
                        sched.flush_store()
                    print("Process generation stopped.")
            elif cmd == "process-smi":
                print(sched.process_smi())
            elif cmd == "vmstat":
                print(sched.vmstat())
            elif cmd == "report-util":
                cmd_report(sched)
            else:
                print("Unknown command '%s'." % cmd)
    finally:
        if sched:
            sched.stop_flag = True
            with sched.lock:
                sched.flush_store()


if __name__ == "__main__":
    main()
