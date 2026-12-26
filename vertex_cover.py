"""
پیاده‌سازی آموزشی ایده‌های مقاله:
  Faster Vertex Cover Algorithms on GPUs with Component-Aware Parallel Branching
  (Amro, Fakhri, Mouawad, El Hajj - arXiv:2512.18334)

این فایل سه حل‌کننده دارد:
  1) mvc_plain            : الگوریتم ۱ مقاله (branch-and-reduce بدون آگاهی از مؤلفه‌ها)
  2) mvc_component_aware  : الگوریتم ۲ مقاله (شاخه زدن روی مؤلفه‌ها، ترتیبی)
  3) ParallelMVC          : شبیه‌سازی موازی با worklist مشترک + Component Branch Registry
                            و سپردن پس‌پردازش به «آخرین زیرشاخه» (بخش III-C مقاله)

نکته: این کد روی CPU و با نخ‌های Python اجرا می‌شود. هدف، نشان دادن درستی سازوکار
و کاهش تعداد گره‌های درخت جستجوست، نه سرعت واقعی GPU (به دلیل GIL، نخ‌های Python
تسریع واقعی نمی‌دهند). هر نخ نقش یک thread block در GPU را بازی می‌کند.

فقط از کتابخانه استاندارد Python استفاده شده است.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

Graph = dict[int, set[int]]  # لیست مجاورت: رأس -> مجموعه همسایه‌ها (فقط رأس‌های با درجه > 0)


# ---------------------------------------------------------------------------
# ابزارهای گراف
# ---------------------------------------------------------------------------

def copy_graph(g: Graph) -> Graph:
    return {v: set(n) for v, n in g.items()}


def num_edges(g: Graph) -> int:
    return sum(len(n) for n in g.values()) // 2


def remove_vertex(g: Graph, v: int) -> None:
    """رأس v را به پوشش اضافه می‌کند: v و یال‌هایش حذف می‌شوند و رأس‌های ایزوله پاک می‌شوند."""
    for u in g.pop(v, ()):
        nbrs = g[u]
        nbrs.discard(v)
        if not nbrs:
            del g[u]


def find_components(g: Graph) -> list[Graph]:
    """پیدا کردن مؤلفه‌های همبند با BFS (معادل بخش III-B مقاله)."""
    seen: set[int] = set()
    comps: list[Graph] = []
    for s in g:
        if s in seen:
            continue
        seen.add(s)
        q = deque([s])
        verts = [s]
        while q:
            x = q.popleft()
            for y in g[x]:
                if y not in seen:
                    seen.add(y)
                    verts.append(y)
                    q.append(y)
        comps.append({v: set(g[v]) for v in verts})
    return comps


def reduce_graph(g: Graph, s: int, best: int) -> int:
    """
    قواعد کاهش بخش II-B مقاله را تا جایی که ممکن است اعمال می‌کند (g درجا تغییر می‌کند).
      - degree-one      : همسایه رأس درجه ۱ وارد پوشش می‌شود
      - degree-two triangle : اگر رأس درجه ۲ در مثلث باشد، دو همسایه‌اش وارد پوشش می‌شوند
      - high-degree     : اگر d(v) > best - s - 1 باشد، v باید در پوشش باشد
    خروجی: اندازه جدید پوشش جزئی (s).
    """
    changed = True
    while changed and g:
        changed = False
        for v in list(g.keys()):
            if v not in g:
                continue
            d = len(g[v])
            if d == 1:
                (u,) = g[v]
                remove_vertex(g, u)
                s += 1
                changed = True
            elif d == 2:
                a, b = g[v]
                if b in g.get(a, ()):
                    remove_vertex(g, a)
                    remove_vertex(g, b)
                    s += 2
                    changed = True
            elif d > best - s - 1 >= 0:
                remove_vertex(g, v)
                s += 1
                changed = True
    return s


def should_stop(g: Graph, s: int, best: int) -> bool:
    """شرط توقف خط ۳ الگوریتم ۱: |S| >= best  یا  |E| > (best-|S|-1)^2"""
    if s >= best:
        return True
    k = best - s - 1
    return num_edges(g) > k * k


def max_degree_vertex(g: Graph) -> int:
    return max(g, key=lambda v: len(g[v]))


def greedy_upper_bound(g: Graph) -> int:
    """کران بالای اولیه با الگوریتم حریصانه (مثل مقاله، best اولیه از یک روش تقریبی می‌آید)."""
    h = copy_graph(g)
    c = 0
    while h:
        remove_vertex(h, max_degree_vertex(h))
        c += 1
    return c


def special_component_size(comp: Graph) -> int | None:
    """
    قواعد کاهش مخصوص مؤلفه‌ها (بخش III-D مقاله):
      - کلیک n رأسی     -> n - 1
      - دور بی‌وتر n رأسی -> ceil(n/2)
    اگر مؤلفه هیچ‌کدام نبود None برمی‌گرداند.
    """
    n = len(comp)
    if all(len(nb) == n - 1 for nb in comp.values()):
        return n - 1
    if all(len(nb) == 2 for nb in comp.values()):
        return (n + 1) // 2
    return None


# ---------------------------------------------------------------------------
# ۱) الگوریتم ۱: بدون آگاهی از مؤلفه
# ---------------------------------------------------------------------------

def mvc_plain(graph: Graph) -> tuple[int, int]:
    """اندازه پوشش رأسی کمینه و تعداد گره‌های بازدیدشده درخت جستجو را برمی‌گرداند."""
    best = [greedy_upper_bound(graph) + 1]
    nodes = [0]

    def rec(g: Graph, s: int) -> None:
        nodes[0] += 1
        s = reduce_graph(g, s, best[0])
        if should_stop(g, s, best[0]):
            return
        if not g:
            best[0] = s
            return
        v = max_degree_vertex(g)
        g1 = copy_graph(g)
        remove_vertex(g1, v)
        rec(g1, s + 1)
        nbrs = list(g[v])
        for u in nbrs:
            remove_vertex(g, u)
        rec(g, s + len(nbrs))

    rec(copy_graph(graph), 0)
    return best[0], nodes[0]


# ---------------------------------------------------------------------------
# ۲) الگوریتم ۲: آگاه از مؤلفه (ترتیبی)
# ---------------------------------------------------------------------------

def mvc_component_aware(graph: Graph, use_special_rules: bool = True) -> tuple[int, int]:
    nodes = [0]

    def rec(g: Graph, s: int, best: list[int]) -> None:
        nodes[0] += 1
        s = reduce_graph(g, s, best[0])
        if should_stop(g, s, best[0]):
            return
        if not g:
            best[0] = s
            return
        comps = find_components(g)
        if len(comps) == 1:
            v = max_degree_vertex(g)
            g1 = copy_graph(g)
            remove_vertex(g1, v)
            rec(g1, s + 1, best)
            nbrs = list(g[v])
            for u in nbrs:
                remove_vertex(g, u)
            rec(g, s + len(nbrs), best)
            return
        # شاخه زدن روی مؤلفه‌ها (خطوط ۱۵ تا ۲۰ الگوریتم ۲) -> بازگشت غیر دُمی
        total = s
        for comp in comps:
            special = special_component_size(comp) if use_special_rules else None
            if special is not None:
                total += special
                continue
            best_i = [min(best[0] - total, len(comp) - 1)]
            rec(comp, 0, best_i)
            total += best_i[0]               # پس‌پردازش بعد از بازگشت (خط ۱۹)
        best[0] = min(best[0], total)         # پس‌پردازش نهایی (خط ۲۰)

    best = [greedy_upper_bound(graph) + 1]
    rec(copy_graph(graph), 0, best)
    return best[0], nodes[0]


# ---------------------------------------------------------------------------
# ۳) نسخه موازی: worklist مشترک + Component Branch Registry
# ---------------------------------------------------------------------------

@dataclass
class ChildEntry:
    """ورودی رجیستری برای یک مؤلفه (فرزند شاخه روی مؤلفه‌ها)."""
    best: int
    live_nodes: int
    parent_idx: int | None  # None یعنی ریشه کل مسئله


@dataclass
class ParentEntry:
    """ورودی رجیستری برای گره‌ای که روی مؤلفه‌ها شاخه زده است."""
    sum: int
    live_comps: int
    ancestor_idx: int  # ورودی فرزندیِ مؤلفه‌ای که خود این گره داخل آن است


@dataclass
class Stats:
    nodes_per_worker: list[int] = field(default_factory=list)
    component_branches: int = 0
    offloaded: int = 0


class ParallelMVC:
    """
    هر کار (task) یک گره درخت جستجوست: (گراف، اندازه پوشش جزئی، اندیس ورودی مؤلفه).
    هر worker یک پشته خصوصی دارد و اگر worklist مشترک کم‌کار باشد، فرزندان را به آن
    می‌فرستد (توازن بار مشابه Yamout et al.). چون پس‌پردازش شاخه‌های مؤلفه‌ای به
    «آخرین زیرشاخه» سپرده می‌شود، هر فرزندی می‌تواند به هر worker دیگری برود.
    قفل سراسری در اینجا نقش عملیات اتمی GPU را بازی می‌کند.
    """

    def __init__(self, graph: Graph, workers: int = 4, offload_threshold: int = 8,
                 use_special_rules: bool = True, node_cost: float = 0.0):
        # node_cost: زمان شبیه‌سازی‌شده کار هر گره (ثانیه). time.sleep قفل GIL را آزاد می‌کند،
        # پس workerها واقعاً هم‌زمان «کار» می‌کنند؛ مثل thread blockهای مستقل روی GPU.
        self.node_cost = node_cost
        self.graph = graph
        self.workers = workers
        self.offload_threshold = offload_threshold
        self.use_special_rules = use_special_rules
        self.lock = threading.Lock()
        self.cv = threading.Condition(self.lock)
        self.worklist: deque = deque()
        self.registry: list[ChildEntry | ParentEntry] = []
        self.done = False
        self.stats = Stats(nodes_per_worker=[0] * workers)

    # ---- عملیات رجیستری (همه زیر قفل؛ معادل atomic در GPU) ----

    def _new_entry(self, e) -> int:
        self.registry.append(e)
        return len(self.registry) - 1

    def _node_finished(self, idx: int) -> None:
        """یک گره از مؤلفه idx تمام شد: LiveNodes کم می‌شود؛ اگر صفر شد، این آخرین زیرشاخه است."""
        while True:
            child = self.registry[idx]
            child.live_nodes -= 1
            if child.live_nodes > 0:
                return
            if child.parent_idx is None:          # ریشه کل مسئله تمام شد
                self.done = True
                self.cv.notify_all()
                return
            parent = self.registry[child.parent_idx]
            parent.sum += child.best              # خط ۱۹ الگوریتم ۲، توسط آخرین زیرشاخه
            parent.live_comps -= 1
            if parent.live_comps > 0:
                return
            idx = self._parent_complete(child.parent_idx)

    def _parent_complete(self, pidx: int) -> int:
        """همه مؤلفه‌های والد حل شدند: خط ۲۰ الگوریتم ۲ و انتشار به سمت بالا."""
        parent = self.registry[pidx]
        anc = self.registry[parent.ancestor_idx]
        anc.best = min(anc.best, parent.sum)
        return parent.ancestor_idx                # حالا خود گره والد هم تمام‌شده حساب می‌شود

    # ---- زمان‌بندی ----

    def _push(self, private: list, task) -> None:
        with self.lock:
            if len(self.worklist) < self.offload_threshold:
                self.worklist.append(task)
                self.stats.offloaded += 1
                self.cv.notify()
                return
        private.append(task)

    def _get(self, private: list):
        if private:
            return private.pop()
        with self.cv:
            while not self.worklist and not self.done:
                self.cv.wait(timeout=0.05)
            if self.done:
                return None
            return self.worklist.popleft()

    # ---- پردازش یک گره ----

    def _process(self, wid: int, task, private: list) -> None:
        g, s, idx = task
        self.stats.nodes_per_worker[wid] += 1
        if self.node_cost:
            time.sleep(self.node_cost)
        with self.lock:
            bound = self.registry[idx].best
        s = reduce_graph(g, s, bound)
        if should_stop(g, s, bound):
            with self.lock:
                self._node_finished(idx)
            return
        if not g:
            with self.lock:
                e = self.registry[idx]
                e.best = min(e.best, s)
                self._node_finished(idx)
            return

        comps = find_components(g)
        if len(comps) == 1:
            v = max_degree_vertex(g)
            g1 = copy_graph(g)
            remove_vertex(g1, v)
            nbrs = list(g[v])
            for u in nbrs:
                remove_vertex(g, u)
            with self.lock:
                self.registry[idx].live_nodes += 1   # یک گره -> دو فرزند (خالص +۱)
            self._push(private, (g, s + len(nbrs), idx))
            self._push(private, (g1, s + 1, idx))
            return

        # شاخه زدن روی مؤلفه‌ها: ثبت در رجیستری
        with self.lock:
            self.stats.component_branches += 1
            # خود گره والد هم در LiveComps شمرده می‌شود تا قبل از پیدا شدن همه
            # مؤلفه‌ها، شمارنده صفر نشود (پاراگراف آخر بخش III-C)
            pidx = self._new_entry(ParentEntry(sum=s, live_comps=1, ancestor_idx=idx))
            bound = self.registry[idx].best
        for comp in comps:                         # ارسال حریصانه هر مؤلفه
            special = special_component_size(comp) if self.use_special_rules else None
            with self.lock:
                if special is not None:
                    self.registry[pidx].sum += special
                    continue
                self.registry[pidx].live_comps += 1
                cidx = self._new_entry(ChildEntry(
                    best=min(bound - s, len(comp) - 1), live_nodes=1, parent_idx=pidx))
            self._push(private, (comp, 0, cidx))
        with self.lock:                            # والد جستجوی مؤلفه‌ها را تمام کرد
            parent = self.registry[pidx]
            parent.live_comps -= 1
            if parent.live_comps == 0:
                self._node_finished(self._parent_complete(pidx))

    def _worker(self, wid: int) -> None:
        private: list = []
        while True:
            task = self._get(private)
            if task is None:
                return
            self._process(wid, task, private)

    def solve(self) -> tuple[int, Stats]:
        root = self._new_entry(ChildEntry(
            best=greedy_upper_bound(self.graph) + 1, live_nodes=1, parent_idx=None))
        self.worklist.append((copy_graph(self.graph), 0, root))
        threads = [threading.Thread(target=self._worker, args=(i,)) for i in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return self.registry[root].best, self.stats
