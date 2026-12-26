"""
آزمایش‌های بخش عملی گزارش.

اجرا:
    python run_experiments.py

خروجی:
  - آزمون درستی: مقایسه سه حل‌کننده با جستجوی کامل (brute force) روی گراف‌های کوچک تصادفی
  - آزمایش ۱: تعداد گره‌های درخت جستجو با و بدون شاخه زدن روی مؤلفه‌ها (مشابه جدول III مقاله)
  - آزمایش ۲: توزیع کار بین workerها با و بدون توازن بار (مشابه ستون No load balance جدول I)
"""

from __future__ import annotations

import itertools
import random
import time

from vertex_cover import (
    Graph,
    ParallelMVC,
    mvc_component_aware,
    mvc_plain,
)


# ---------------------------------------------------------------------------
# تولید گراف
# ---------------------------------------------------------------------------

def add_edge(g: Graph, u: int, v: int) -> None:
    if u == v:
        return
    g.setdefault(u, set()).add(v)
    g.setdefault(v, set()).add(u)


def random_graph(n: int, p: float, rng: random.Random) -> Graph:
    g: Graph = {}
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() < p:
                add_edge(g, u, v)
    return g


def hub_clusters(clusters: int, size: int, p_in: float, hubs: int, hub_deg: int,
                 rng: random.Random) -> Graph:
    """
    چند خوشه تصادفی که با چند رأس «هاب» پرمرتبه به هم وصل شده‌اند.
    وقتی الگوریتم هاب‌ها را (که بیشترین درجه را دارند) در پوشش قرار می‌دهد،
    گراف به چند مؤلفه مستقل می‌شکند؛ همان پدیده‌ای که مقاله از آن استفاده می‌کند.
    """
    g: Graph = {}
    n = clusters * size
    for c in range(clusters):
        base = c * size
        verts = list(range(base, base + size))
        for i in range(1, size):                    # یک مسیر برای همبند بودن خوشه
            add_edge(g, verts[i - 1], verts[i])
        for u, v in itertools.combinations(verts, 2):
            if rng.random() < p_in:
                add_edge(g, u, v)
    for h in range(hubs):
        hub = n + h
        for v in rng.sample(range(n), hub_deg):
            add_edge(g, hub, v)
    return g


def brute_force_mvc(g: Graph) -> int:
    verts = list(g)
    edges = [(u, v) for u in g for v in g[u] if u < v]
    for k in range(len(verts) + 1):
        for cover in itertools.combinations(verts, k):
            cs = set(cover)
            if all(u in cs or v in cs for u, v in edges):
                return k
    return len(verts)


# ---------------------------------------------------------------------------
# آزمون درستی
# ---------------------------------------------------------------------------

def correctness_test(trials: int = 150) -> None:
    rng = random.Random(7)
    print("=" * 70)
    print("آزمون درستی: مقایسه با جستجوی کامل روی", trials, "گراف کوچک تصادفی")
    for t in range(trials):
        if t % 2 == 0:
            g = random_graph(rng.randint(5, 16), rng.uniform(0.1, 0.5), rng)
        else:
            g = hub_clusters(rng.randint(2, 4), rng.randint(3, 5), 0.4, rng.randint(1, 2), 5, rng)
        if not g:
            continue
        expected = brute_force_mvc(g)
        a, _ = mvc_plain(g)
        b, _ = mvc_component_aware(g)
        c, _ = ParallelMVC(g, workers=4).solve()
        assert a == b == c == expected, (t, expected, a, b, c, g)
    print("نتیجه: همه", trials, "مورد درست بودند (هر سه حل‌کننده = جستجوی کامل)")


# ---------------------------------------------------------------------------
# آزمایش ۱: کاهش گره‌های درخت جستجو
# ---------------------------------------------------------------------------

def experiment_nodes() -> None:
    print("=" * 70)
    print("آزمایش ۱: تعداد گره‌های درخت جستجو (مشابه جدول III مقاله)")
    cases = [
        ("hub-3x25", hub_clusters(3, 25, 0.15, 2, 15, random.Random(1))),
        ("hub-4x25", hub_clusters(4, 25, 0.15, 3, 18, random.Random(2))),
        ("hub-4x30", hub_clusters(4, 30, 0.12, 3, 20, random.Random(5))),
        ("hub-5x25", hub_clusters(5, 25, 0.15, 3, 20, random.Random(3))),
        ("hub-6x25", hub_clusters(6, 25, 0.15, 4, 22, random.Random(4))),
        ("random-60-dense", random_graph(60, 0.12, random.Random(5))),
    ]
    header = f"{'graph':<17}{'|V|':>5}{'|E|':>6}{'MVC':>5}{'plain nodes':>13}{'comp nodes':>12}{'ratio':>8}{'plain s':>9}{'comp s':>8}"
    print(header)
    for name, g in cases:
        ne = sum(len(x) for x in g.values()) // 2
        t0 = time.perf_counter()
        a, na = mvc_plain(g)
        t1 = time.perf_counter()
        b, nb = mvc_component_aware(g)
        t2 = time.perf_counter()
        assert a == b
        print(f"{name:<17}{len(g):>5}{ne:>6}{a:>5}{na:>13,}{nb:>12,}{na / nb:>8.1f}"
              f"{t1 - t0:>9.2f}{t2 - t1:>8.2f}")


# ---------------------------------------------------------------------------
# آزمایش ۲: توازن بار
# ---------------------------------------------------------------------------

def experiment_load_balance(workers: int = 8, node_cost: float = 0.002) -> None:
    print("=" * 70)
    print(f"آزمایش ۲: توازن بار بین {workers} worker (هر worker = یک thread block)،"
          f" هزینه شبیه‌سازی‌شده هر گره = {node_cost * 1000:.0f} ms")
    g = hub_clusters(6, 25, 0.15, 4, 22, random.Random(4))
    seq, _ = mvc_component_aware(g)
    for label, thr in (("بدون توازن بار (همه فرزندان در پشته خصوصی)", 0),
                       ("با worklist مشترک + Component Branch Registry", 2 * workers)):
        solver = ParallelMVC(g, workers=workers, offload_threshold=thr, node_cost=node_cost)
        t0 = time.perf_counter()
        best, st = solver.solve()
        wall = time.perf_counter() - t0
        assert best == seq, (best, seq)
        w = st.nodes_per_worker
        total = sum(w)
        print(f"\n{label}:")
        print("  گره‌های هر worker :", w)
        print(f"  مجموع={total:,}  بیشینه={max(w):,}  "
              f"ضریب عدم توازن (بیشینه/میانگین)={max(w) / (total / len(w)):.2f}")
        print(f"  شاخه‌های روی مؤلفه={st.component_branches:,}  کارهای ارسالی به worklist={st.offloaded:,}")
        print(f"  زمان دیواری={wall:.2f}s  جواب={best}")


if __name__ == "__main__":
    correctness_test()
    experiment_nodes()
    experiment_load_balance()
