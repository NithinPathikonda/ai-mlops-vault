"""A tiny vector database in pure Python: add, filter and search, plus a simple index.

The index is a small version of IVF (inverted file): group vectors around a few
centers, then search only the groups nearest to the query.
"""

import math
import random


def normalize(vector):
    """Scale to length 1, so that a dot product equals cosine similarity."""
    length = math.sqrt(sum(x * x for x in vector))
    if length == 0:
        raise ValueError("Cannot store or search a zero vector.")
    return [x / length for x in vector]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.items = {}  # id -> (unit vector, metadata)
        self.centers = []
        self.groups = []  # one list of ids per center

    def _prepare(self, vector):
        if len(vector) != self.dimensions:
            raise ValueError(f"Expected {self.dimensions} dimensions, got {len(vector)}.")
        return normalize(vector)

    def _nearest_centers(self, vector, count):
        order = sorted(range(len(self.centers)), key=lambda i: -dot(vector, self.centers[i]))
        return order[:count]

    def add(self, item_id, vector, metadata=None):
        """Insert or replace an item. Any existing index is dropped as out of date."""
        self.items[item_id] = (self._prepare(vector), metadata or {})
        self.centers, self.groups = [], []

    def build_index(self, n_groups, seed=0):
        """Pick random items as centers and assign every item to its nearest one."""
        ids = random.Random(seed).sample(list(self.items), n_groups)
        self.centers = [self.items[i][0] for i in ids]
        self.groups = [[] for _ in self.centers]
        for item_id, (vector, _) in self.items.items():
            self.groups[self._nearest_centers(vector, 1)[0]].append(item_id)

    def search(self, query, top_k=3, where=None, probe=None):
        """Return (matches, items compared).

        where: metadata that must match exactly, e.g. {"team": "hr"}.
        probe: how many index groups to search; None compares every item.
        """
        query = self._prepare(query)
        if probe is None:
            candidates = list(self.items)
        elif not self.centers:
            raise RuntimeError("Call build_index() before searching with probe.")
        else:
            candidates = [i for g in self._nearest_centers(query, probe) for i in self.groups[g]]
        if where:
            candidates = [
                i for i in candidates
                if all(self.items[i][1].get(key) == value for key, value in where.items())
            ]
        scored = [(dot(query, self.items[i][0]), i) for i in candidates]
        return sorted(scored, reverse=True)[:top_k], len(candidates)


def main():
    # Dimensions: [is about time off, is about security, is about deployment]
    store = VectorStore(3)
    store.add("vacation-policy", [0.9, 0.0, 0.1], {"team": "hr"})
    store.add("sick-leave", [0.8, 0.1, 0.0], {"team": "hr"})
    store.add("wifi-access", [0.0, 0.9, 0.1], {"team": "it"})
    store.add("release-guide", [0.1, 0.3, 0.9], {"team": "eng"})

    print("Search for 'time off':", store.search([1, 0, 0], top_k=2)[0])
    print("Same search, IT only: ", store.search([1, 0, 0], where={"team": "it"})[0])

    rng = random.Random(1)
    big = VectorStore(16)
    for i in range(5000):
        big.add(i, [rng.gauss(0, 1) for _ in range(16)])
    big.build_index(50)
    queries = [[rng.gauss(0, 1) for _ in range(16)] for _ in range(20)]
    exact = [{i for _, i in big.search(q, 10)[0]} for q in queries]

    print("\n5,000 random vectors in 50 groups, top 10, average of 20 queries:")
    for probe in (1, 5, 15, 50):
        found = compared = 0
        for query, truth in zip(queries, exact):
            matches, count = big.search(query, 10, probe=probe)
            found += len(truth & {i for _, i in matches})
            compared += count
        print(f"  probe {probe:>2}: compared {compared / 20:>5.0f} vectors, recall {found / 200:.0%}")


if __name__ == "__main__":
    main()
