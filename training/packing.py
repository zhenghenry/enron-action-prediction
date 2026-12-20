"""Bounded packs of complete replay trajectories. Keep KL probes separate."""


def packs(stream, budget, generator=False):
    pending = []
    size = 0
    for index, row in enumerate(stream):
        length = len(row[0]["tokens"]) - 1
        probe = generator or index % 32 == 0
        if pending and (size + length > budget or probe):
            yield False, pending
            pending = []
            size = 0
        if probe:
            yield True, [row]
        else:
            pending.append(row)
            size += length
    if pending:
        yield False, pending


def layout(rows):
    offsets = [0]
    slices = []
    for b, _, _ in rows:
        length = len(b["tokens"]) - 1
        n = len(b["old"])
        if not 0 < n <= length or len(b["routes"]) != length:
            raise ValueError("Invalid replay trajectory")
        offsets.append(offsets[-1] + length)
        slices.append(slice(offsets[-1] - n, offsets[-1]))
    return offsets, slices


def owns(index, rank, share):
    """Assign complete prompt groups to the helper at an even cadence."""
    if rank == "solo":
        return True
    if rank not in ("primary", "helper") or not 0 < share < 100:
        raise ValueError("Bad data parallel partition")
    helper = ((index + 1) * share) // 100 > (index * share) // 100
    return helper == (rank == "helper")
