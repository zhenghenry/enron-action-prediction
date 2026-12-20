"""Track selection before filtering and on the prompts used for optimization."""

from statistics import mean


def summarize_choices(choices, prefix):
    sizes = [len(c) for c in choices]
    if not sizes:
        return {}
    return {
        f"{prefix}/prompts": len(sizes),
        f"{prefix}/empty_count": sizes.count(0),
        f"{prefix}/empty_fraction": sizes.count(0) / len(sizes),
        f"{prefix}/mean_emails": mean(sizes),
        **{
            f"{prefix}/selected_{n}_fraction": sizes.count(n) / len(sizes)
            for n in (1, 2, 3)
        },
    }


def training_choices(selections, rows):
    stats = summarize_choices(
        (d[0] for d in selections["result"].values()), "generator/pool"
    )
    stats.update(
        summarize_choices(
            (r["context"] for r in rows if "teacher" in r), "generator/trained"
        )
    )
    stats.update(
        summarize_choices(
            (
                r["context"]
                for r in rows
                if r["status"] == "retain" and not r.get("replay_missing")
            ),
            "generator/retained",
        )
    )
    return stats
