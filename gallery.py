"""Blind review of discovery samples. Excludes sealed splits and previous handpicked examples."""

import json
import random
import re
from collections import Counter
from pathlib import Path

from export import OUT, read
from prepare import D


def snippet(s):
    s = re.sub(r"\b[\w.+-]+@[\w.-]+", "[email]", s)
    return re.sub(r"(?:\(\d{3}\) ?|\b\d{3}[. -])\d{3}[-. ]\d{4}\b", "[phone]", s)


def samples():
    prior = set()
    for fn in ["contrast.jsonl", "inspection.jsonl"]:
        if (D / fn).exists():
            prior.update(x["id"] for x in read("../" + fn))
    inbox = {
        x["id"]: x for x in read("screen.jsonl") if x["split"] in ("train", "earlier")
    }
    refs = {
        x["id"]: x
        for sp in ("train", "earlier")
        for x in read(sp + "/references.jsonl")
    }
    audits = {
        x["id"]: x for sp in ("train", "earlier") for x in read(sp + "/audit.jsonl")
    }
    docs = {m["mid"]: m for m in read("memories.jsonl")}

    def make(a, control):
        i = a["id"]
        x = inbox[i]
        z = refs[i]
        # Sample random examples with the same retrospective retrieval so that controls
        # compare ranking rather than two different methods of selecting history.
        ids = a["ids"]["teacher"] or a["ids"]["history"]
        ms = []
        seen = set()
        for k in ids:
            m = docs[k]
            if m["text"][:60] in seen:
                continue
            ms.append(dict(m, text=snippet(m["text"])))
            seen.add(m["text"][:60])
            if len(ms) == 2:
                break
        return dict(
            id=i,
            category=z["category"],
            kind=("Random" if control else "Ranked"),
            title=x["subject"] or "(untitled)",
            subject=x["subject"] or "(untitled)",
            time=x["time"],
            employee=x["employee"],
            latency=x["latency"],
            request=snippet(x["request"]),
            thread=list(map(snippet, x["thread"])),
            reply=snippet(x["reply"]),
            action=" + ".join(z["actions"]) or "UNLABELED",
            flags=z["flags"],
            split=x["split"],
            memory=ms,
            source="Reply-aware" if a["ids"]["teacher"] else "Request only",
            bridge=a["bridge"],
            score=a["score"],
            cue=a["cue"],
        )

    def rank(a):
        return (
            a["score"]
            + 0.19
            * (a["cue"] in ("constraint", "ownership", "commitment", "availability"))
            + 0.1 * ("model_only" not in refs[a["id"]]["flags"])
            + 0.10 * ("action_disagreement" not in refs[a["id"]]["flags"])
            + 0.08 * ("category_disagreement" not in refs[a["id"]]["flags"])
        )

    rng = random.Random(20261218)
    eligible = [
        a
        for i, a in audits.items()
        if i not in prior and a["eligible"] and a["ids"]["history"]
    ]
    rng.shuffle(eligible)
    controls = []
    top = []
    used = set()
    employees = Counter()
    categories = Counter()

    def add(a, output):
        x = inbox[a["id"]]
        if x["request_id"] in used:
            return False
        used.add(x["request_id"])
        output.append(a)
        return True

    for a in eligible:
        if add(a, controls) and len(controls) == 20:
            break
    for a in sorted(eligible, key=rank, reverse=True):
        x = inbox[a["id"]]
        cat = refs[a["id"]]["category"]
        if not a["shortlist"] or employees[x["employee"]] >= 9 or categories[cat] >= 40:
            continue
        if add(a, top):
            employees[x["employee"]] += 1
            categories[cat] += 1
        if len(top) >= 80:
            break
    batch = [make(a, False) for a in top] + [make(a, True) for a in controls]
    rng.shuffle(batch)
    # A previous case must not expose another reviewed target.
    hidden = {inbox[x["id"]]["reply_id"] for x in batch}
    for x in batch:
        x["memory"] = [m for m in x["memory"] if m["mid"] not in hidden]
    return batch


from model import ACTIONS


def gallery():
    rows = samples()
    print(
        len(rows),
        Counter(x["kind"] for x in rows),
        Counter(x["category"] for x in rows),
    )
    (OUT / "review.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    template = Path("contrast.html.in").read_text()
    template = (
        template.replace("24 CASES", f"{len(rows)} CASES")
        .replace('max="24"', f'max="{len(rows)}"')
        .replace("of 24 assessed", "of " + str(len(rows)) + " assessed")
    )
    template = template.replace(
        'href="control.html">Original sample',
        'href="../history-review.html">Handpicked cases',
    ).replace(
        "These cases were chosen after reading the replies. The comparison is exploratory.",
        "Automated training sample with random controls. Labels are provisional. Record your predictions before revealing the outcome.",
    )
    template = template.replace("<option>Decision</option><option>Detail</option>", "")
    template = template.replace(
        "enron-history-review.json", "enron-automated-review.json"
    )
    template = (
        template[: template.index("All requests come")]
        + """Only earlier and training-period emails appear. Random controls are sampled from eligible pairs before ranking. Selection can use the actual reply, so these cases cannot measure retrieval performance. Some automated links, classifications and snippets may be wrong. Review the evidence before keeping an example.</p><p>"""
        + template[template.index("Times are UTC") :]
    )
    a = template.index("const k=x.reply.indexOf")
    b = template.index("if(n.before", a)
    template = (
        template[:a]
        + """const m=Math.floor(x.latency/60);
    html+='<h2>First matched reply</h2><small>'+Math.floor(m/60)+'h '+m%60+'m later</small><p style="margin-top:12px">'+esc(x.reply)+'</p>';
    """
        + template[b:]
    )
    a = template.index('<details id="rationale"')
    b = template.index("hypothesis</small>", a) + len("hypothesis</small>")
    template = (
        template[:a]
        + """<details id="rationale"><summary>Inspect provisional labels and retrieval</summary><p>'+esc(x.category)+' · '+esc(x.action)+'</p><p>'+esc(x.kind)+' sample · '+esc(x.source)+' retrieval · '+esc(x.cue)+'</p><p>Shared request terms — '+esc((x.bridge.request_terms||[]).join(', '))+'</p><p>Shared reply terms — '+esc((x.bridge.reply_terms||[]).join(', '))+'</p><small>'+esc(x.flags.join(' · '))+'</small></details><hr><small>Case '+x.id.slice(0,10)+' · '+x.split+'</small>"""
        + template[b:]
    )
    template = template.replace(
        "['Changed decision','Detail only','No change','Misleading','Unclear']",
        "['Changed decision','Detail only','No change','Misleading','Bad pair','Multiple requests','Unclear']",
    )
    template = (
        template.replace(
            '<button id="export">',
            '<button id="gold">Export verified labels ↓</button><button id="export">',
        )
        .replace(" progress()\n}", " if(s===2)referencePanel(x,n);progress()\n}")
        .replace(
            "update()\n</script>",
            "const actionCodes="
            + json.dumps(ACTIONS)
            + ";\n"
            + Path("reviewer.js").read_text()
            + "\nupdate()\n</script>",
        )
    )
    (OUT / "review.html").write_text(
        template.replace("__DATA__", json.dumps(rows).replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    gallery()
