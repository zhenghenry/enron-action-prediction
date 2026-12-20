"""Purposeful training examples, selected for inspection. No model calls."""

import json
import re
from pathlib import Path

from pairs import clean
from prepare import D, connect
from sample import candidates

# Stable prefixes of SHA256 example IDs, verified unique on build.
# title, action/evidence pairs, interpretation, candidate prior message IDs
CASES = {
    "Task assignment": {
        "1a0a7f949f": (
            "Extend an existing deal",
            [("REPORT_COMPLETION", "done.")],
            "The author reports completion. Earlier mail shows how this employee handled the same deal in February. It cannot prove that the March extension was executed.",
            ["133710b99041", "c22d2610c03b"],
        ),
        "1940b740fe": (
            "Send a nondisclosure agreement",
            [("REQUEST_CLARIFICATION", "Do you want a bilateral or one-way")],
            "The recipient asks about the terms before sending anything. Contact details are omitted.",
            [],
        ),
        "5dd5a748be": (
            "Take on a review",
            [("COMMIT", "i'd be delighted!")],
            "Agreeing to review something is a commitment. There is no evidence of completion yet.",
            [],
        ),
        "219c7142ce": (
            "Enter a demand charge",
            [("REPORT_COMPLETION", "Done.")],
            "The one-word reply needs the request to establish what the person says they did.",
            [],
        ),
    },
    "Scheduling": {
        "fbe7148caf": (
            "Find a time for a conference call",
            [
                ("DECLINE", "Don't work."),
                ("PROPOSE_ALTERNATIVE", "I can do 1:45 California time"),
            ],
            "The proposed time is declined. Several alternatives are offered in the same response.",
            [],
        ),
        "1ef6e03b0c": (
            "Move a speaking engagement",
            [("ACCEPT", "Yes. No problem.")],
            "The earlier invitation suggests interest in attending. It does not establish availability on the new date.",
            ["98ba780fa690"],
        ),
        "01c1eaf756": (
            "Offer times for a call",
            [
                (
                    "PROPOSE_ALTERNATIVE",
                    "Anytime this afternoon or tomorrow (before noon) is fine.",
                )
            ],
            "The reply offers a time window. Consider a separate OFFER_AVAILABILITY label because no time had been proposed.",
            [],
        ),
        "eb77ce499a": (
            "Confirm a one-hour meeting",
            [("ACCEPT", "That is fine.")],
            "The requested decision concerns attendance at a particular time.",
            [],
        ),
    },
    "Information request": {
        "01394cd692": (
            "Identify a contact for a system",
            [("COMMIT", "We will get back with you on this shortly.")],
            "The recipient promises to follow up without naming a contact.",
            [],
        ),
        "1e672bc4c1": (
            "Check PDF compatibility",
            [("ANSWER", "Yes.")],
            "The question concerns capability. The same word can indicate acceptance or approval in other requests.",
            [],
        ),
        "2a5eaef56c": (
            "Identify outstanding contract terms",
            [("ANSWER", "Federal jurisdiction and limit of liability verbage.")],
            "The earlier conversation gives context for the outstanding work. The new request for a document in the reply is a separate follow-up.",
            [],
        ),
        "42e47e624c": (
            "Check the trading currency",
            [("ANSWER", "USD/MMBtu")],
            "The answer distinguishes what is possible from what applies in this case.",
            [],
        ),
    },
    "Approval": {
        "2bcd1e19b2": (
            "Authorize conference attendance",
            [("APPROVE", "No problem.")],
            "Permission is the decision here. A 72-hour cutoff would have missed this reply.",
            [],
        ),
        "8bfea7bab9": (
            "Authorize a revised change order",
            [
                (
                    "REQUEST_CLARIFICATION",
                    "What are we gaining or losing by putting a drop dead date of March 2004?",
                )
            ],
            "The reply raises contract questions and gives no explicit approval. The earlier note describes a draft, not the final terms.",
            ["40eb6058714c"],
        ),
        "be4dad9d4d": (
            "Clear an article for publication",
            [("APPROVE", "Looks fine.")],
            "Borderline. The writer leaves room for small changes. Check whether provisional approval needs its own detail.",
            [],
        ),
        "ecd0559a8e": (
            "Approve a team reorganization",
            [("APPROVE", "feel free to go ahead with this.")],
            "The writer explicitly allows the proposed split to proceed.",
            [],
        ),
    },
    "Excluded": {
        "23a4dc7bd7": (
            "Approve and schedule a deal",
            [],
            "Two operations are bundled. A generic completion reply does not separate them.",
            [],
        ),
        "017638c38a": (
            "Approval update",
            [],
            "The subject mentions approvals, but the sender reports a status and asks for nothing.",
            [],
        ),
        "0e608b5572": (
            "Unspecified option",
            [],
            "The available thread does not explain option 2. A confident reply cannot repair missing input context.",
            [],
        ),
        "650c61d676": (
            "Two trading questions",
            [],
            "The sender asks whether someone trades a product and why it is unavailable online.",
            [],
        ),
    },
}


DETAILS = {
    "1a0a7f949f": {"deal": "604056"},
    "1940b740fe": {"fields": ["agreement type", "nature of discussions"]},
    "5dd5a748be": {"task": "review"},
    "219c7142ce": {"deal": "384258", "task": "enter demand charge"},
    "fbe7148caf": {
        "alternatives_local": [
            "1:45 PM",
            "after 3:15 PM",
            "12:15 PM",
            "before 11:30 AM",
        ],
        "zone": "California",
    },
    "1ef6e03b0c": {"date": "May 23"},
    "01c1eaf756": {"availability": ["this afternoon", "tomorrow before noon"]},
    "eb77ce499a": {"date": "July 10", "time": "1:00 to 2:00"},
    "01394cd692": {"follow_up": "shortly"},
    "1e672bc4c1": {"can_receive_pdf": True},
    "2a5eaef56c": {"terms": ["federal jurisdiction", "limit of liability"]},
    "42e47e624c": {"unit": "USD/MMBtu"},
    "2bcd1e19b2": {"permission": "attend conference"},
    "8bfea7bab9": {"issue": "March 2004 deadline"},
    "be4dad9d4d": {"caveat": "possible Monday edits"},
    "ecd0559a8e": {"permission": "proceed with proposed split"},
}


def display(text):
    text = re.split(
        r"(?im)^\s*(?:Enron North America Corp\.?|Senior Administrative Assistant|[A-Z][a-z]+ [A-Z][a-z]+@ENRON)\s*$",
        text,
    )[0]
    text = re.sub(r"\S+@\S+", "[email]", text)
    text = re.sub(r"\b\d{3}[. -]\d{3}[. -]\d{4}\b", "[phone]", text)
    return " ".join(text.split())


def build():
    selected = {k for group in CASES.values() for k in group}
    rows = {}
    for x in candidates():
        k = x["id"][:10]
        if k in selected:
            assert k not in rows
            rows[k] = x
    assert rows.keys() == selected
    db = connect()
    db.execute("""create table meta as select p.*,h.memory_ids from 'data/pairs.parquet' p
    join 'data/history.parquet' h using(example_id) where split='train' and tier=1""")
    prior = {
        k: (s, t, display(clean(body)[0]))
        for k, s, t, body in db.execute("""select mid,subject,date,body from 'data/messages.parquet'
      where left(mid,12) in ('133710b99041','c22d2610c03b','98ba780fa690','40eb6058714c')""").fetchall()
    }
    out = []
    for cat, group in CASES.items():
        for key, (title, actions, note, refs) in group.items():
            x = rows[key]
            rid, aid, t, mem = db.execute(
                "select request_id,reply_id,cutoff,memory_ids from meta where example_id=?",
                [x["id"]],
            ).fetchone()
            history = []
            for prefix in refs:
                (mid,) = [k for k in mem if k.startswith(prefix)]
                s, mt, m = prior[mid]
                assert mt < t and (t - mt).days <= 90
                history.append(dict(mid=mid, subject=s, date=mt.isoformat(), text=m))
            req = display(x["request"])
            if key == "1940b740fe":
                req = req.split("5718")[0] + " [contact details omitted]"
            if key == "ecd0559a8e":
                req = re.sub(
                    "Frank would primarily.*?Please let",
                    "[two proposed rosters omitted] Please let",
                    req,
                )
            ans = display(x["reply"])
            # Remove residual quoted sender headers and signature tails for this inspection copy.
            for sep in [
                " Daniel Diamond",
                " Richard Sage",
                " Shirley Crenshaw",
                " Joseph Alamo",
                " Vasant Shanbhogue",
                " Sara Shackleton",
                ' "Louis Fernandez',
                " Lester Rawson",
                " Stinson Gibner",
                " Stephanie Panus",
                " Regards, Jon",
                " Rae Meadows",
            ]:
                ans = ans.split(sep)[0]
            assert all(quote in ans for _, quote in actions), (key, ans)
            out.append(
                dict(
                    id=x["id"],
                    split="train",
                    tier=1,
                    employee=x["user"],
                    request_id=rid,
                    reply_id=aid,
                    category=cat,
                    title=title,
                    subject=x["subject"],
                    cutoff=t.isoformat(),
                    request=req,
                    prior_thread=[display(s) for s in x["history"]],
                    memory_count=len(mem),
                    earlier_mail=history,
                    reply=ans,
                    latency_seconds=x["lag"],
                    actions=[dict(type=a, evidence=b) for a, b in actions],
                    details=DETAILS.get(key, {}),
                    note=note,
                    source="assistant inspection",
                    verified=False,
                )
            )
    (D / "inspection.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out)
    )
    html = (
        Path("review.html.in")
        .read_text()
        .replace("__DATA__", json.dumps(out).replace("<", "\\u003c"))
    )
    (D / "control.html").write_text(html)
    print("Inspection cases", len(out))


if __name__ == "__main__":
    build()
