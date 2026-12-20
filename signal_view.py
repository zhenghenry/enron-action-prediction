"""Render the paired pilot using the actual student inputs and judgments."""

import json
import sys
from pathlib import Path

from rewards import replay
from signal_pilot import load, modes, root

native = root.name == "native"
scores = {} if native else replay()
rows = load(root / "scored.jsonl")
assert len(rows) == 60
directory = root / "generator"
pilot = directory / "evaluated.jsonl"
selection = {}
if native:
    selection = {r["id"]: r for r in load(directory / "selection.jsonl")}
    modes = ["baseline", "generator", "history", "random"]
elif pilot.exists():
    selection = {r["id"]: r for r in load(directory / "selection.jsonl")}
    generated = load(pilot)
    assert len(generated) == len(selection) == 20
    assert {r["id"] for r in generated} == set(selection) == {r["id"] for r in rows}
    rows.extend(generated)
    scores.update({(r["id"], "generator"): r["reward"] for r in generated})
    modes = ["baseline", "generator", "history", "random"]
thinking = "--thinking" in sys.argv
context_judge = "--context-judge" in sys.argv or thinking
if context_judge:
    updated = load(
        (root / "thinking" if thinking else root) / "context-judgments.jsonl"
    )
    if native:
        assert len(updated) == 80 and len({(r["id"], r["mode"]) for r in updated}) == 80
        rows = load(root / "thinking/prefill.jsonl")
    original = {(r["id"], r["mode"]): r for r in rows}
    assert len(updated) == len(original)
    for row in updated:
        old = original[row["id"], row["mode"]]
        assert all(row[k] == old[k] for k in ("reply", "target", "logp"))
    excluded = {r["id"] for r in updated if r["reward"] is None}
    rows = updated
    scores = {(r["id"], r["mode"]): r["reward"] for r in rows}
cases = {}
for m in modes:
    inputs = {
        r["id"]: json.loads(r["messages"][1]["content"])
        for r in load((directory if m == "generator" else root) / f"{m}.jsonl")
    }
    for r in rows:
        if r["mode"] != m:
            continue
        k = r["id"]
        if (k, m) not in scores:
            continue
        p = inputs[k]
        history = p.pop("additional_history")
        case = cases.setdefault(
            k,
            {
                "id": k,
                "selection": selection.get(k),
                "excluded": context_judge and k in excluded,
                "prompt": p,
                "reply": r["reply"],
                "target": json.loads(r["target"])["actions"][0],
                "runs": {},
            },
        )
        case["runs"][m] = {
            "history": history,
            "usage": r.get("usage"),
            "actions": r["prediction"],
            "judge": r["judge"],
            "reward": scores[k, m],
            "mean": r["mean"],
            "action_lp": r["action_lp"],
        }
template = Path("comparison.html.in").read_text()
if selection:
    template = template.replace(
        "const names={", "const names={generator:'Frozen Qwen selector',"
    ).replace(
        "let a=add('article');",
        """if(mode.value==='generator'){
let s=c.selection;add('p','90-day pool and selection rounds   '+[s.pool_size,...s.rounds.map(x=>x.length)].join(' → '));
if(c.id.startsWith('2f67702')&&!c.runs.generator.usage)add('p','Review this match. The reply directs the sender to consult the East Desk. The prediction leaves who should consult them unclear.');}
let a=add('article');""",
    )
template = (
    template.replace("c.curated?'Shortlist':'Gallery extra'", "'Pilot'")
    .replace(
        "Frozen · Development sample · Reply-informed sampling",
        "20 cases · Judge and prefill comparison",
    )
    .replace(
        "let pair=add('section');",
        """if(c.excluded)add('p','Excluded from paired metrics because at least one judgment is unscorable.');let target=add('article');add('b','REFERENCE DECISION · PROVISIONAL',target);add('p',c.target.type+' · '+c.target.details,target);
let pair=add('section');""",
    )
    .replace(
        "action.details,card)}}",
        """action.details,card)}
if(run.usage)add('small',run.usage.completion_tokens+' output tokens including thinking'+(run.usage.budget_reached?' (limit reached)':''),card);add('hr','',card);if(run.reward){add('b','Student '+run.reward.student+' · Generator '+run.reward.generator.toFixed(3)+' · '+run.judge.decision,card);add('p','Prefill bonus '+run.reward.prefill_bonus.toFixed(3)+' · Cost '+run.reward.penalty.toFixed(3)+' ('+run.reward.selected_count+' emails)',card);}else add('b','Unscored',card);add('p',run.judge.reason,card);
add('small','Reference log probability '+run.mean.toFixed(3)+' nats/token · Δ '+(run.mean-c.runs.baseline.mean).toFixed(3)+' · Action type Δ '+(run.action_lp-c.runs.baseline.action_lp).toFixed(3)+' nats',card)}""",
    )
)
if native:
    template = template.replace(
        "if(!rows.length)return;",
        """const paired=cases.filter(c=>!c.excluded);
const count=m=>paired.filter(c=>c.runs[m].reward.student).length;
$('#summary').textContent='Judge matches · Thread only '+count('baseline')+'/'+paired.length+' · '+names[mode.value]+' '+count(mode.value)+'/'+paired.length+' · '+(cases.length-paired.length)+' excluded from paired scores';
if(!rows.length)return;""",
    )
if context_judge:
    template = template.replace(
        "20 cases · Judge and prefill comparison",
        f"{len(cases)} cases · Judge sees predictor context"
        + (" · Thinking on" if thinking else ""),
    )
(
    root
    / (
        "thinking.html"
        if thinking
        else "context-judge.html"
        if context_judge
        else "signals.html"
    )
).write_text(
    template.replace(
        "__CASES__", json.dumps(list(cases.values())).replace("<", r"\u003c")
    )
)
