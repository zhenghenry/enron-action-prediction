"""Evidence-backed screening rules. All labels are weak until human review."""

import re

from model import ACTIONS
from screening import ASK

MEET = r"\b(meet(?:ing)?|conference call|join us|attend|schedule (?:a|the|our)|reschedul\w*|lunch|dinner|come over|are you free|are you available|availability|time works|what time|calendar|breakfast|drinks|set up a call|pick a time|can you make it)\b"
AUTH = r"\b(approv(?:e|al)|authoriz\w*|permission|consent|sign off|is (?:that|this|it) (?:ok|okay|acceptable)|ok with you|okay with you|may [iw]|should (?:i|we|this)|can (?:i|we) (?:go|proceed|send|use|extend))\b"
TASK = r"\b(?:please|pls|kindly|could you|can you|would you|will you|need you to|need to|want you to|do you mind|would you mind|asked if you could|help me)\b.{0,28}?\b(?:send|check|forward|enter|update|modify|change|revise|take a look|extend|create|review|prepare|draft|call|contact|fax|provide|add|issue|execute|sign|make|correct|look (?:at|into)|help|fix|schedule|put|arrange|write|give|cancel|release|pay|process|pull|remove|copy|complete|set up|return|handle|adjust|fill|reconcile|confirm|distribute|get|doing|approve)\b"
INFO = r"\b(?:who|when|what|where|why|how|any idea|need (?:the|a list of)|can you tell|do (?:you|we) (?:have|know)|did (?:you|we)|have (?:you|we)|please advise|let me know|could you tell|status of|give me some background|is (?:this|the|it)|would you rather)\b"


def has(p, t):
    return bool(re.search(p, t, re.I))


def sentences(s):
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", s)


def request(x):
    """Only uses fields known at arrival. Excerpt copied verbatim."""
    s = x["request"]
    options = [p for p in sentences(s) if ASK.search(p)]
    options = [
        p
        for p in options
        if not has(
            r"if you have any questions|if you need anything|if you have questions", p
        )
    ] or options
    direct = [
        p
        for p in options
        if "?" in p
        or has(TASK + "|" + AUTH, p)
        or has("let me know when|please advise|i need|when you are available", p)
    ]
    q = max(
        direct or options or [s],
        key=lambda p: (
            bool(
                has(
                    r"please|could you|can you|would you|let me know|i need|need your",
                    p,
                )
                or "?" in p
            ),
            bool(has(TASK + "|" + AUTH, p)),
            "?" in p,
            len(p),
        ),
    )
    if len(q) < 28 and len(s) > len(q):
        q = s
    if has(MEET, s) and has(
        r"available|availability|free|attend|time|schedule|meet|lunch|dinner|join|calendar|come|make it|conference call",
        q,
    ):
        category = "Scheduling"
    elif has(r"which (?:price|number|date|rate|meter)|what (?:is|are) the", q):
        category = "Information request"
    elif (
        has(AUTH, s)
        and has(
            r"should|approval|authorize|permission|approve|proceed|do you want this|can we still|is it ok",
            s,
        )
        and not has("already approved|did you approve", s)
    ):
        category = "Approval"
    elif has(AUTH, q) and not has("already approved|did you approve", q):
        category = "Approval"
    elif has(
        r"who (?:will|is)|give me (?:some|a little) background|would you (?:like|rather)|is (?:this|the) .{0,30}ready|what (?:is|was)|do you know|do we have|where (?:is|are)",
        q,
    ):
        category = "Information request"
    elif (
        has(TASK, q)
        or has(TASK, s)
        or has(
            "drafted|need.*(?:reviewed|signed|changed)|to be confirmed|need to get the final copy",
            s,
        )
    ):
        category = "Task assignment"
    elif has(INFO, s) or "?" in s:
        category = "Information request"
    else:
        category = "Uncertain"
    multi = len(direct) > 1 or bool(
        has(
            r"\band (?:please |also )?(?:send|approve|schedule|autoschedule|sign|call|review|provide|confirm|advise|forward|fax|explain)\b",
            q,
        )
    )
    return category, q, multi


RULES = [
    (
        "REQUEST_CLARIFICATION",
        r"\b(?:do you want|what (?:is|are|kind|type|time|about|do you)|can you (?:tell|send|clarify|give)|could you|please (?:clarify|let me know|provide)|i need to know|which (?:one|of|deal)|do you have|who (?:is|will)|when (?:is|do you)|are you (?:asking|referring)|why (?:are|do)|how (?:do|does|can))\b[^?]{0,150}\?|i need to know the nature",
    ),
    (
        "CONSULT",
        r"i (?:just )?(?:spoke|talked) (?:with|to)|i am sending (?:her|him|them) a copy|i(?:'ll| will) (?:check|discuss) (?:this )?with",
    ),
    (
        "UPDATE_RECORD",
        r"(?:added|put|entered).{0,45}(?:comments section|in the comments|into the system)",
    ),
    (
        "CHALLENGE",
        r"could not find this deal|don.t agree with|i dispute|i disagree|i think (?:this|that) is (?:incorrect|wrong)",
    ),
    (
        "DELEGATE",
        r"\b(?:i (?:am asking|have asked|asked)|i.ll (?:ask|have)|will (?:ask|have) [A-Z]|will (?:handle|take care of)|i (?:have )?forwarded (?:it|this) to|sent (?:it|this) (?:over )?to)\b",
    ),
    (
        "REDIRECT",
        r"\b(?:(?:please |should |need to |you can )(?:contact|talk (?:to|with)|check with|call|speak (?:to|with))|see deals?|rerun (?:the|this)|i would mention|try calling|best person|is (?:handling|responsible for)|point (?:person|of contact)|ask [a-z]+ to|is already in|refer (?:this|you) to)\b",
    ),
    (
        "DEFER",
        r"\b(?:waiting (?:on|for|to)|get back (?:to|with)|hold (?:off|on)|pending|until (?:we|i)|postpone|not yet|let you know (?:tomorrow|next|when|as soon)|get this done tomorrow|in the meantime|before we (?:can|do))\b",
    ),
    (
        "REJECT",
        r"\b(?:i (?:do not|don't) (?:think we|suggest|agree|recommend|want)|cannot approve|can.t approve|not approved|do not (?:send|use|approve|change)|should (?:not|be kept)|not acceptable|disagree|not authorized|no deemed|not going to)\b",
    ),
    (
        "PROPOSE_ALTERNATIVE",
        r"\b(?:instead|how about|what about|as an alternative|i (?:can|could) do (?:[0-9]|mon|tue|wed|thu|fri|sat|sun)|(?:tomorrow|afternoon|morning) (?:is |would be )?(?:fine|good|work)|why don.t we|we can use|anytime|either (?:day|time)|reschedule|will work for me)\b",
    ),
    (
        "REPORT_COMPLETION",
        r"\b(?:done|all set|i (?:have )?(?:added|created|changed|entered|modified|updated|corrected|extended|mailed|sent|completed|fixed)|i.ve (?:added|created|changed|entered|sent|updated|corrected)|has been (?:changed|entered|fixed|completed))\b",
    ),
    (
        "COMMIT",
        r"\b(?:i|we)(?:.ll| (?:will|shall)) (?:be |try to )?(?:send|check|take|discuss|follow|work|call|do|bring|talk|prepare|look|change|forward|complete|review|find|make|contact|put|handle|provide|set|try|ask)\b|i.d be delighted",
    ),
    (
        "ACKNOWLEDGE",
        r"^(?:thanks|thank you|received|got it|noted|great|perfect|ok|okay)[.! ,]*$",
    ),
]


def proposed(x, model):
    cat, q, multi = request(x)
    reply = x["reply"]
    b = reply[:550]
    acts = []
    if cat == "Scheduling" and has(
        r"can.t|cannot|unable|won.t|not (?:good|available)|don.t work|conflict|out of town|have to cancel|^no[, .]",
        b,
    ):
        acts.append("DECLINE")
    if cat == "Approval" and has(
        r"\b(?:approved|i approve|fine with me|looks (?:good|fine|ok)|go ahead|no problem|sounds good)\b|^yes\b",
        b,
    ):
        acts.append("APPROVE")
    if (
        cat == "Scheduling"
        and has(
            r"\b(?:yes|sounds (?:good|great)|works for me|that is fine|see you|i.ll be there|no problem)\b",
            b,
        )
        and not acts
    ):
        acts.append("ACCEPT")
    for label, pattern in RULES:
        if (
            label == "PROPOSE_ALTERNATIVE"
            and cat != "Scheduling"
            and not has("instead|we can use|as an alternative|how about", b)
        ):
            continue
        if (
            label == "DELEGATE"
            and cat == "Information request"
            and has(r"will handle the", b)
        ):
            continue
        if has(pattern, b) and label not in acts:
            acts.append(label)
    if not acts and cat == "Information request" and "?" not in b:
        acts.append("ANSWER")
    observed = acts[:2] or model["actions"] or ["OTHER"]
    flags = []
    if not has(
        r"\?|please|pls |can you|would you|could you|let me know|i need|need (?:you|your)|i would like|i.d like|we need|wondering if|asked if|requesting|we.d like",
        q,
    ):
        flags.append("weak_request")
    if multi:
        flags.append("possible_multiple_requests")
    if cat != model["category"]:
        flags.append("category_disagreement")
    if model["category"] == "Excluded":
        flags.append("model_exclusion")
    if not acts:
        flags.append("model_only")
    if not set(observed).intersection(model["actions"]):
        flags.append("action_disagreement")
    if cat == "Uncertain" or "OTHER" in observed:
        flags.append("uncertain")
    routine = (
        has(
            r"^(?:thank you|thanks|done|approved|yes|no|ok|okay|great|nothing attached|all set|sounds good|no problem|you.re welcome|correct|fine with me)\b",
            b,
        )
        and len(b) < 90
        and not has(
            r"\b(?:if|but|except|because|since|unless|instead|please|until|however|will|need|waiting|subject to)\b|\?",
            b,
        )
    )
    if (
        routine
        or len(b) < 16
        or observed in (["ACKNOWLEDGE"], ["REPORT_COMPLETION"])
        and len(b) < 85
    ):
        flags.append("short_or_routine")
    if has(
        r"(?i)\b(?:original message|from:|subject:|forwarded by|to: .*cc:|unsubscribe|return receipt|meeting cancellation)",
        b + " " + x["request"],
    ):
        flags.append("possible_quote_or_notice")
    assert q in x["request"] and all(a in ACTIONS for a in observed)
    return dict(
        category=cat,
        question=q,
        actions=observed,
        flags=flags,
        model_category=model["category"],
        model_actions=model["actions"],
    )
