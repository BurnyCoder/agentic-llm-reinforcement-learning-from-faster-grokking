"""Development only. Four independent Pi sessions under one adapter version."""
import ast
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from .evaluation import outcome
from .harness import Tools, episode
from .policy import normalize, parse
from .runner import CandidateError, REFERENCE, run_method
from .study import experiment
from .training import update


def atomic(path, value):
    """Interruptions leave the previous complete record intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(value, tmp)
    tmp.replace(path)


def save(path, model, opt, number, size, groups, ties=0):
    """Store only trainable parameters plus the optimizer, not the public base."""
    state = {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
    atomic(path, dict(version=1, number=number, size=size, groups=groups, ties=ties,
                      adapters=state, optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                      cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None))


def restore(path, model, opt, number, size):
    """Never cross-load an adapter from a different treatment or base."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["version"], state["number"], state["size"]) != (1, number, size):
        raise ValueError("Wrong checkpoint")
    trainable = {name:p for name,p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != state["adapters"].keys():
        raise ValueError("Adapter layout changed")
    with torch.no_grad():
        for key,param in trainable.items():
            param.copy_(state["adapters"][key])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["rng"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return state["groups"]


def development(slot, trial):
    """Two private development trials per episode. Never reuse their scored seeds."""
    if trial not in (0,1):
        raise ValueError("Trial limit")
    return 100000 + 2*slot + trial, 200000 + 2*slot + trial


def normalized_tree(source):
    """Erase only bounded AdamW hyperparameter literals for structural comparison."""
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.optim.AdamW"):
            continue
        for field in node.keywords:
            if field.arg not in {"lr","weight_decay","betas"}:
                continue
            try:
                value = ast.literal_eval(field.value)
            except (ValueError,TypeError):
                continue
            if field.arg == "betas":
                valid = (type(value) is tuple and len(value) == 2 and
                         all(type(b) is float and 0 <= b < 1 for b in value))
            else:
                valid = type(value) in (float,int) and 0 <= value <= (1 if field.arg=="lr" else 100)
            if valid:
                field.value = ast.Constant(None)
    return ast.dump(tree)


def eligibility(source, folder):
    """Save open-ended edits for inspection. Absence of a decision is never a loss."""
    digest = sha256(source.encode()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{digest}.py").write_text(source, encoding="utf-8")
    try:
        # A Python source encoding directive could change the worker's parse.
        if ast.dump(ast.parse(source.encode())) != ast.dump(ast.parse(source)):
            raise CandidateError("Encoding mismatch")
        if normalized_tree(source) == normalized_tree(REFERENCE):
            return digest
    except (SyntaxError, ValueError, RecursionError, UnicodeError) as exc:
        raise CandidateError("Invalid Python source") from exc
    decision = folder / f"{digest}.review"
    if decision.exists():
        verdict = decision.read_text().splitlines()[0]
        if verdict == "accept":
            return digest
        if verdict == "reject":
            raise CandidateError("Ineligible method")
    raise PermissionError(f"Review {digest}.py before execution")


def resume_event(path, request, produce):
    """Reconstruct a paused session without drawing another sample or changing trial feedback."""
    signature = sha256(json.dumps(request,ensure_ascii=False).encode()).hexdigest()
    if path.exists():
        prior = torch.load(path, map_location="cpu", weights_only=True)
        if signature != prior["signature"]:
            raise RuntimeError("Recovered history differs from the original request")
        torch.set_rng_state(prior["cpu"])
        if prior["cuda"] is not None:
            torch.cuda.set_rng_state(prior["cuda"])
        return prior["value"]
    value = produce()
    atomic(path,dict(signature=signature,value=value,cpu=torch.get_rng_state(),
                     cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None))
    return value


def collect(policy, group, index, budget, directory, log):
    """Never expose scored feedback to an agent. Retain all calls, including errors."""
    slot = group*4 + index
    began = time.monotonic()
    torch.manual_seed(300000 + slot)
    calls = []
    review = Path(".local/reviewed")
    history = directory / f"{index}.history"
    last = {}

    def record(event, **fields):
        last.update(fields)
        log(event, **fields)

    def measure(source):
        """One short development trace, never a hidden-score query."""
        try:
            eligibility(source,review)
            last.clear()
            torch.cuda.empty_cache()
            run_method(source, *development(slot, tools.trials-1), budget, record,
                       max_updates=400, phase="trial")
            return json.dumps({k:last[k] for k in ("update","seconds","train","validation","loss") if k in last})
        except CandidateError as exc:
            return f"Invalid trial: {exc}"

    def trial(source):
        """A missing decision interrupts the session before saving any trial response."""
        key = history / f"trial-{tools.trials}.pt"
        return resume_event(key, [slot,source,budget],lambda: measure(source))

    def action(messages, specs):
        """Keep exact token IDs rather than re-tokenizing reconstructed histories."""
        key = history / f"turn-{len(calls)}.pt"
        log("request", messages=messages, tools=specs,cached=key.exists())
        try:
            raw, call, logp = resume_event(key, [slot,messages,specs],
                                           lambda: policy.generate(normalize(messages), specs))
        except ValueError as exc:
            if "No generation space" not in str(exc):
                raise
            log("context_limit", reason=str(exc))
            return dict(role="assistant",content="")
        if call[1].numel() != logp.numel() or not torch.isfinite(logp).all():
            raise RuntimeError("Missing or invalid action probabilities")
        calls.append((call,logp))
        msg = parse(raw, len(calls))
        log("response", raw=raw, **msg)
        return msg

    capture = directory / f"{index}.pt"
    if capture.exists():
        frozen = torch.load(capture, map_location="cpu", weights_only=True)
        source, calls = frozen["source"], frozen["calls"]
    else:
        tools = Tools(REFERENCE, trial, log)
        episode(1, action, tools, log)
        source = tools.submitted
        atomic(capture, dict(source=source, calls=calls))
    if not calls:
        raise RuntimeError("Missing policy capture")
    # Scenarios share initialization and split within a group, never across groups.
    if source is None:
        score = outcome("no_submission",0,budget)
    else:
        last.clear()
        try:
            digest = eligibility(source,review)
            log("locked", digest=digest)
            torch.cuda.empty_cache()
            score = run_method(source, 400000+group, 500000+group, budget, record)
        except CandidateError as exc:
            log("invalid", reason=str(exc))
            score = outcome("invalid",last.get("seconds",0),budget)
    log("outcome", slot=slot, elapsed=time.monotonic()-began, **asdict(score))
    return dict(calls=calls, score=asdict(score))


def train(policy, size, budget, groups, log, deadline):
    """Resume by absolute group count. Cache each finished slot and publish one update atomically."""
    root = Path("checkpoints") / f"pilot-01-{size}"
    root.mkdir(exist_ok=True, parents=True)
    checkpoint = root / "state.pt"
    args = (checkpoint,policy.model,policy.optimizer,experiment(1).number,size)
    first, ties = 0, 0
    if checkpoint.exists():
        first = restore(*args)
        ties = torch.load(checkpoint, map_location="cpu", weights_only=True)["ties"]
    for g in range(first,groups):
        if ties >= 4:
            raise RuntimeError("Four tied groups. Inspect pilot before proceeding")
        directory = root / f"group-{g:04d}"
        directory.mkdir(exist_ok=True)
        config = directory / "budget.json"
        if config.exists() and json.loads(config.read_text()) != budget:
            raise RuntimeError("Calibration changed in a partial group")
        config.write_text(json.dumps(budget))
        start = time.monotonic()
        records = []
        for i in range(4):
            if time.time() >= deadline:
                raise TimeoutError("Pilot budget exhausted")
            item = directory / f"{i}.complete.pt"
            log("episode", group=g, index=i, cached=item.exists())
            if not item.exists():
                atomic(item, collect(policy,g,i,budget,directory,log))
            records.append(torch.load(item, map_location="cpu", weights_only=True))
        rewards = [r["score"]["reward"] for r in records]
        changed = update([r["calls"] for r in records], rewards, policy.optimizer, policy.replay)
        ties = 0 if changed else ties+1
        save(*args,g+1,ties)
        log("group", group=g, rewards=rewards, changed=changed, ties=ties,
            seconds=time.monotonic()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20)
