"""LLM access (Brine, an OpenAI-compatible LiteLLM proxy) and the claim-detection prompt.

Credentials come from the environment or ./.env:

    BRINE_URL       base URL, default https://brine.sharcnet.ca (``/v1`` is appended if
                    missing; BRINE_URI is accepted too)
    BRINE_API_KEY   API key
    BRINE_MODEL     optional model override (default DEFAULT_MODEL)

Follows ../ecoweaver/pipeline/camo_pipeline/llm.py: answers are requested with a
JSON Schema (``response_format: json_schema``), which Brine's vLLM backend
enforces while decoding, so replies always parse; Qwen's thinking is switched
off with ``chat_template_kwargs``. Brine serves Qwen3.8-27B and
DeepSeek-V4-Flash-0731 (plus the qwen3-embed embedding model).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_URL = "https://brine.sharcnet.ca"
DEFAULT_MODEL = "Qwen3.8-27B"
REGOLO_URL = "https://api.regolo.ai/v1"
REGOLO_MODEL = "qwen3.8-27b"


class LLMError(RuntimeError):
    """The endpoint refused us (bad key, unknown model): stop the run."""


class LLMUnavailable(LLMError):
    """Timeout, connection or server error that outlasted the SDK's retries.

    Only the affected request fails; callers mark its sentences failed and go on.
    """


class ChatClient(Protocol):
    model: str

    def complete(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str: ...


@dataclass
class BrineClient:
    """Thin wrapper over the OpenAI SDK pointed at Brine."""

    base_url: str
    api_key: str
    model: str = DEFAULT_MODEL
    temperature: float = 0.0
    max_tokens: int = 4096  # extraction replies (several claims per sentence) run long
    thinking: bool = False
    timeout: float = 300.0  # Brine is shared; a 12-sentence batch can wait minutes under load

    def __post_init__(self) -> None:
        from openai import OpenAI

        base = self.base_url.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"
        self._client = OpenAI(base_url=base, api_key=self.api_key, timeout=self.timeout, max_retries=3)

    @classmethod
    def from_env(cls, model: str | None = None, provider: str | None = None, **kwargs: Any) -> BrineClient:
        """Client for `provider` (brine or regolo; default $ECOLINK_PROVIDER, else brine).

        brine:  $BRINE_URL / $BRINE_URI, $BRINE_API_KEY, $BRINE_MODEL (default Qwen3.8-27B)
        regolo: $REGOLO_URL (default https://api.regolo.ai/v1), $REGOLO_API_KEY,
                $REGOLO_MODEL (default qwen3.8-27b, the same model as Brine's default)
        """
        from dotenv import find_dotenv, load_dotenv

        load_dotenv(find_dotenv(usecwd=True))  # nearest .env from the cwd up; env vars win
        provider = (provider or os.environ.get("ECOLINK_PROVIDER") or "brine").lower()
        if provider == "regolo":
            base = os.environ.get("REGOLO_URL") or REGOLO_URL
            key = os.environ.get("REGOLO_API_KEY")
            if not key:
                raise LLMError("REGOLO_API_KEY must be set (environment or .env)")
            return cls(base_url=base, api_key=key,
                       model=model or os.environ.get("REGOLO_MODEL") or REGOLO_MODEL, **kwargs)
        if provider != "brine":
            raise LLMError(f"unknown provider {provider!r}; choose brine or regolo")
        base = os.environ.get("BRINE_URL") or os.environ.get("BRINE_URI") or DEFAULT_URL
        key = os.environ.get("BRINE_API_KEY")
        if not key:
            raise LLMError("BRINE_API_KEY must be set (environment or .env)")
        return cls(base_url=base, api_key=key, model=model or os.environ.get("BRINE_MODEL") or DEFAULT_MODEL,
                   **kwargs)

    def complete(self, system: str, user: str, schema: dict[str, Any] | None = None) -> str:
        import openai

        kwargs: dict[str, Any] = {}
        if schema is not None:  # constrained decoding: the reply always matches the schema
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "answer", "strict": True, "schema": schema}}
        if "qwen" in self.model.lower():  # Qwen3 chat template: skip <think> unless asked for
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": self.thinking}}
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                **kwargs,
            )
        except (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError) as exc:
            raise LLMError(f"Brine rejected the request ({type(exc).__name__}): {exc}") from exc
        except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError,
                openai.InternalServerError) as exc:
            raise LLMUnavailable(f"{type(exc).__name__}: {exc}") from exc
        return resp.choices[0].message.content or ""


# --- JSON from model output ----------------------------------------------------

def parse_json(text: str) -> Any:
    """First JSON object/array in a model reply, ignoring <think> blocks and code fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    start = min((i for i in (text.find("{"), text.find("[")) if i >= 0), default=-1)
    if start < 0:
        raise ValueError("no JSON in reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


# --- stage 1: does the sentence contain a causal claim? ------------------------

VERDICTS = ("yes", "maybe", "no")

CAUSAL_SYSTEM = """\
You annotate sentences from ecology and environmental-science papers for a causal knowledge graph.

For each numbered sentence decide whether it contains a CAUSAL CLAIM: a statement that one \
thing (an intervention, process, variable, organism or condition) affects, causes, changes, \
drives, prevents, enables, or is associated with another.

Answer "yes" when the sentence clearly makes such a claim. This includes:
- direct causal statements ("rewetting raised the water table")
- hedged or conditional ones ("may increase", "is likely driven by", "if ... then ...")
- associations/correlations between variables ("CH4 flux was related to water table")
- explicit null results ("grazing had no effect on cover")
- claims reported from cited work; citation markers look like (doc:1a2b3c4d5e)

Answer "no" when the sentence clearly makes no such claim: pure description of sites, methods \
or procedures, definitions, single measurements, aims and questions.
Also answer "no" when the cause or effect is the study itself rather than the ecosystem: \
experimental design, sampling, statistical power or analysis choices ("the blocked design \
reduced error variance", "pooling years would reduce statistical power").

Answer "maybe" when careful human annotators could reasonably disagree. \
Use "maybe" only for genuine ambiguity, not as a hedge for sentences you find hard to read.

Reply with JSON only, no prose:
{"results": [{"n": <sentence number>, "verdict": "yes"|"maybe"|"no", "cues": ["<words \
expressing a relation>", ...]}, ...]}
"cues" is a JSON list of strings ([] when the verdict is "no"). Include every sentence number \
exactly once."""


CAUSAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "verdict": {"type": "string", "enum": list(VERDICTS)},
                       "cues": {"type": "array", "items": {"type": "string"}}},
        "required": ["n", "verdict", "cues"],
        "additionalProperties": False,
    }}},
    "required": ["results"],
    "additionalProperties": False,
}


def causal_prompt(sentences: list[str]) -> str:
    lines = [f"{i}. {s}" for i, s in enumerate(sentences, 1)]
    return "Sentences:\n" + "\n".join(lines)


def verdict_of(result: dict[str, Any] | None) -> str | None:
    """'yes' / 'maybe' / 'no', or None if the stage failed or hasn't run.

    Also reads files written before the three-way verdict (``causal: true|false``).
    """
    if not result:
        return None
    v = result.get("verdict")
    if v in VERDICTS:
        return v
    causal = result.get("causal")
    return {True: "yes", False: "no"}.get(causal) if isinstance(causal, bool) else None


def _parse_verdict(item: dict[str, Any]) -> str | None:
    v = item.get("verdict")
    if isinstance(v, str) and v.strip().lower() in VERDICTS:
        return v.strip().lower()
    causal = item.get("causal")  # tolerate the older boolean shape
    if isinstance(causal, str):
        causal = causal.strip().lower() in ("true", "yes", "1")
    return {True: "yes", False: "no"}.get(causal) if isinstance(causal, bool) else None


def parse_causal_reply(reply: str, n: int) -> list[dict[str, Any]]:
    """Validate a reply to `causal_prompt`; returns one {verdict, cues} per sentence."""
    obj = parse_json(reply)
    items = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("reply has no results list")
    by_n: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            k = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        verdict = _parse_verdict(item)
        if verdict and 1 <= k <= n:
            cues = item.get("cues", item.get("cue"))
            if isinstance(cues, str):
                cues = [cues]
            cues = [c for c in cues if isinstance(c, str) and c.strip()] if isinstance(cues, list) else []
            by_n[k] = {"verdict": verdict, "cues": cues if verdict != "no" else []}
    missing = [k for k in range(1, n + 1) if k not in by_n]
    if missing:
        raise ValueError(f"reply is missing sentences {missing}")
    return [by_n[k] for k in range(1, n + 1)]


# --- stage 2: filter the candidates (specific enough for the graph?) ----------

DECISIONS = ("keep", "vague_cause", "vague_effect", "about_the_study")
SOURCES = ("this_study", "cited_work", "background")

FILTER_SYSTEM = """\
You check candidate causal claims from ecology and environmental-science papers before they enter \
a causal knowledge graph used by restoration practitioners. An earlier step already decided that \
every sentence below contains a causal claim; do not re-judge that. Your job is to check that the claim's two ends are concrete enough to become graph nodes.

A node is an identifiable thing, ideally with a measurable property:
- thing: a taxon or species group ("native forbs"), an environmental variable ("soil moisture", \
"water table"), an ecological process ("decomposition", "seed dispersal") or a management \
intervention ("prescribed burning", "grazing intensity")
- property: density, cover, survival, biomass, height, germination, flux, concentration, \
presence, timing, ...
Use the section and the sentence before to resolve "it", "this", "these densities". If a sentence \
holds several claims, judge the most specific one.

decision:
- "keep": both ends name an identifiable thing
- "vague_cause" / "vague_effect": that end names no identifiable thing, only an umbrella notion \
such as "ecosystem health"
- "about_the_study": the cause or effect is the study's design, sampling or analysis, not the ecosystem

source:
- "this_study": a result or interpretation from this paper's own data
- "cited_work": attributed to other studies; citation markers look like (doc:1a2b3c4d5e). The \
authors' own interpretation of their data, supported by citations, is still "this_study".
- "background": general knowledge stated without this study's data or a citation

cause, effect: a few words each, "<thing> <property>", e.g. "prescribed burning frequency" and \
"native forb cover". Give your best reading even when rejecting.

Reply with JSON only, no prose:
{"results": [{"n": <sentence number>, "decision": "...", "source": "...", "cause": "...", \
"effect": "..."}, ...]}
Include every sentence number exactly once."""


FILTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"},
                       "decision": {"type": "string", "enum": list(DECISIONS)},
                       "source": {"type": "string", "enum": list(SOURCES)},
                       "cause": {"type": "string"}, "effect": {"type": "string"}},
        "required": ["n", "decision", "source", "cause", "effect"],
        "additionalProperties": False,
    }}},
    "required": ["results"],
    "additionalProperties": False,
}


def _context_blocks(items: list[tuple[str, str | None, str]]) -> str:
    """items: (section title, previous sentence or None, sentence) -> numbered blocks."""
    return "\n\n".join(f"[{i}] Section: {section or 'unknown'}\n"
                       f"Before: {before or '(start of section)'}\n"
                       f"Sentence: {text}"
                       for i, (section, before, text) in enumerate(items, 1))


def filter_prompt(items: list[tuple[str, str | None, str]]) -> str:
    """items: (section title, previous sentence or None, sentence)."""
    return "Judge only the line marked Sentence; Before is context.\n\n" + _context_blocks(items)


def parse_filter_reply(reply: str, n: int) -> list[dict[str, Any]]:
    """Validate a reply to `filter_prompt`; one {keep, reason, source, cause, effect} per sentence."""
    obj = parse_json(reply)
    items = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("reply has no results list")
    by_n: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            k = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        decision = str(item.get("decision", "")).strip().lower()
        source = str(item.get("source", "")).strip().lower()
        if decision not in DECISIONS or not 1 <= k <= n:
            continue
        by_n[k] = {
            "keep": decision == "keep",
            "reason": None if decision == "keep" else decision,
            "source": source if source in SOURCES else None,
            "cause": str(item.get("cause") or "").strip(),
            "effect": str(item.get("effect") or "").strip(),
        }
    missing = [k for k in range(1, n + 1) if k not in by_n]
    if missing:
        raise ValueError(f"reply is missing sentences {missing}")
    return [by_n[k] for k in range(1, n + 1)]


# --- stage 3: extract the claims (cause, effect, how) ------------------------

ENTITY_TYPES = ("taxon", "management_intervention", "environmental_variable", "environmental_process",
                "composite_variable")
EXTRACT_PREDICATES = ("causes", "contributes_to", "prevents", "enables", "associated_with")
EXTRACT_CHANGES = ("increased", "decreased", "unchanged", "present", "absent", "introduced", "removed",
                   "occurred")
CAUSAL_LANGUAGES = ("direct_causal", "uncertain_causal", "associational", "no_relationship")

EXTRACT_SYSTEM = """\
You extract causal claims from sentences in ecology and environmental-science papers, for a \
causal knowledge graph.

Each numbered sentence below was already judged to contain, or possibly contain, a causal claim. \
For each sentence, list every claim it makes. A claim has one cause, one effect, and how the cause \
affects the effect. The section and the sentence before are there only to help you understand \
words like "this" or "these plots"; do not extract claims from them.

For each claim give:
- cause and effect, each with:
  - entity: the bare thing, as a short noun phrase in the sentence's own words ("prescribed burning", \
"native forbs", "soil"). Leave out amounts and levels, places, times and comparison groups (they \
go in the fields below), and leave out the attribute.
  - entity_type: taxon (a species or other named taxon), management_intervention (something \
people do), environmental_variable, environmental_process, or composite_variable (a group of \
species, or a community measure)
  - attribute: what is measured about the entity ("cover", "richness", "survival"), only if the \
sentence names it, in its words (or their noun form: "germinated" is "germination"). Otherwise null: \
never add a general word the sentence doesn't use, such as abundance, level, amount or magnitude.
  - change: what happened to it: increased, decreased, unchanged, present, absent, introduced, \
removed, occurred, or null if the sentence doesn't say
- predicate: causes (the default), contributes_to (one of several causes), prevents, enables, or \
associated_with (things vary together or differ between groups, with no causal verb)
- negated: true for a null result ("did not affect", "no difference")
- causal_language: direct_causal (stated plainly), uncertain_causal (hedged: may, likely, \
appears, suggests, or a recommendation), associational (comparison or co-occurrence only), or \
no_relationship (null result)
- hedge: the hedging words copied from the sentence, or null
- amount: how much or how strongly the cause was applied or present, in the sentence's words \
("twice a year", "high intensity", "above 10 cm"), or null
- levels: when the sentence says the claim holds at two or more distinct levels, doses or \
intensities of the cause, the list of those levels, each written so it reads on its own \
("moderate", "heavy"; "5 cm", "10 cm"). If the sentence names the same levels in more than one \
way, give each way as its own list: "intermediate and high densities (7 and 20 plants/m2)" is \
[["intermediate", "high"], ["7 plants/m2", "20 plants/m2"]]. Otherwise []
- condition: where, when or for whom the claim holds ("in dry years", "on north-facing slopes", \
"for seedlings"), or null
- compared_to: what the cause or treated group is compared against ("unburned plots", "before \
restoration"), or null
- source: this_study (from this paper's data, or the authors' own interpretation, even if they \
cite support), cited_work (attributed to a cited study; citation markers look like \
(doc:1a2b3c4d5e)), or background (general knowledge, with no data and no citation)

Rules:
- One claim per cause-effect pair: "burning reduced shrub and grass cover" is two claims.
- Give a claim once even if it holds at several levels of the cause; list the levels in levels: \
"moderate and heavy grazing reduced grass cover" is one claim with levels [["moderate", "heavy"]].
- Put the direction in "change", not in the predicate: "X reduced Y" is cause X, predicate \
causes, effect Y with change decreased.
- For a null result, set negated true, causal_language no_relationship, and the effect's change \
"unchanged".
- If the sentence says something happened to an entity without saying what was measured, the \
attribute is null and the change says what happened: "fencing suppressed the invasive grass" is \
effect "invasive grass", attribute null, change decreased.
- Keep the entity bare: never put an amount, condition, comparison or the attribute inside it. \
"soil moisture under heavy mulch" is entity "soil", attribute "moisture", amount "heavy".
- associated_with goes with associational (or no_relationship) language; causes never does.
- Only extract claims the sentence states. If it states none, give an empty list.

Example:
Sentence 1: Mulching increased soil moisture but did not affect seedling survival.
Sentence 2: In dry years, heavy grazing reduced perennial grass cover relative to ungrazed plots.
{"results": [{"n": 1, "claims": [
 {"cause": {"entity": "mulching", "entity_type": "management_intervention", "attribute": null, \
"change": "occurred"},
  "predicate": "causes",
  "effect": {"entity": "soil", "entity_type": "environmental_variable", "attribute": "moisture", \
"change": "increased"},
  "negated": false, "causal_language": "direct_causal", "hedge": null, "amount": null, "levels": [], \
"condition": null, "compared_to": null, "source": "this_study"},
 {"cause": {"entity": "mulching", "entity_type": "management_intervention", "attribute": null, \
"change": "occurred"},
  "predicate": "causes",
  "effect": {"entity": "seedlings", "entity_type": "composite_variable", "attribute": "survival", \
"change": "unchanged"},
  "negated": true, "causal_language": "no_relationship", "hedge": null, "amount": null, "levels": [], \
"condition": null, "compared_to": null, "source": "this_study"}]},
 {"n": 2, "claims": [
 {"cause": {"entity": "grazing", "entity_type": "management_intervention", "attribute": null, \
"change": "occurred"},
  "predicate": "causes",
  "effect": {"entity": "perennial grasses", "entity_type": "composite_variable", "attribute": "cover", \
"change": "decreased"},
  "negated": false, "causal_language": "direct_causal", "hedge": null, "amount": "heavy", "levels": [], \
"condition": "in dry years", "compared_to": "ungrazed plots", "source": "this_study"}]}]}

Reply with JSON only. Include every sentence number exactly once."""


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


_VARIABLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "entity": {"type": "string"},
        "entity_type": {"type": "string", "enum": list(ENTITY_TYPES)},
        "attribute": _nullable({"type": "string"}),
        "change": _nullable({"type": "string", "enum": list(EXTRACT_CHANGES)}),
    },
    "required": ["entity", "entity_type", "attribute", "change"],
    "additionalProperties": False,
}

EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"results": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "claims": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "cause": _VARIABLE_SCHEMA,
                "predicate": {"type": "string", "enum": list(EXTRACT_PREDICATES)},
                "effect": _VARIABLE_SCHEMA,
                "negated": {"type": "boolean"},
                "causal_language": {"type": "string", "enum": list(CAUSAL_LANGUAGES)},
                "hedge": _nullable({"type": "string"}),
                "amount": _nullable({"type": "string"}),
                "levels": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                "condition": _nullable({"type": "string"}),
                "compared_to": _nullable({"type": "string"}),
                "source": {"type": "string", "enum": list(SOURCES)},
            },
            "required": ["cause", "predicate", "effect", "negated", "causal_language", "hedge", "amount",
                         "levels", "condition", "compared_to", "source"],
            "additionalProperties": False,
        }}},
        "required": ["n", "claims"],
        "additionalProperties": False,
    }}},
    "required": ["results"],
    "additionalProperties": False,
}


def species_block(species: list[dict[str, Any]] | None) -> str:
    """The paper's species for the extract prompt ("" when it names none), so every batch
    sees the same names: one line per species, with its abbreviation when the paper uses one."""
    if not species:
        return ""
    lines = [f"- {sp['name']}" + (f" (also written {sp['abbrev']})" if sp.get("abbrev") else "")
             for sp in species]
    return ("Species named in this paper. When an entity is one of these species, write its full "
            "name as listed:\n" + "\n".join(lines) + "\n\n")


def extract_prompt(items: list[tuple[str, str | None, str]], species: list[dict[str, Any]] | None = None) -> str:
    """items: (section title, previous sentence or None, sentence); species: the species stage's list."""
    return (species_block(species) + "Extract claims from the lines marked Sentence only; Before is context.\n\n"
            + _context_blocks(items))


def _text(value: Any) -> str | None:
    return value.strip() or None if isinstance(value, str) else None


def _choice(value: Any, allowed: tuple[str, ...]) -> str | None:
    v = _text(value)
    v = v.lower() if v else None
    return v if v in allowed else None


def _variable(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict) or not _text(item.get("entity")):
        return None
    return {"entity": _text(item["entity"]),
            "entity_type": _choice(item.get("entity_type"), ENTITY_TYPES),
            "attribute": _text(item.get("attribute")),
            "change": _choice(item.get("change"), EXTRACT_CHANGES)}


def parse_claim(item: Any) -> dict[str, Any] | None:
    """One claim from a reply, normalised; None if it lacks a cause or effect.

    A null result is made consistent both ways (CAMO pairs ``negated: true`` with
    ``causal_language: no_relationship``), with the effect "unchanged" when no change is given.
    """
    if not isinstance(item, dict):
        return None
    cause, effect = _variable(item.get("cause")), _variable(item.get("effect"))
    if cause is None or effect is None:
        return None
    language = _choice(item.get("causal_language"), CAUSAL_LANGUAGES)
    negated = item.get("negated") is True or language == "no_relationship"
    if negated:
        language = "no_relationship"
        effect["change"] = effect["change"] or "unchanged"
    return {"cause": cause,
            "predicate": _choice(item.get("predicate"), EXTRACT_PREDICATES) or "causes",
            "effect": effect,
            "negated": negated,
            "causal_language": language or "direct_causal",
            "hedge": _text(item.get("hedge")),
            "amount": _text(item.get("amount")),
            "levels": _levels(item.get("levels")),
            "condition": _text(item.get("condition")),
            "compared_to": _text(item.get("compared_to")),
            "source": _choice(item.get("source"), SOURCES)}


def _levels(value: Any) -> list[list[str]]:
    """The level lists of a claim; a flat list is read as one list."""
    if not isinstance(value, list):
        return []
    if value and all(isinstance(v, str) for v in value):
        value = [value]
    out = []
    for lst in value:
        if isinstance(lst, list):
            items = [t for t in (_text(v) for v in lst) if t]
            if items:
                out.append(items)
    return out


def _numeric(levels: list[str]) -> bool:
    return all(re.match(r"[<>~≈]?\s*[\d.,]", lv) for lv in levels)


def split_levels(claim: dict[str, Any]) -> list[dict[str, Any]]:
    """One claim per level of the cause, each with that level as its amount.

    When the sentence names the same levels more than one way ("intermediate and higher
    densities of 7, 9, 11, 15 and 20"), the split uses the shortest list: the less specific
    one. A single list splits only if it names levels in words (low, intermediate, high): a
    lone list of numbers ("densities of 9 and 11 ramets/m2") is one treatment group, so the
    claim stays whole. A claim with no list of two or more levels stays one claim.
    """
    lists = [lst for lst in claim.get("levels") or [] if len(lst) >= 2]
    if not lists or (len(lists) == 1 and _numeric(lists[0])):
        return [claim]
    chosen = min(lists, key=len)  # first shortest on a tie
    return [{**claim, "amount": level} for level in dict.fromkeys(chosen)]


def parse_extract_reply(reply: str, n: int) -> list[dict[str, Any]]:
    """Validate a reply to `extract_prompt`; one {claims: [...], dropped: k} per sentence."""
    obj = parse_json(reply)
    items = obj.get("results") if isinstance(obj, dict) else obj
    if not isinstance(items, list):
        raise ValueError("reply has no results list")
    by_n: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("claims"), list):
            continue
        try:
            k = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        if 1 <= k <= n:
            parsed = [parse_claim(c) for c in item["claims"]]
            claims = [s for c in parsed if c is not None for s in split_levels(c)]
            by_n[k] = {"claims": claims, "dropped": sum(1 for c in parsed if c is None)}
    missing = [k for k in range(1, n + 1) if k not in by_n]
    if missing:
        raise ValueError(f"reply is missing sentences {missing}")
    return [by_n[k] for k in range(1, n + 1)]
