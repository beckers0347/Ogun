"""Is a message a question to answer in words, or a task that needs files, code or commands?

Live 2026-11-14: "If i want to diversify my Stock Portfolio what's the best way to do so for long term growth and large
dividend payouts without investing in high risk stocks." was planned as a coding job. Every message that no builder
claimed reached the tool planner ("Plan how to complete this request with the available tools"), so Ogun wrote
workspace/portfolio_diversification/diversify_portfolio.py, a unit test for it and a .txt explanation instead of
answering. ("How many states are in the united states" only escaped because its plan happened to be one
answer-in-words step.)

request_kind(text, ask=None) -> "answer" | "task"
  1. Clear wording decides without a model call: an explicit build/fix/run request, or a named file or workspace path,
     is a task; a question, or a request for advice/explanation that names no code or files, is an answer.
  2. Anything else asks the model one schema-constrained question (when `ask` is given); on failure it stays a task,
     which is what every message was before.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Optional

# Verbs that only make sense as work on code/files/programs.
_STRONG_VERBS = (r"build|implement|code|program|debug|refactor|scaffold|install|uninstall|compile|deploy|execute|run|"
                 r"fix|rewrite|lint|format|commit|push")
# Verbs that are work only when the object is code/files ("write a poem" is an answer, "write a script" a task).
_SOFT_VERBS = (r"write|create|make|generate|add|update|edit|modify|change|rename|delete|remove|test|convert|port|"
               r"set\s+up|open|read|list|show|find|search|check|inspect|look\s+at|save|move|copy|clean\s+up|optimi[sz]e|"
               r"improve|draft")
_LEAD = (r"^(?:(?:please|pls|ok(?:ay)?|now|also|then|and|so|hey\s+ogun|ogun)[,\s]+)*"
         r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|i\s+(?:want|need|would\s+like|'d\s+like)\s+you\s+to\s+|"
         r"let'?s\s+|go\s+ahead\s+and\s+|help\s+me\s+(?:to\s+)?|i\s+(?:want|need)\s+(?:to\s+)?)?")
_STRONG_RE = re.compile(_LEAD + r"(?:" + _STRONG_VERBS + r")\b", re.I)
_SOFT_RE = re.compile(_LEAD + r"(?:" + _SOFT_VERBS + r")\b", re.I)

_ARTIFACT_RE = re.compile(
    r"\b(?:files?|folders?|director(?:y|ies)|paths?|scripts?|programs?|code|codebase|functions?|class(?:es)?|methods?|"
    r"modules?|packages?|librar(?:y|ies)|unit\s*tests?|tests?|bugs?|errors?|exceptions?|tracebacks?|cli|command[- ]line|"
    r"commands?|tools?|plugins?|apps?|applications?|projects?|repo(?:sitory)?|workspace|python|py|json|csv|yaml|api|"
    r"endpoints?|server|database|sql|regex|html|css|javascript|typescript|website|web\s*page|game|bot|gui|"
    r"spreadsheet|excel|executable)\b", re.I)
# A concrete file or workspace path means the work is on something that exists here.
_PATH_RE = re.compile(r"(?:\bworkspace[/\\]|\b[\w.-]+[/\\][\w./\\-]+|\b[\w-]+\.(?:py|txt|md|json|csv|ya?ml|toml|ini|cfg|"
                      r"html?|css|js|ts|bat|ps1|sh|log|xml|sql)\b|`[^`]+`)", re.I)
_QUESTION_RE = re.compile(
    r"\?|^(?:(?:so|and|but|ok(?:ay)?|hey|also)[,\s]+)*(?:what|what's|whats|why|how|when|where|who|whom|whose|which|is|"
    r"are|was|were|do|does|did|should|shall|can|could|would|will|may|might|explain|describe|tell\s+me|define|compare|"
    r"summari[sz]e|recommend|suggest|give\s+me\s+(?:advice|tips|ideas|an?\s+overview)|any\s+(?:tips|advice|ideas)|"
    r"i'?m\s+wondering|i\s+wonder|if\s+i\b|in\s+your\s+opinion)\b|\b(?:best\s+way|advice|pros\s+and\s+cons|"
    r"what's\s+the|what\s+is\s+the|difference\s+between)\b", re.I)

# Questions about the user's own code need the tools to read it: "why is my test failing", "what does the parse
# function do", and "what does mul do" (a name from a workspace project).
_LOCAL_REF_RE = re.compile(r"\b(?:my|our|this|that|these|those|the)\s+(?:[\w-]+\s+){0,2}(?:code|codebase|functions?|"
                           r"class(?:es)?|methods?|scripts?|programs?|tests?|files?|projects?|modules?|tools?|plugins?|"
                           r"bugs?|errors?|repo|workspace)\b", re.I)
_WHAT_DOES_RE = re.compile(r"^(?:what\s+does|how\s+does|what\s+is|what's)\s+[\w.()]+\s+(?:do|work|for|return)\b", re.I)

KIND_SCHEMA = {
    "type": "object",
    "properties": {"kind": {"type": "string", "enum": ["answer", "task"]}},
    "required": ["kind"],
}

def answer_prompt(web: bool = True) -> str:
    """System prompt for a direct answer; `web` = the web_search tool is available."""
    net = ("Use the web_search tool when the answer depends on current information (prices, news, recent events, "
           "today's figures) or a fact you are unsure of, and name the sites you used. "
           if web else
           "You have no internet access: when an answer depends on current data, say so and give general guidance. ")
    return ("You are Ogun, a local assistant on the user's Windows PC. Answer the user's message directly in plain "
            "words: clear, accurate and to the point, with short lists or steps where they help. Do not write files "
            "or start projects, and never claim you did. " + net +
            "For financial, medical or legal questions give balanced general information and mention that a "
            "professional can advise on the user's own situation.")


ANSWER_PROMPT = answer_prompt(False)        # the offline wording (kept for callers that import the constant)


def _rules(text: str) -> Optional[str]:
    t = " ".join((text or "").split())
    if not t:
        return "answer"
    if _PATH_RE.search(t):
        return "task"
    if _STRONG_RE.search(t):
        return "task"
    soft = bool(_SOFT_RE.search(t))
    artifact = bool(_ARTIFACT_RE.search(t))
    if soft and artifact:
        return "task"
    question = bool(_QUESTION_RE.search(t))
    if _LOCAL_REF_RE.search(t):
        return "task"            # about the user's own code or files: the tools must look at it
    if _WHAT_DOES_RE.match(t):
        return None              # "what does mul do": general knowledge or a name in the workspace
    if question and not soft and not artifact:
        return "answer"
    if question and artifact and not soft and re.match(r"^(?:how|what|why|when|which|is|are|should)\b", t, re.I):
        return "answer"          # "how do I read a csv in python?": an explanation, not a job on a file here
    if soft and not artifact and not question:
        return None              # "write a poem about rain" vs "make a timer": let the model decide
    return None


_GENERIC = {"tool", "tools", "plugin", "text", "file", "files", "data", "info", "value", "values", "make", "create",
            "generate", "from", "with", "into", "that", "this", "your", "will", "returns", "return", "given", "using",
            "convert", "converter", "calc", "calculator", "get", "set", "run"}


def _words(text: str) -> set:
    out = set()
    for w in re.findall(r"[a-z][a-z0-9]{2,}", (text or "").lower()):
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") else w)
    return out - _GENERIC


def matches_tool(text: str, tools) -> Optional[str]:
    """The installed tool a message asks for: a word of its name in the message ("generate an image of a cat" ->
    text_to_image), or two words of its description. Live complaint 2026-11-14: a built image tool went unused and the
    reply was "I can't generate images"."""
    said = _words(text)
    for name, desc in tools or ():
        name_words = _words(str(name).replace("_", " "))
        if name_words & said or len(_words(desc) & said) >= 2:
            return str(name)
    return None


def request_kind(text: str, ask: Optional[Callable[[str, Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
                 context: str = "", tools=None) -> str:
    """'answer' or 'task' (see the module docstring). `ask(prompt, schema)` returns parsed JSON or None; `context`
    names what exists locally (workspace projects, installed tools), so a question about one of them is recognized as a
    task; `tools` = [(name, description)] of installed plugins: a message one of them can do is always a task."""
    if tools and matches_tool(text, tools):
        return "task"
    kind = _rules(text)
    if kind:
        return kind
    if ask is None:
        return "task"
    prompt = (
        "Decide how to handle this message to a local coding assistant.\n"
        "- answer: the user wants information, an explanation, advice, an opinion or a piece of writing in the chat "
        "(including questions about programming concepts). Nothing needs to be created, changed or run on the PC.\n"
        "- task: the user wants files, code, a program, a tool or a project created, changed, run or tested on the PC.\n"
        "- A question about the user's own code, files or projects (for example a function or project name listed "
        "below) is a task: the code must be read to answer it.\n"
        "- A request that an installed tool listed below can carry out is a task.\n"
        "When unsure, choose answer only if the message never asks for anything to be made or changed.\n"
        + (f"\n{context}\n" if context else "")
        + f"\nMESSAGE:\n{text}")
    try:
        data = ask(prompt, KIND_SCHEMA)
    except Exception:  # noqa: BLE001 - a failed check keeps the old behaviour
        data = None
    kind = (data or {}).get("kind")
    return kind if kind in ("answer", "task") else "task"
