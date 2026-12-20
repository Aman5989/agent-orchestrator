"""The specialist agents.

Each agent is a small, single-responsibility unit with the same shape:

    async def run(state, llm) -> list[Finding]

In LLM mode the agent prompts the model for structured JSON findings.
In mock mode (no API key) it runs deterministic heuristic rules, so the
demo and the test-suite behave identically everywhere, for free.

The heuristic rules are deliberately real (eval, shell injection,
hard-coded secrets, SQL string formatting, weak crypto...) — the mock
is a genuine static analyser, not a stub returning canned text.
"""

from __future__ import annotations

import re
from typing import Any

from .llm import LLMClient
from .schemas import Finding, ReviewPlan, Severity

# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

_RISK_SIGNALS: dict[str, list[str]] = {
    "authentication / secrets": ["password", "api_key", "token", "secret", "auth"],
    "database access": ["select ", "insert ", "cursor", "query", "sql"],
    "shell / process execution": ["os.system", "subprocess", "exec(", "eval("],
    "network calls": ["requests.", "httpx", "urllib", "fetch(", "axios"],
    "file I/O": ["open(", "readFile", "writeFile"],
    "deserialisation": ["pickle", "yaml.load", "json.loads", "deserialize"],
}


def plan_review(code: str, language: str) -> ReviewPlan:
    """Planner node: inspect the submission and decide the review plan."""
    lowered = code.lower()
    focus = [area for area, needles in _RISK_SIGNALS.items()
             if any(n in lowered for n in needles)]
    if not focus:
        focus = ["general correctness and readability"]
    lines = len([ln for ln in code.splitlines() if ln.strip()])
    return ReviewPlan(
        language=language,
        lines_of_code=lines,
        agents_to_run=["security", "style"],
        focus_areas=focus,
        rationale=(
            f"{lines} non-empty lines of {language}; "
            f"risk signals detected: {', '.join(focus)}. "
            "Running security and style agents in parallel."
        ),
    )


# ---------------------------------------------------------------------------
# Heuristic rules (mock mode)
# ---------------------------------------------------------------------------

# (regex, severity, category, title, detail, suggestion)
_SECURITY_RULES: list[tuple[str, Severity, str, str, str, str]] = [
    (r"\beval\s*\(", Severity.CRITICAL, "code-injection",
     "Use of eval()", "eval() executes arbitrary code if the input is attacker-controlled.",
     "Replace eval() with ast.literal_eval() or explicit parsing."),
    (r"\bexec\s*\(", Severity.CRITICAL, "code-injection",
     "Use of exec()", "exec() executes arbitrary code at runtime.",
     "Avoid exec(); dispatch to explicit functions instead."),
    (r"os\.system\s*\(", Severity.HIGH, "command-injection",
     "os.system() shell call", "os.system() runs through a shell; unsanitised input enables command injection.",
     "Use subprocess.run([...], shell=False) with an argument list."),
    (r"shell\s*=\s*True", Severity.HIGH, "command-injection",
     "subprocess with shell=True", "shell=True plus interpolated input is a classic command-injection vector.",
     "Pass arguments as a list and keep shell=False."),
    (r"(password|api_key|secret|token)\s*=\s*[\"'][^\"']{4,}[\"']", Severity.CRITICAL, "secrets",
     "Hard-coded credential", "A credential appears to be hard-coded in source; it will leak via version control.",
     "Load secrets from environment variables or a secret manager; rotate this one."),
    (r"(execute|query)\s*\(\s*f[\"']|(execute|query)\s*\([^)]*%|\+ *\w+ *\+.*(SELECT|INSERT|UPDATE|DELETE)",
     Severity.HIGH, "sql-injection",
     "Possible SQL injection", "SQL appears to be built by string interpolation instead of parameters.",
     "Use parameterised queries (%s / ? placeholders) with a parameter tuple."),
    (r"pickle\.loads?\s*\(", Severity.HIGH, "deserialisation",
     "Unsafe pickle deserialisation", "Unpickling untrusted data allows arbitrary code execution.",
     "Use JSON or a signed, schema-validated format for untrusted data."),
    (r"yaml\.load\s*\((?!.*Loader)", Severity.MEDIUM, "deserialisation",
     "yaml.load without SafeLoader", "yaml.load can construct arbitrary Python objects.",
     "Use yaml.safe_load()."),
    (r"\b(md5|sha1)\s*\(", Severity.MEDIUM, "weak-crypto",
     "Weak hash function", "MD5/SHA1 are broken for security purposes (collisions, fast brute force).",
     "Use SHA-256+ for integrity, bcrypt/argon2 for passwords."),
    (r"verify\s*=\s*False", Severity.HIGH, "tls",
     "TLS verification disabled", "verify=False disables certificate checking and enables MITM attacks.",
     "Keep verification on; pin a CA bundle if you use a private CA."),
    (r"\brandom\.(random|randint|choice)\b.*(token|password|secret|otp)",
     Severity.MEDIUM, "weak-randomness",
     "Predictable randomness for secrets", "The random module is not cryptographically secure.",
     "Use the secrets module for tokens/passwords/OTPs."),
    (r"innerHTML\s*=", Severity.MEDIUM, "xss",
     "innerHTML assignment", "Assigning unsanitised HTML enables cross-site scripting.",
     "Use textContent, or sanitise with DOMPurify before inserting HTML."),
]

_STYLE_RULES: list[tuple[str, Severity, str, str, str, str]] = [
    (r"^\s*print\s*\(", Severity.LOW, "logging",
     "print() in production code", "print() bypasses log levels, formatting and aggregation.",
     "Use the logging module with an appropriate level."),
    (r"except\s*:", Severity.MEDIUM, "error-handling",
     "Bare except clause", "A bare except swallows KeyboardInterrupt/SystemExit and hides bugs.",
     "Catch specific exception types, e.g. except ValueError:."),
    (r"TODO|FIXME|XXX", Severity.INFO, "tech-debt",
     "TODO/FIXME left in code", "Untracked TODOs tend to become permanent.",
     "Link the TODO to a tracked issue or resolve it before merge."),
    (r"console\.log\s*\(", Severity.LOW, "logging",
     "console.log left in code", "Debug logging in production leaks data and adds noise.",
     "Remove it or gate it behind a debug flag / logger."),
    (r"\bvar\s+\w+\s*=", Severity.LOW, "modern-js",
     "var declaration", "var is function-scoped and hoisted; it causes subtle bugs.",
     "Use const by default, let when reassignment is needed."),
]


def _run_rules(
    code: str,
    agent: str,
    rules: list[tuple[str, Severity, str, str, str, str]],
) -> list[Finding]:
    findings: list[Finding] = []
    for lineno, line in enumerate(code.splitlines(), start=1):
        for pattern, severity, category, title, detail, suggestion in rules:
            if re.search(pattern, line, flags=re.IGNORECASE):
                findings.append(Finding(
                    agent=agent, category=category, severity=severity,
                    title=title, detail=detail, line=lineno, suggestion=suggestion,
                ))
    return findings


def _style_heuristics(code: str) -> list[Finding]:
    findings = _run_rules(code, "style", _STYLE_RULES)
    for lineno, line in enumerate(code.splitlines(), start=1):
        if len(line) > 100:
            findings.append(Finding(
                agent="style", category="readability", severity=Severity.LOW,
                title="Line longer than 100 characters",
                detail=f"Line {lineno} is {len(line)} characters; long lines hurt diff review.",
                line=lineno, suggestion="Wrap the line or extract a helper/variable.",
            ))
        if "\t" in line[: len(line) - len(line.lstrip())]:
            findings.append(Finding(
                agent="style", category="formatting", severity=Severity.INFO,
                title="Tab indentation",
                detail="Tabs mixed with spaces cause inconsistent rendering.",
                line=lineno, suggestion="Indent with 4 spaces (PEP 8) and let a formatter enforce it.",
            ))
    return findings


# ---------------------------------------------------------------------------
# LLM prompts
# ---------------------------------------------------------------------------

def _findings_from_llm(agent: str, data: dict[str, Any]) -> list[Finding]:
    findings: list[Finding] = []
    for raw in data.get("findings", []):
        try:
            severity = Severity(str(raw.get("severity", "info")).lower())
        except ValueError:
            severity = Severity.INFO
        findings.append(Finding(
            agent=agent,
            category=str(raw.get("category", "general")),
            severity=severity,
            title=str(raw.get("title", "Finding")),
            detail=str(raw.get("detail", "")),
            line=raw.get("line") if isinstance(raw.get("line"), int) else None,
            suggestion=str(raw.get("suggestion", "")),
        ))
    return findings


async def _llm_findings(
    llm: LLMClient, agent: str, persona: str, code: str, language: str
) -> tuple[list[Finding], int, int]:
    """Returns (findings, tokens_estimate, attempts)."""
    system = (
        f"You are a senior {persona} code reviewer. Review the {language} code "
        "and reply ONLY with JSON: {\"findings\": [{\"category\": str, "
        "\"severity\": \"critical|high|medium|low|info\", \"title\": str, "
        "\"detail\": str, \"line\": int|null, \"suggestion\": str}]}. "
        "Report real issues only; an empty list is a valid answer."
    )
    result = await llm.chat_json(system, f"```{language}\n{code}\n```")
    return _findings_from_llm(agent, result.data), result.tokens_estimate, result.attempts


async def security_agent(
    code: str, language: str, llm: LLMClient
) -> tuple[list[Finding], int, int]:
    if llm.mock_mode:
        return _run_rules(code, "security", _SECURITY_RULES), 0, 1
    return await _llm_findings(llm, "security", "application-security", code, language)


async def style_agent(
    code: str, language: str, llm: LLMClient
) -> tuple[list[Finding], int, int]:
    if llm.mock_mode:
        return _style_heuristics(code), 0, 1
    return await _llm_findings(llm, "style", "code-quality / style", code, language)


# ---------------------------------------------------------------------------
# Summariser
# ---------------------------------------------------------------------------

_SEVERITY_WEIGHT = {
    Severity.CRITICAL: 30, Severity.HIGH: 18, Severity.MEDIUM: 8,
    Severity.LOW: 3, Severity.INFO: 1,
}
_SEVERITY_ORDER = {s: i for i, s in enumerate(
    [Severity.CRITICAL, Severity.HIGH, Severity.MEDIUM, Severity.LOW, Severity.INFO])}


def summarise(findings: list[Finding]) -> tuple[str, str, int, list[Finding]]:
    """Aggregate findings into (summary, verdict, score, sorted findings)."""
    ordered = sorted(findings, key=lambda f: (_SEVERITY_ORDER[f.severity], f.line or 0))
    penalty = sum(_SEVERITY_WEIGHT[f.severity] for f in ordered)
    score = max(0, 100 - penalty)
    counts = {s: sum(1 for f in ordered if f.severity == s) for s in Severity}

    if counts[Severity.CRITICAL] or counts[Severity.HIGH]:
        verdict = "request_changes"
    elif counts[Severity.MEDIUM] or counts[Severity.LOW]:
        verdict = "approve_with_comments"
    else:
        verdict = "approve"

    if not ordered:
        summary = "No issues found by the security or style agents. Ship it."
    else:
        parts = [f"{counts[s]} {s.value}" for s in Severity if counts[s]]
        top = ordered[0]
        summary = (
            f"{len(ordered)} finding(s): {', '.join(parts)}. "
            f"Most serious: {top.title}"
            + (f" (line {top.line})" if top.line else "")
            + f". Verdict: {verdict.replace('_', ' ')}."
        )
    return summary, verdict, score, ordered
