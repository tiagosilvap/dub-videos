"""GPT-4o translation provider implementation.

Implements the TranslationEngine interface using OpenAI's GPT-4o model
for contextual English-to-Brazilian-Portuguese translation of technical content.
"""

from __future__ import annotations

import logging
import re

import httpx

from dubbing.config import CostRates, TranslationConfig
from dubbing.interfaces.translator import TranslationEngine
from dubbing.models.segment import Segment
from dubbing.utils.retry import RetryPolicy

logger = logging.getLogger(__name__)

# Technical terms that should NOT be translated (SE conventions in pt-BR)
_SE_TERMS = {
    # Git commands and concepts
    "git", "branch", "branches", "deploy", "deploys", "deployed", "deploying",
    "push", "pushed", "pushing", "pull", "pulled", "pulling",
    "commit", "commits", "committed", "committing",
    "merge", "merged", "merging", "rebase", "rebasing",
    "fork", "forked", "forking", "clone", "cloned", "cloning",
    "tag", "tags", "tagged", "tagging",
    "stash", "stashed", "stashing",
    "origin", "main", "master", "head",
    "fetch", "fetched", "fetching",
    "checkout", "cherrypick",
    # Package managers and CLI tools
    "npm", "npx", "yarn", "pnpm", "pip", "pipx", "cargo", "gem",
    "brew", "apt", "yum", "dnf", "pacman",
    "install", "uninstall", "update", "upgrade",
    "init", "create", "run", "start", "stop",
    "add", "remove", "delete", "list",
    "dev", "prod", "env",
    "save", "force", "verbose", "quiet", "help", "version",
    # Common tools
    "docker", "kubectl", "helm", "terraform",
    "make", "cmake", "gcc", "clang",
    "curl", "wget", "ssh", "scp",
    "grep", "sed", "awk", "cat", "ls", "cd", "rm", "cp", "mv", "mkdir",
    # DevOps and infra
    "container", "containers", "pipeline", "pipelines",
    "release", "releases",
    "sprint", "sprints", "bug", "bugs", "debug", "debugging",
    "build", "builds", "building",
    "log", "logs", "logging",
    "patch", "patches", "patching",
    "test", "tests", "testing",
    "staging", "production", "development",
    "frontend", "backend", "fullstack",
    "framework", "frameworks",
    "endpoint", "endpoints",
    "middleware", "middlewares",
    "cache", "caching", "cached",
    "thread", "threads", "threading",
    "cluster", "clusters",
    "node", "nodes",
    "pod", "pods",
    "service", "services",
    "webhook", "webhooks",
    "callback", "callbacks",
    "runtime", "runtimes",
    "stack", "stacks",
    "queue", "queues",
    "socket", "sockets",
    "token", "tokens",
    "hash", "hashes", "hashing",
    "string", "strings",
    "array", "arrays",
    "boolean", "booleans",
    "integer", "integers",
    "float", "floats",
    "null", "undefined", "nil", "none",
    "async", "await",
    "yield",
    "interface", "interfaces",
    "class", "classes",
    "module", "modules",
    "package", "packages",
    "import", "imports",
    "export", "exports",
    "default", "defaults",
    "config", "configs",
    "setup", "setups",
    "teardown",
    "workflow", "workflows",
    "plugin", "plugins",
    "driver", "drivers",
    "handler", "handlers",
    "listener", "listeners",
    "observer", "observers",
    "singleton", "singletons",
    "factory", "factories",
    "proxy", "proxies",
    "wrapper", "wrappers",
    "mock", "mocks", "mocking",
    "stub", "stubs",
    "fixture", "fixtures",
    "script", "scripts",
    "snippet", "snippets",
    "template", "templates",
    "schema", "schemas",
    "query", "queries",
    "mutation", "mutations",
    "resolver", "resolvers",
    "reducer", "reducers",
    "selector", "selectors",
    "dispatcher", "dispatchers",
    "parser", "parsers", "parsing",
    "compiler", "compilers", "compiling",
    "transpiler", "transpilers",
    "linter", "linters", "linting",
    "formatter", "formatters",
    "bundler", "bundlers",
    "loader", "loaders",
    "router", "routers", "routing",
    "controller", "controllers",
    "model", "models",
    "view", "views",
    "component", "components",
    "prop", "props",
    "state", "states",
    "hook", "hooks",
    "ref", "refs",
    "context", "contexts",
    "provider", "providers",
    "consumer", "consumers",
    "subscriber", "subscribers",
    "publisher", "publishers",
    "emitter", "emitters",
    "stream", "streams", "streaming",
    "buffer", "buffers",
    "chunk", "chunks",
    "batch", "batches",
    "payload", "payloads",
    "header", "headers",
    "body", "bodies",
    "response", "responses",
    "request", "requests",
    "status", "statuses",
    "error", "errors",
    "exception", "exceptions",
    "warning", "warnings",
    "timeout", "timeouts",
    "retry", "retries",
    "fallback", "fallbacks",
    "rollback", "rollbacks",
    "breakpoint", "breakpoints",
    "checkpoint", "checkpoints",
    "snapshot", "snapshots",
    "backup", "backups",
    "restore", "restores",
    "seed", "seeds", "seeding",
    "migrate", "migrates", "migration", "migrations",
    "refactor", "refactors", "refactoring",
    "feature", "features",
    "hotfix", "hotfixes",
    # Type/data terms
    "api", "sdk", "cli", "gui", "ide", "orm",
    "http", "https", "tcp", "udp", "dns", "ssh", "ftp",
    "json", "xml", "yaml", "csv", "sql", "html", "css",
    "jwt", "oauth", "cors", "crud", "rest", "graphql", "grpc",
    # Programming languages and runtimes (lowercase forms)
    "python", "javascript", "typescript", "java", "golang",
    "rust", "ruby", "php", "swift", "kotlin", "scala",
    "elixir", "erlang", "haskell", "clojure", "perl",
    "dart", "lua", "zig", "nim", "julia",
    "nodejs", "deno", "bun",
    # Common short abbreviations in code context
    "src", "lib", "bin", "pkg", "dist", "tmp", "var",
    "cfg", "sys", "std", "fmt", "cmd", "arg", "args",
    "dir", "dirs", "env", "err", "msg", "req", "res",
    "ctx", "fn", "func", "val", "idx", "len", "max", "min",
}

# Pattern to detect technical identifiers: camelCase, PascalCase, snake_case, UPPER_CASE, dotted
_IDENTIFIER_PATTERN = re.compile(
    r"(?:"
    # Dotted paths (e.g., os.path.join, console.log) - must come before other patterns
    r"\b[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)+\b|"
    # camelCase or PascalCase (e.g., useState, MyComponent)
    r"\b[a-z]+(?:[A-Z][a-z]*)+\b|"
    r"\b[A-Z][a-z]+(?:[A-Z][a-z]*)+\b|"
    # UPPER_CASE constants (e.g., MAX_RETRIES)
    r"\b[A-Z][A-Z0-9_]{2,}\b|"
    # snake_case with at least one underscore (e.g., my_function)
    r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b|"
    # CLI flags (e.g., --verbose, --save-dev)
    r"--[a-zA-Z][\w-]*"
    r")"
)

# URL pattern (separate for priority handling)
_URL_PATTERN = re.compile(r"https?://[^\s,;\"'()]+")

# Pattern for file paths (non-URL)
_PATH_PATTERN = re.compile(
    r"(?:"
    # File paths starting with ./ or ../
    r"\.{1,2}/[^\s,;\"'()]*|"
    # Absolute paths starting with /
    r"/[a-zA-Z_][^\s,;\"'()]*|"
    # Relative paths with / that contain file extensions or directory separators
    # (e.g., src/components/App.tsx, lib/utils.js)
    r"\b[a-zA-Z_][\w-]*/[^\s,;\"'()]+|"
    # Windows paths (e.g., C:\Users\)
    r"\b[a-zA-Z]:[\\/][^\s,;\"'()]*|"
    # Tilde paths (e.g., ~/projects)
    r"~[/\\][^\s,;\"'()]*"
    r")"
)


def _is_only_technical(text: str) -> bool:
    """Check if a segment contains only technical terms/code with no translatable text.

    Returns True if the text is entirely composed of technical terms, code,
    paths, or identifiers with no natural-language content to translate.
    """
    remaining = text.strip()

    # Remove URLs first (before identifiers eat dotted domains)
    remaining = _URL_PATTERN.sub(" ", remaining)

    # Remove identifiers (dotted paths, camelCase, snake_case, CLI flags)
    remaining = _IDENTIFIER_PATTERN.sub(" ", remaining)

    # Remove file paths
    remaining = _PATH_PATTERN.sub(" ", remaining)

    # Process remaining words
    words = remaining.split()
    non_technical_words = []
    for word in words:
        # Strip punctuation for comparison
        clean = re.sub(r"[^\w]", "", word).lower()
        if not clean:
            continue
        # Single character remnants are not meaningful
        if len(clean) <= 1:
            continue
        # Check if it's a known SE term
        if clean in _SE_TERMS:
            continue
        # Check if it looks like a PascalCase name (framework/tool name like "React", "Docker")
        stripped = word.strip(".,;:!?()")
        if re.match(r"^[A-Z][a-z]+\d*$", stripped):
            # Could be a proper noun / tool name — treat as technical
            continue
        # This word appears to be natural language
        non_technical_words.append(word)

    if not non_technical_words:
        return True

    # Check if all non-technical words are short (<=4 chars) — likely abbreviations
    # in a technical context
    long_natural_words = [
        w for w in non_technical_words if len(re.sub(r"[^\w]", "", w)) > 4
    ]
    if not long_natural_words:
        return True

    return False


def _build_system_prompt() -> str:
    """Build the system prompt instructing GPT-4o for technical translation."""
    return (
        "You are a professional translator specializing in Software Engineering "
        "and IT technical content. Your task is to translate English text to "
        "Brazilian Portuguese (pt-BR) for video dubbing.\n\n"
        "RULES:\n"
        "1. Translate to natural, fluent Brazilian Portuguese (pt-BR) as used by "
        "Brazilian software engineers in professional presentations.\n"
        "2. PRESERVE the following terms UNTRANSLATED (keep them in English exactly as they appear):\n"
        "   - Programming language names (Python, JavaScript, TypeScript, Java, Go, Rust, C++, etc.)\n"
        "   - Library and framework names (React, Angular, Vue, Spring Boot, Django, Flask, etc.)\n"
        "   - Tool and platform names (Docker, Kubernetes, AWS, GitHub, GitLab, Jenkins, etc.)\n"
        "   - CLI commands and flags (git push, npm install, --verbose, kubectl apply, etc.)\n"
        "   - API endpoint paths (/api/v1/users, GET /health, etc.)\n"
        "   - Class names, method names, variable names, and file names\n"
        "   - Established SE terms conventionally used in English by Brazilian devs: "
        "branch, deploy, push, pull, commit, container, pipeline, merge, release, "
        "sprint, bug, debug, fork, clone, build, log, cache, thread, cluster, node, "
        "pod, endpoint, middleware, stack, queue, token, hash, runtime, etc.\n"
        "3. Use the provided glossary for terminological consistency. If a term appears "
        "in the glossary, always use the specified Portuguese rendering.\n"
        "4. Adapt idiomatic expressions to natural pt-BR equivalents rather than "
        "translating literally.\n"
        "5. Return ONLY the translated text. Do not add explanations, notes, or formatting."
    )


def _build_user_message(
    segment: Segment,
    context_before: list[Segment],
    context_after: list[Segment],
    glossary: dict[str, str] | None = None,
) -> str:
    """Build the user message with segment text, context, and glossary."""
    parts: list[str] = []

    # Add context before
    if context_before:
        parts.append("CONTEXT (preceding segments):")
        for ctx in context_before:
            parts.append(f"  - {ctx.text}")
        parts.append("")

    # Add the text to translate
    parts.append(f"TEXT TO TRANSLATE:\n{segment.text}")
    parts.append("")

    # Add context after
    if context_after:
        parts.append("CONTEXT (following segments):")
        for ctx in context_after:
            parts.append(f"  - {ctx.text}")
        parts.append("")

    # Add glossary if provided
    if glossary:
        parts.append("GLOSSARY (use these translations for consistency):")
        for eng, pt in glossary.items():
            parts.append(f"  {eng} -> {pt}")

    return "\n".join(parts)


class GPT4oTranslationProvider(TranslationEngine):
    """GPT-4o translation provider for technical content.

    Translates English segments to Brazilian Portuguese using OpenAI's GPT-4o model
    with contextual awareness, technical term preservation, and glossary support.

    Attributes:
        config: Translation provider configuration.
        cost_rates: Cost rate configuration for billing estimation.
        retry_policy: Retry policy for handling transient API errors.
        client: HTTP client for API calls.
    """

    API_URL = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        config: TranslationConfig,
        cost_rates: CostRates,
        retry_policy: RetryPolicy | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        """Initialize GPT-4o translation provider.

        Args:
            config: Translation provider configuration with API key and model settings.
            cost_rates: Cost rates for estimation.
            retry_policy: Optional retry policy (defaults to standard 3-retry policy).
            client: Optional httpx client (created internally if not provided).
        """
        self.config = config
        self.cost_rates = cost_rates
        self.retry_policy = retry_policy or RetryPolicy()
        self._client = client
        self._owns_client = client is None

    @property
    def client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60.0)
            self._owns_client = True
        return self._client

    async def close(self) -> None:
        """Close the HTTP client if we own it."""
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    async def translate(
        self,
        segment: Segment,
        context_before: list[Segment],
        context_after: list[Segment],
        glossary: dict[str, str] | None = None,
    ) -> Segment:
        """Translate a segment with surrounding context using GPT-4o.

        Uses min(3, available) preceding and following segments as context.
        Preserves technical terms untranslated. Returns segment unchanged
        if it contains only technical terms/code.

        Args:
            segment: Segment to translate.
            context_before: Preceding segments for context (up to max_context_segments).
            context_after: Following segments for context (up to max_context_segments).
            glossary: Term consistency mapping (english -> portuguese).

        Returns:
            New Segment with translated text, preserving id, start_ms, end_ms, speaker.
        """
        # Check if segment contains only technical terms/code
        if _is_only_technical(segment.text):
            logger.debug(
                "Segment %s contains only technical terms, returning unchanged.",
                segment.id,
            )
            return Segment(
                id=segment.id,
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                text=segment.text,
                speaker=segment.speaker,
                confidence=segment.confidence,
                warnings=list(segment.warnings),
            )

        # Limit context to configured max
        max_ctx = self.config.max_context_segments
        ctx_before = context_before[-max_ctx:] if len(context_before) > max_ctx else context_before
        ctx_after = context_after[:max_ctx] if len(context_after) > max_ctx else context_after

        # Build messages for GPT-4o
        system_prompt = _build_system_prompt()
        user_message = _build_user_message(segment, ctx_before, ctx_after, glossary)

        # Call GPT-4o API with retry
        translated_text = await self._call_api(system_prompt, user_message)

        # Return new segment with translated text
        return Segment(
            id=segment.id,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            text=translated_text,
            speaker=segment.speaker,
            confidence=segment.confidence,
            warnings=list(segment.warnings),
        )

    async def _call_api(self, system_prompt: str, user_message: str) -> str:
        """Call the GPT-4o API with retry policy.

        Args:
            system_prompt: System message for the model.
            user_message: User message with text to translate.

        Returns:
            The translated text from the model response.

        Raises:
            httpx.HTTPStatusError: If all retries are exhausted or non-transient error.
        """

        async def _make_request() -> str:
            response = await self.client.post(
                self.API_URL,
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.config.model,
                    "temperature": self.config.temperature,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
                },
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()

        return await self.retry_policy.execute(_make_request)

    def estimate_cost(self, char_count: int) -> float:
        """Estimate cost in BRL for translating given character count.

        Uses a rough approximation of 4 characters per token.
        Estimates both input and output tokens (output assumed ~ same as input).

        Args:
            char_count: Number of characters to translate.

        Returns:
            Estimated cost in Brazilian Reais (BRL).
        """
        # Approximate tokens from character count (1 token ~ 4 chars)
        estimated_tokens = char_count / 4.0

        # Input tokens include system prompt (~500 chars = ~125 tokens) + user message
        # Add overhead for system prompt and context
        input_tokens = estimated_tokens * 1.5  # context adds ~50% overhead
        output_tokens = estimated_tokens  # output roughly same size as input text

        input_cost = (input_tokens / 1000.0) * self.cost_rates.gpt4o_per_1k_input_tokens
        output_cost = (output_tokens / 1000.0) * self.cost_rates.gpt4o_per_1k_output_tokens

        # Convert from USD to BRL
        total_usd = input_cost + output_cost
        return total_usd * self.cost_rates.usd_to_brl
