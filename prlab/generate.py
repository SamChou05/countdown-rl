"""Optional Qwen baseline for a caller-localized function in a public snapshot.

Only short, multiline functions and methods with space indentation are supported.
Samples are syntax-filtered text. They may be wrong or unsafe and are never run
here. Assess them separately with the isolated grader.
"""

import ast
import json
import re
import stat
import textwrap
from dataclasses import dataclass
from pathlib import Path

from .patches import make_patch

MAX_INPUT = 2048
MAX_TOKENS = 640


def _read(public: Path, path: str, limit: int) -> str:
    file = public
    for part in path.split("/"):
        if not stat.S_ISDIR(file.lstat().st_mode):
            raise ValueError("Expected directories without symlinks")
        file /= part
    info = file.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
        raise ValueError("Expected a small regular public file")
    return file.read_text(encoding="utf-8")


def _function(tree, name):
    parts = name.split(".")
    for i, part in enumerate(parts):
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if i == len(parts) - 1 else (ast.ClassDef,)
        matches = [node for node in tree.body if isinstance(node, kinds) and node.name == part]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous target {name!r}")
        tree = matches[0]
    return tree


def _body_start(node):
    offset = int(ast.get_docstring(node) is not None)
    if offset >= len(node.body):
        raise ValueError("Expected a nonempty function body")
    start = node.body[offset]
    line = min([start.lineno, *(d.lineno for d in getattr(start, "decorator_list", ()))])
    if line <= (node.body[0].end_lineno if offset else node.lineno):
        raise ValueError("Expected a multiline function body")
    return line - 1


def prefill(function: str) -> str:
    """Start the answer at the body, keeping signature tokens outside the gradient."""
    # The verified pilot functions have one colon-terminated signature. A
    # malformed or unsupported function gets ordinary chat completion instead.
    try:
        node = ast.parse(function).body[0]
        lines = function.splitlines()
        header = lines[: node.body[0].lineno - 1]
        if header and header[-1].rstrip().endswith(":"):
            return "```python\n" + "\n".join(header) + "\n"
    except (SyntaxError, AttributeError, IndexError):
        pass
    return ""


def prompt(tokenizer, description: str, function: str) -> list[int]:
    """Use exactly the same public context during training and inference."""
    messages = [
        {
            "role": "system",
            "content": (
                "Change the Python function body to fix the issue. Do not copy it unchanged. "
                "Make the smallest possible change. Preserve existing behavior "
                "outside the reported issue. Reply with one python code block containing "
                "the complete corrected function. Keep its signature. Omit the docstring."
            ),
        },
        {"role": "user", "content": f"```python\n{function}\n```\n\nRequired fix: {description}"},
    ]
    chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prefix = tokenizer.encode(chat + prefill(function), add_special_tokens=False)
    if len(prefix) > MAX_INPUT:
        raise ValueError(f"Target exceeds the {MAX_INPUT}-token input limit")
    return prefix


class _NextToken:
    """Project the last hidden state only, including on the initial prompt pass."""

    def __init__(self, model):
        self.body = model.model
        self.layers = model.layers

    def __call__(self, tokens, cache):
        # Qwen2.5-0.5B has a tied vocabulary projection.
        hidden = self.body(tokens, cache=cache)
        return self.body.embed_tokens.as_linear(hidden[:, -1:])


def sample_functions(model, tokenizer, prefix, count, *, temperature=1.0):
    from countdown.policy import sample

    return sample(_NextToken(model), tokenizer, prefix, count, MAX_TOKENS, temperature=temperature)


def _sample(description, function, seed, count, adapter=None):
    from countdown.policy import load_policy

    if adapter is not None and adapter.is_dir():
        adapter = adapter / "adapters.safetensors"
    model, tokenizer = load_policy(seed, adapter)
    prefix = prompt(tokenizer, description, function)
    return sample_functions(model, tokenizer, prefix, count, temperature=0.85)[1]


def _replacement(text, function):
    match = re.search(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", text, re.DOTALL)
    code = textwrap.dedent(match[1] if match else text).strip()
    tree = ast.parse(code)
    if len(tree.body) != 1:
        raise ValueError("Expected a single function")
    node = tree.body[0]
    if (
        type(node) is not type(function)
        or node.name != function.name
        or ast.dump(node.args) != ast.dump(function.args)
    ):
        raise ValueError("Changed function signature")
    lines = code.splitlines(keepends=True)[_body_start(node) : node.end_lineno]
    return textwrap.dedent("".join(lines)).rstrip() + "\n"


@dataclass(frozen=True)
class Function:
    description: str
    function: str
    path: str
    name: str
    before: str
    node: ast.FunctionDef | ast.AsyncFunctionDef

    def patch(self, text: str) -> str:
        """Extract the new body while retaining the original signature and docstring."""
        lines = self.before.splitlines(keepends=True)
        start = _body_start(self.node)
        indent = re.match(r" *", lines[start])[0]
        if not text.lstrip().startswith(("def ", "async def ", "```")) and "```py" not in text:
            text = prefill(self.function) + text
        body = textwrap.indent(_replacement(text, self.node), indent)
        after = "".join(lines[:start]) + body + "".join(lines[self.node.end_lineno :])
        updated = _function(ast.parse(after), self.name)
        if ast.dump(self.node) == ast.dump(updated):
            raise ValueError("Unchanged function")
        return make_patch(self.path, self.before, after)


def prepare(public: Path, target: str, *, brief: str = "") -> Function:
    """Localize a single function without reading tests or the reference revision."""
    path, _, name = target.partition(":")
    if not re.fullmatch(r"(?:\w+/)+\w+\.py", path) or not re.fullmatch(r"\w+(?:\.\w+)*", name):
        raise ValueError("Expected package/module.py:function or package/module.py:Class.method")
    problem = json.loads(_read(public, "problem.json", 32 * 1024))
    if path.split("/")[0] != problem["package"]:
        raise ValueError("Target outside public package")
    before = _read(public, path, 512 * 1024)
    node = _function(ast.parse(before), name)
    lines = before.splitlines(keepends=True)
    start, end = _body_start(node), node.end_lineno
    indent = re.match(r" *", lines[start])[0]
    function = textwrap.dedent("".join(lines[node.lineno - 1 : end]))
    if len(indent) <= node.col_offset or len(function) > 8000 or not before.endswith("\n"):
        raise ValueError("Expected a short space-indented function and newline-terminated source")
    description = (problem["description"] + "\n" + brief).strip()
    return Function(description, function, path, name, before, node)


def propose(
    public: Path,
    target: str,
    *,
    seed: int = 42,
    count: int = 4,
    adapter: Path | None = None,
    brief: str = "",
) -> list[str]:
    """Sample up to count unique diffs for 'package/file.py:Class.method', possibly none."""
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("count must be between 1 and 8")
    fn = prepare(public, target, brief=brief)
    options = {"adapter": adapter} if adapter is not None else {}
    patches = {}
    for text in _sample(fn.description, fn.function, seed, count, **options):
        try:
            patches[fn.patch(text)] = None
        except (ValueError, SyntaxError, RecursionError):
            continue
    return list(patches)
