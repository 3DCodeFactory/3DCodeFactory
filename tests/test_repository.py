"""Public repository language, schema, link, and prompt hygiene checks."""
import json
import re
from pathlib import Path
from code3dfactory.config import Config

ROOT = Path(__file__).resolve().parents[1]


def test_bundled_workflow_text_is_english():
    directories = ["src", "scripts", "configs", "assets", "tests", "examples", "docs"]
    files = [ROOT / "README.md", ROOT / ".env.example", ROOT / "pyproject.toml"]
    suffixes = {".py", ".md", ".toml", ".json", ".jsonl", ".tex", ".txt", ".mmd"}
    for name in directories:
        files.extend(p for p in (ROOT / name).rglob("*") if p.is_file() and p.suffix in suffixes)
    han = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
    for path in files:
        assert not han.search(path.read_text()), f"Unexpected Chinese text in {path.relative_to(ROOT)}"


def test_no_internal_proprietary_tokens():
    forbidden = re.compile(
        r"\b(?:dots_" + r"function_call|br" + r"Def|br" + r"Func|br" + r"defform|br" + r"funcs|br" + r"father)\b",
        re.IGNORECASE,
    )
    suffixes = {".py", ".md", ".toml", ".json", ".jsonl", ".txt", ".mmd"}
    for path in sorted(ROOT.rglob("*")):
        if ".git" in path.parts or ".venv" in path.parts or ".pytest_cache" in path.parts:
            continue
        if path.is_file() and path.suffix in suffixes:
            assert not forbidden.search(path.read_text()), f"Proprietary token in {path.relative_to(ROOT)}"


def test_prompts_have_no_leaked_latex_macros():
    leaked = re.compile(r"\\(?:psec|textbf|ref|S\d)|vs\.\\")
    for path in sorted((ROOT / "assets/prompts").glob("*.txt")):
        text = path.read_text()
        assert not leaked.search(text), f"Leaked LaTeX command in {path.name}"
    assert "D10L04" not in (ROOT / "assets/prompts/P01.txt").read_text()


def test_config_schema_and_paper_manifest_links():
    schema = json.loads((ROOT / "configs/schema.json").read_text())
    assert schema == Config.model_json_schema()
    manifest = json.loads((ROOT / "assets/paper/manifest.json").read_text())
    assert (ROOT / manifest["paper_pdf"]).is_file()
    link_re = re.compile(r"\]\(([^)#]+)")
    for doc in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for target in link_re.findall(doc.read_text()):
            if target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (doc.parent / target).resolve()
            assert resolved.exists(), f"Broken local link {target} in {doc.relative_to(ROOT)}"
