from pathlib import Path

import pytest

import ai_scientist.perform_icbinb_writeup as icbinb

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_TEX_V1 = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "Valid draft v1.\n"
    "\\end{document}"
)
VALID_TEX_V2 = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "Valid draft v2.\n"
    "\\end{document}"
)
BROKEN_TEX = (
    "\\documentclass{article}\n"
    "\\begin{document}\n"
    "BROKEN_LATEX \\undefinedcommand{\n"
    "\\end{document}"
)


def _wrap_latex(tex: str) -> str:
    return f"```latex\n{tex}\n```"


def _fake_compile_if_valid(cwd, pdf_file, timeout=30):
    tex = (Path(cwd) / "template.tex").read_text(encoding="utf-8")
    if "BROKEN_LATEX" not in tex:
        Path(pdf_file).write_bytes(f"PDF:{tex}".encode())


@pytest.fixture
def project_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(REPO_ROOT)
    base = tmp_path / "idea_sample"
    base.mkdir()
    (base / "idea.md").write_text("# Idea\nTest idea.\n", encoding="utf-8")
    return base


def _patch_common_dependencies(
    monkeypatch: pytest.MonkeyPatch,
    llm_responses,
    compile_fn,
):
    responses = iter(llm_responses)

    def fake_get_response_from_llm(*args, **kwargs):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item, [{"role": "assistant", "content": item}]

    monkeypatch.setattr(icbinb, "create_client", lambda model: (object(), model))
    monkeypatch.setattr(icbinb, "create_vlm_client", lambda model: (object(), model))
    monkeypatch.setattr(icbinb, "get_response_from_llm", fake_get_response_from_llm)
    monkeypatch.setattr(icbinb, "compile_latex", compile_fn)
    monkeypatch.setattr(
        icbinb, "perform_imgs_cap_ref_review", lambda *args, **kwargs: {}
    )
    monkeypatch.setattr(
        icbinb,
        "detect_duplicate_figures",
        lambda *args, **kwargs: "No duplicates found",
    )
    monkeypatch.setattr(
        icbinb,
        "perform_imgs_cap_ref_review_selection",
        lambda *args, **kwargs: {},
    )
    monkeypatch.setattr(
        icbinb,
        "get_reflection_page_info",
        lambda pdf, limit: "Page info ok.",
    )
    monkeypatch.setattr(icbinb, "run_chktex", lambda path: "")


@pytest.mark.parametrize(
    "final_response",
    [
        "No further edits needed.",
        _wrap_latex(VALID_TEX_V2),
    ],
)
def test_returns_true_when_final_reflection_has_no_block_or_no_changes(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    final_response: str,
):
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            _wrap_latex(VALID_TEX_V2),
            "I am done",
            final_response,
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    final_pdf = project_dir / f"{project_dir.name}_reflection_final_page_limit.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection_pdf.exists()
    assert not final_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V2
    assert reflection_pdf.read_bytes() == f"PDF:{VALID_TEX_V2}".encode()


def test_restores_template_tex_when_final_compile_fails_after_valid_pdf(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            _wrap_latex(VALID_TEX_V2),
            "I am done",
            _wrap_latex(BROKEN_TEX),
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    final_pdf = project_dir / f"{project_dir.name}_reflection_final_page_limit.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection_pdf.exists()
    assert not final_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V2
    assert reflection_pdf.read_bytes() == f"PDF:{VALID_TEX_V2}".encode()


def test_restores_template_tex_and_pdf_when_mid_reflection_compile_fails(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            _wrap_latex(BROKEN_TEX),
            "I am done",
            "No changes needed.",
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V1
    assert reflection_pdf.read_bytes() == f"PDF:{VALID_TEX_V1}".encode()


@pytest.mark.parametrize(
    "attempt2_response",
    [
        "Missing latex fence entirely.",
        RuntimeError("transient LLM failure"),
    ],
)
def test_retry_preserves_prior_valid_pdf_and_tex_when_retry_fails_early(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    attempt2_response,
):
    # Attempt 1 produces a valid final reflection PDF and matching template.tex.
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            "No changes",
            _wrap_latex(VALID_TEX_V2),
        ],
        compile_fn=_fake_compile_if_valid,
    )
    ok_attempt1 = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )
    assert ok_attempt1 is True

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    final_pdf = project_dir / f"{project_dir.name}_reflection_final_page_limit.pdf"
    tex_path = project_dir / "latex" / "template.tex"
    expected_reflection_bytes = reflection_pdf.read_bytes()
    expected_final_bytes = final_pdf.read_bytes()
    expected_tex = tex_path.read_text(encoding="utf-8")

    # Attempt 2 fails early before compiling any new PDF.
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[attempt2_response],
        compile_fn=_fake_compile_if_valid,
    )
    ok_attempt2 = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    assert ok_attempt2 is False
    assert reflection_pdf.exists()
    assert reflection_pdf.read_bytes() == expected_reflection_bytes
    assert final_pdf.exists()
    assert final_pdf.read_bytes() == expected_final_bytes
    assert tex_path.read_text(encoding="utf-8") == expected_tex
    assert list(project_dir.glob(".writeup_backup_*")) == []


def test_returns_false_when_no_valid_pdf_is_ever_produced(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    def always_fail_compile(cwd, pdf_file, timeout=30):
        return None

    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            _wrap_latex(VALID_TEX_V2),
            "I am done",
            _wrap_latex(VALID_TEX_V2),
        ],
        compile_fn=always_fail_compile,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    assert ok is False
    assert list(project_dir.glob("*.pdf")) == []


def test_late_exception_after_valid_pdf_returns_true_and_preserves_artifacts(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            "No changes",
            RuntimeError("rate limit during final page limit step"),
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V1


def test_no_writing_compiles_blank_template_and_preserves_prior_artifacts_on_failure(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[],
        compile_fn=_fake_compile_if_valid,
    )

    ok_first = icbinb.perform_writeup(
        base_folder=str(project_dir),
        no_writing=True,
    )
    base_pdf = project_dir / f"{project_dir.name}.pdf"
    tex_path = project_dir / "latex" / "template.tex"
    assert ok_first is True
    assert base_pdf.exists()
    expected_pdf = base_pdf.read_bytes()
    expected_tex = tex_path.read_text(encoding="utf-8")

    def failing_compile(cwd, pdf_file, timeout=30):
        return None

    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[],
        compile_fn=failing_compile,
    )
    ok_retry = icbinb.perform_writeup(
        base_folder=str(project_dir),
        no_writing=True,
    )

    assert ok_retry is False
    assert base_pdf.exists()
    assert base_pdf.read_bytes() == expected_pdf
    assert tex_path.read_text(encoding="utf-8") == expected_tex


def test_zero_reflections_compiles_base_pdf_and_handles_final_page_limit(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            "No further edits needed.",
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=0,
        page_limit=4,
    )

    base_pdf = project_dir / f"{project_dir.name}.pdf"
    final_pdf = project_dir / f"{project_dir.name}_reflection_final_page_limit.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert base_pdf.exists()
    assert not final_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V1
    assert base_pdf.read_bytes() == f"PDF:{VALID_TEX_V1}".encode()


def test_compile_latex_exception_restores_previous_pdf_and_template_tex(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    call_count = 0

    def compile_then_raise(cwd, pdf_file, timeout=30):
        nonlocal call_count
        call_count += 1
        if call_count >= 2:
            raise RuntimeError("simulated pdflatex crash")
        _fake_compile_if_valid(cwd, pdf_file, timeout=timeout)

    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            _wrap_latex(VALID_TEX_V2),
        ],
        compile_fn=compile_then_raise,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V1
    assert reflection_pdf.read_bytes() == f"PDF:{VALID_TEX_V1}".encode()


def test_retry_success_replaces_stale_prior_reflection_pdfs(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    # Attempt 1 produces reflection1 and final_page_limit PDFs.
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            "No changes",
            _wrap_latex(VALID_TEX_V2),
        ],
        compile_fn=_fake_compile_if_valid,
    )
    ok_attempt1 = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )
    assert ok_attempt1 is True

    # Attempt 2 succeeds on reflection1 and skips final_page_limit changes.
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V2),
            "No changes",
            "No further edits needed.",
        ],
        compile_fn=_fake_compile_if_valid,
    )
    ok_attempt2 = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    stale_final_pdf = (
        project_dir / f"{project_dir.name}_reflection_final_page_limit.pdf"
    )
    tex_path = project_dir / "latex" / "template.tex"

    assert ok_attempt2 is True
    assert reflection_pdf.exists()
    assert reflection_pdf.read_bytes() == f"PDF:{VALID_TEX_V2}".encode()
    assert not stale_final_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == VALID_TEX_V2
    assert list(project_dir.glob(".writeup_backup_*")) == []


def test_multi_reflection_preserves_prior_reflection_when_second_edit_fails(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    valid_tex_v3 = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "Valid draft v3.\n"
        "\\end{document}"
    )
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(VALID_TEX_V1),
            _wrap_latex(VALID_TEX_V2),
            _wrap_latex(valid_tex_v3),
            _wrap_latex(BROKEN_TEX),
            "I am done",
            "No further edits needed.",
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=2,
        page_limit=4,
    )

    reflection1_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    reflection2_pdf = project_dir / f"{project_dir.name}_reflection2.pdf"
    final_pdf = project_dir / f"{project_dir.name}_reflection_final_page_limit.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection1_pdf.exists()
    assert reflection2_pdf.exists()
    assert not final_pdf.exists()
    assert reflection2_pdf.read_bytes() == f"PDF:{valid_tex_v3}".encode()
    assert tex_path.read_text(encoding="utf-8") == valid_tex_v3


def test_non_ascii_latex_roundtrips_without_encoding_error(
    project_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    non_ascii_v1 = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "Valid draft v1 — é.\n"
        "\\end{document}"
    )
    non_ascii_v2 = (
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "Valid draft v2 — café.\n"
        "\\end{document}"
    )
    _patch_common_dependencies(
        monkeypatch,
        llm_responses=[
            _wrap_latex(non_ascii_v1),
            _wrap_latex(non_ascii_v2),
            "I am done",
            "No further edits needed.",
        ],
        compile_fn=_fake_compile_if_valid,
    )

    ok = icbinb.perform_writeup(
        base_folder=str(project_dir),
        citations_text="@book{goodfellow2016deep, title={Deep learning}}",
        n_writeup_reflections=1,
        page_limit=4,
    )

    reflection_pdf = project_dir / f"{project_dir.name}_reflection1.pdf"
    tex_path = project_dir / "latex" / "template.tex"

    assert ok is True
    assert reflection_pdf.exists()
    assert tex_path.read_text(encoding="utf-8") == non_ascii_v2
    assert reflection_pdf.read_bytes() == f"PDF:{non_ascii_v2}".encode()
