"""Regression tests for Ogun Coding Bot upgrades (SWE-Fix, Cleanup, HTML Security, UE5 C++, Godot 4)."""

from __future__ import annotations

from ogun.coding.loop import CodingLoop, LoopConfig
from ogun.coding.repo_map import RepoMap
from ogun.core.types import Message
from ogun.core.workspace import DEFAULT_EXCLUDES, Workspace
from ogun.reasoning.interpreter import wants_answer


class _NoopLLM:
    def chat(self, messages, temperature=0.2):
        return ""


def test_workspace_excludes_unreal_and_godot_cache_dirs():
    for d in ("Binaries", "Intermediate", "Saved", "DerivedDataCache", ".godot", ".import", ".mono"):
        assert d in DEFAULT_EXCLUDES


def test_wants_answer_handles_leading_filename_and_semicolon_edits():
    assert not wants_answer("summarize.py crashes on real user CSV files; make it handle BOM and skip malformed rows.")
    assert not wants_answer("explain_log.py throws KeyError; fix it.")
    assert wants_answer("summarize what summarize.py does")
    assert wants_answer("What does a decorator do?")


def test_repo_map_indexes_gdscript_classes_signals_and_functions(tmp_path):
    (tmp_path / "player.gd").write_text(
        'class_name PlayerController\nextends CharacterBody3D\nsignal health_changed(val: float)\n'
        'const WEAPON = preload("res://scripts/weapon.gd")\n'
        'func _physics_process(delta: float) -> void:\n    pass\n',
        encoding="utf-8",
    )
    rm = RepoMap(Workspace(tmp_path))
    idx = rm.refresh()["player.gd"]
    assert idx.language == "gdscript"
    names = {s.name for s in idx.symbols}
    assert {"PlayerController", "health_changed", "_physics_process"} <= names
    assert "CharacterBody3D" in idx.imports or "weapon" in idx.imports


def test_verify_unreal_cpp_catches_generated_h_order_and_missing_doreplifetime(tmp_path):
    (tmp_path / "Health.h").write_text(
        '#pragma once\n#include "CoreMinimal.h"\n#include "Health.generated.h"\n#include "Components/ActorComponent.h"\n'
        'UCLASS()\nclass UHealth : public UActorComponent {\n    GENERATED_BODY()\n'
        '    UPROPERTY(ReplicatedUsing=OnRep_Health)\n    float Health;\n};\n',
        encoding="utf-8",
    )
    (tmp_path / "Health.cpp").write_text('#include "Health.h"\n', encoding="utf-8")
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, auto_tests=False, self_test=False))
    rep = loop.verify(["Health.h", "Health.cpp"])
    assert not rep.ok
    assert ".generated.h" in rep.output
    assert "OnRep_Health" in rep.output
    assert "DOREPLIFETIME" in rep.output

    # Valid UE5 header + cpp passes cleanly
    (tmp_path / "Health.h").write_text(
        '#pragma once\n#include "CoreMinimal.h"\n#include "Components/ActorComponent.h"\n#include "Health.generated.h"\n'
        'UCLASS()\nclass UHealth : public UActorComponent {\n    GENERATED_BODY()\n'
        '    UPROPERTY(ReplicatedUsing=OnRep_Health)\n    float Health;\n'
        '    UFUNCTION()\n    void OnRep_Health();\n};\n',
        encoding="utf-8",
    )
    (tmp_path / "Health.cpp").write_text(
        '#include "Health.h"\n#include "Net/UnrealNetwork.h"\n'
        'void UHealth::GetLifetimeReplicatedProps(TArray<FLifetimeProperty>& OutLifetimeProps) const {\n'
        '    DOREPLIFETIME(UHealth, Health);\n}\n',
        encoding="utf-8",
    )
    assert loop.verify(["Health.h", "Health.cpp"]).ok


def test_verify_gdscript_blocks_godot3_legacy_syntax(tmp_path):
    (tmp_path / "project.godot").write_text('config_version=5\n', encoding="utf-8")
    (tmp_path / "bad.gd").write_text('extends Node\nexport(int) var hp = 10\n', encoding="utf-8")
    (tmp_path / "good.gd").write_text('extends Node\n@export var hp: int = 10\n', encoding="utf-8")
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, auto_tests=False, self_test=False))
    assert not loop.verify(["bad.gd"]).ok
    assert loop.verify(["good.gd"]).ok


def test_html_verifier_blocks_innerhtml_and_plaintext_vault(tmp_path):
    bad = '<html><body><div id="out"></div><script>document.getElementById("out").innerHTML = "x"; localStorage.setItem("vault", "secret");</script></body></html>'
    (tmp_path / "bad.html").write_text(bad, encoding="utf-8")
    good = '<html><body><div id="out"></div><script>const k = crypto.subtle; document.getElementById("out").textContent = "ok"; localStorage.setItem("vault", "enc");</script></body></html>'
    (tmp_path / "good.html").write_text(good, encoding="utf-8")
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, auto_tests=False, self_test=False))
    rep_bad = loop.verify(["bad.html"])
    assert not rep_bad.ok and "innerHTML" in rep_bad.output and "crypto.subtle" in rep_bad.output
    assert loop.verify(["good.html"]).ok


def test_ask_falls_back_to_think_false_on_empty_reasoning_reply(tmp_path):
    class _EmptyThenGoodLLM:
        def __init__(self):
            self.think = True
            self.max_think_chars = 99999
            self.seen_think: list[bool] = []

        def chat(self, messages, temperature=0.2):
            self.seen_think.append(self.think)
            return "" if self.think else "fixed reply"

    llm = _EmptyThenGoodLLM()
    loop = CodingLoop(llm, Workspace(tmp_path), LoopConfig(stream=False))
    out = loop._ask([Message("user", "fix bug")], 0.2, 1)
    assert out == "fixed reply"
    assert llm.seen_think == [True, False]
    assert llm.think is True


def test_verify_unreal_cpp_requires_unreal_network_header_from_cpp_side(tmp_path):
    (tmp_path / "Recoil.h").write_text(
        '#pragma once\n#include "CoreMinimal.h"\n#include "Recoil.generated.h"\n'
        'UCLASS()\nclass URecoil : public UActorComponent {\n    GENERATED_BODY()\n'
        '    UPROPERTY(ReplicatedUsing=OnRep_Shot)\n    int32 Shot;\n'
        '    UFUNCTION()\n    void OnRep_Shot();\n};\n',
        encoding="utf-8",
    )
    # Missing Net/UnrealNetwork.h when verifying ONLY the .cpp file
    (tmp_path / "Recoil.cpp").write_text(
        '#include "Recoil.h"\n'
        'void URecoil::GetLifetimeReplicatedProps(TArray<FLifetimeProperty>& OutLifetimeProps) const {\n'
        '    DOREPLIFETIME(URecoil, Shot);\n}\n',
        encoding="utf-8",
    )
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, auto_tests=False, self_test=False))
    rep = loop.verify(["Recoil.cpp"])
    assert not rep.ok
    assert "Net/UnrealNetwork.h" in rep.output


def test_verify_gdscript_lists_all_offending_lines_and_skips_comments(tmp_path):
    (tmp_path / "project.godot").write_text("config_version=5\n", encoding="utf-8")
    (tmp_path / "quest.gd").write_text(
        "extends Node\n"
        "# comment mentioning emit_signal(\"ignored\") should be skipped\n"
        "func a() -> void:\n"
        "    emit_signal(\"started\")\n"
        "func b() -> void:\n"
        "    emit_signal(\"finished\", 1)\n",
        encoding="utf-8",
    )
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False, auto_tests=False, self_test=False))
    rep = loop.verify(["quest.gd"])
    assert not rep.ok
    assert "line 4:" in rep.output and "line 6:" in rep.output
    assert "line 2:" not in rep.output


def test_guidance_injects_ue5_and_godot4_notes_only_when_relevant(tmp_path):
    loop = CodingLoop(_NoopLLM(), Workspace(tmp_path), LoopConfig(stream=False))
    py_sections = dict(loop._guidance(None, [], "", "fix parser bug in parser.py"))
    assert "Unreal Engine 5 C++ rules" not in py_sections
    assert "Godot 4 GDScript rules" not in py_sections

    ue_sections = dict(loop._guidance(None, [], "", "create a UE5 UActorComponent weapon recoil system"))
    assert "Unreal Engine 5 C++ rules" in ue_sections
    assert "Godot 4 GDScript rules" not in ue_sections

    gd_sections = dict(loop._guidance(None, [], "", "build a Godot 4 GDScript quest manager"))
    assert "Godot 4 GDScript rules" in gd_sections
    assert "Unreal Engine 5 C++ rules" not in gd_sections


def test_is_short_request_covers_17_word_vague_bug_report():
    from ogun.coding import prompts
    assert prompts.is_short_request(
        "our python job queue drops tasks if a worker crashes mid-job and loops forever on poison pills"
    )


def test_beam_backtracking_does_not_revert_repair_to_review_rejected_attempt(tmp_path):
    from ogun.coding import prompts

    (tmp_path / "app.py").write_text("def val():\n    return 1\n", encoding="utf-8")
    seen_attempt3_files: list[str] = []

    class _SeqLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, temperature=0.2):
            sys_p = messages[0].content
            if sys_p == prompts.REQUIREMENT_CHECK_SYSTEM:
                return "1. NOT MET: val() still returns 2 instead of 42"
            self.n += 1
            if self.n == 1:
                return "app.py\n<<<<<<< SEARCH\n    return 1\n=======\n    return 2\n>>>>>>> REPLACE"
            if self.n == 2:
                # Repair has the real fix (42) plus a minor syntax snag
                return "app.py\n<<<<<<< SEARCH\n    return 2\n=======\n    return 42 +\n>>>>>>> REPLACE"
            seen_attempt3_files.append(messages[1].content)
            # Attempt 3 must see `return 42 +` (Attempt 2), NOT reverted `return 2` (Attempt 1)!
            return "app.py\n<<<<<<< SEARCH\n    return 42 +\n=======\n    return 42\n>>>>>>> REPLACE"

    cfg = LoopConfig(
        max_attempts=3,
        stream=False,
        use_ruff=False,
        use_typecheck=False,
        auto_tests=False,
        self_test=False,
        requirement_check=True,
        second_look=False,
        beam_width=2,
        mode="single",
    )
    out = CodingLoop(_SeqLLM(), Workspace(tmp_path), cfg).run(
        "Update val() in app.py so that it returns exactly 42 and passes every requirement cleanly."
    )
    assert out.success
    assert "return 42" in (tmp_path / "app.py").read_text(encoding="utf-8")
    assert seen_attempt3_files and "return 42 +" in seen_attempt3_files[0]


def test_repro_first_drives_repair_and_cleans_up_temp_test(tmp_path):
    from ogun.coding import prompts

    (tmp_path / "calc.py").write_text("def double(x: int) -> int:\n    return x\n", encoding="utf-8")

    class _ReproLLM:
        def __init__(self):
            self.n = 0

        def chat(self, messages, temperature=0.2):
            sys_p = messages[0].content
            if sys_p == prompts.REPRO_TEST_SYSTEM:
                return "```python\nfrom calc import double\ndef test_double():\n    assert double(5) == 10\n```"
            self.n += 1
            if self.n == 1:
                return "calc.py\n<<<<<<< SEARCH\n    return x\n=======\n    return x + 1\n>>>>>>> REPLACE"
            return "calc.py\n<<<<<<< SEARCH\n    return x + 1\n=======\n    return x * 2\n>>>>>>> REPLACE"

    cfg = LoopConfig(
        max_attempts=3,
        stream=False,
        use_ruff=False,
        use_typecheck=False,
        auto_tests=True,
        self_test=False,
        repro_first=True,
        requirement_check=False,
        second_look=False,
        mode="single",
    )
    out = CodingLoop(_ReproLLM(), Workspace(tmp_path), cfg).run("fix double in calc.py so it doubles the number")
    assert out.success and out.attempts == 2
    assert "return x * 2" in (tmp_path / "calc.py").read_text(encoding="utf-8")
    assert not (tmp_path / "tests" / "test_ogun_repro.py").exists()


def test_repro_first_rejects_hallucinated_api_attribute_error(tmp_path):
    from ogun.coding import prompts

    (tmp_path / "svc.py").write_text("class Svc:\n    def run(self):\n        return 1\n", encoding="utf-8")

    class _HallucinatingReproLLM:
        def chat(self, messages, temperature=0.2):
            if messages[0].content == prompts.REPRO_TEST_SYSTEM:
                return "```python\nfrom svc import Svc\ndef test_x():\n    assert Svc().nonexistent_method() == 2\n```"
            return "svc.py\n<<<<<<< SEARCH\n        return 1\n=======\n        return 2\n>>>>>>> REPLACE"

    cfg = LoopConfig(
        max_attempts=2, stream=False, use_ruff=False, use_typecheck=False,
        auto_tests=True, self_test=False, repro_first=True,
        requirement_check=False, second_look=False, mode="single",
    )
    out = CodingLoop(_HallucinatingReproLLM(), Workspace(tmp_path), cfg).run("fix run in svc.py to return 2")
    assert out.success and out.attempts == 1
    assert not (tmp_path / "tests" / "test_ogun_repro.py").exists()
