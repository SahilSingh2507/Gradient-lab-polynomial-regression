"""End-to-end Streamlit AppTest smoke tests verifying app launch and interactive flows."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest


def test_app_boots_and_renders_overview() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    assert not at.exception
    assert any("Gradient Lab Overview" in m.value for m in at.markdown)


def test_app_gd_studio_step_run_and_experiment_save() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()
    at.radio[0].set_value("Gradient Descent Studio").run()
    assert not at.exception

    step_btn = [b for b in at.button if b.label == "Step (+1 Iter)"][0]
    step_btn.click().run()
    assert not at.exception

    run_btn = [b for b in at.button if b.label == "Run Complete GD"][0]
    run_btn.click().run()
    assert not at.exception

    save_btn = [b for b in at.button if b.label == "Save to Experiments"][0]
    save_btn.click().run()
    assert not at.exception

    at.radio[0].set_value("Experiments").run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_app_optimizer_comparison_and_other_pages() -> None:
    at = AppTest.from_file("app.py", default_timeout=20)
    at.run()

    at.radio[0].set_value("Data Explorer").run()
    assert not at.exception

    at.radio[0].set_value("Regression & Poly Lab").run()
    assert not at.exception
    cmp_poly_btn = [b for b in at.button if b.label == "Compare Polynomial Degrees"][0]
    cmp_poly_btn.click().run()
    assert not at.exception

    at.radio[0].set_value("Optimizer Comparison").run()
    assert not at.exception
    cmp_btn = [b for b in at.button if b.label == "Run All 4 Optimizers"][0]
    cmp_btn.click().run()
    assert not at.exception

    at.radio[0].set_value("Theory Lab").run()
    assert not at.exception
