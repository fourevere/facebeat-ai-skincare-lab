"""Fast checks for the browser-only LUMI shell and its privacy boundary."""

from pathlib import Path

from cosmetic.web import create_app

WEB = Path(__file__).parents[1] / "src" / "cosmetic" / "web"
TEMPLATE = WEB / "templates" / "index.html"
STATIC = WEB / "static"


def test_lumi_shell_renders_canonical_states_and_assets() -> None:
    app = create_app()
    app.config.update(TESTING=True)
    with app.test_client() as client:
        response = client.get("/")

    html = response.get_data(as_text=True)
    assert response.status_code == 200
    assert {"home", "capture", "skin-rx", "analyzing", "message", "result", "pet-home"} <= {
        value.split('"', 1)[0] for value in html.split('data-screen="')[1:]
    }
    linked = (
        "css/style.css", "css/extra.css", "css/game_v3.css", "app.css",
        "css/final_polish.css", "js/app.js", "js/pet_v3.js", "js/skinrx.js",
    )
    for path in linked:
        assert (STATIC / path).is_file()
        assert f"/static/{path}" in html
    for font in ("Maplestory_Light.woff2", "Maplestory_Bold.woff2"):
        assert (STATIC / "fonts" / font).is_file()
        assert f'../fonts/{font}' in (STATIC / "css" / "style.css").read_text(encoding="utf-8")
    assert len(list((STATIC / "img" / "pet").rglob("*.png"))) == 10
    assert not (STATIC / "js" / "pet.js").exists()


def test_scripts_use_only_canonical_analysis_and_server_camera() -> None:
    app_js = (STATIC / "js" / "app.js").read_text(encoding="utf-8")
    pet_js = (STATIC / "js" / "pet_v3.js").read_text(encoding="utf-8")
    combined = TEMPLATE.read_text(encoding="utf-8") + app_js + pet_js

    for required in ("/api/health", "/api/camera/stream", "/api/analyze", "/api/chat"):
        assert required in combined
    assert "/api/explanation/follow-up" in app_js
    for question in ("why_recommended", "evidence_detail", "limitations", "price_observed"):
        assert f'data-question-id="{question}"' in app_js
    assert 'fetch("/api/face-yoga/predict",{method:"POST"})' in pet_js
    assert 'petAsset("img/pet/egg/move.png")' in pet_js
    assert '"/static/img/pet/' not in pet_js
    assert 'ANALYSIS_STEPS' in app_js and 'updateAnalysisProgress' in app_js
    for forbidden in (
        "?sample=1", "/video_feed", "getUserMedia", "FormData",
        "toBlob", "analysis_id", "products.json", "static/captures",
    ):
        assert forbidden not in combined
    for status in ("ready", "retake", "blocked", "no_candidates", "error", "busy"):
        assert status in app_js
    assert 'id="main-nav"' not in combined
    assert combined.count("data-open-ai-chat") == 3


def test_skinrx_builds_only_survey_response_v2_q0_to_q7() -> None:
    script = (STATIC / "js" / "skinrx.js").read_text(encoding="utf-8")
    for question in (f'{{ id: "Q{index}"' for index in range(8)):
        assert question in script
    assert 'id: "Q8"' not in script
    for field in (
        "current_symptoms", "reaction_history", "avoid_groups", "safety_status",
        "routine_step", "budget", "post_cleanse_feel", "later_oiliness",
    ):
        assert f"{field}: sxAnswers.{field}" in script
    assert 'schema_version: "survey-response-2.0"' in script
