"""Frozen settings for the standalone Jetson runtime.

These values replace the deployment YAML files from the development repository.
They are intentionally code-owned: this delivery is a fixed demo runtime, not a
configuration/build workspace.
"""

from __future__ import annotations

AXIS_KEYS = (
    "oiliness",
    "redness",
    "acne",
    "sensitivity",
    "pore",
    "pigment",
    "aging",
)

JETSON_RUNTIME_POLICY = {
    "contract_version": "jetson-runtime-policy-1.1.0",
    "server": {
        "host": "127.0.0.1",
        "port": 5000,
        "threads": 4,
        "max_request_bytes": 16384,
    },
    "camera": {
        "source": 0,
        "width": 1280,
        "height": 720,
        "fps": 30,
        "required_frames": 5,
        "capture_interval_seconds": 0.15,
        "capture_timeout_seconds": 8.0,
        "jpeg_quality": 82,
    },
    "photo": {
        "device_id": "jetson-webcam-0",
        "producer": "assets/skin/photo_producer.py",
        "preprocess": "assets/skin/skin_fullface_preprocess.py",
        "acne_model": "assets/models/acne_lds_fold0_fp16.engine",
        "dry_oily_model": (
            "assets/models/skin_type_resnet50_sm87_trt103_fp16.engine"
        ),
    },
    "facebeat": {
        "engine": "assets/models/facebeat_yolo26s_best_sm87_trt103_fp16.engine",
        "sha256": "700e257facbc01a33e3889c1d102368bf3962d29e415e9a4f914dca818884068",
    },
    "privacy": {
        "persist_frames": False,
        "persist_photo_payload": False,
        "persist_survey": False,
        "log_analysis_id": False,
        "log_health_answers": False,
    },
}

PHOTO_ADAPTER_POLICY = {
    "contract_version": "photo-adapter-1.0.0",
    "wire_contract_version": "jetson-photo-input-v1",
    "raw_schema_version": "1.0",
    "source": "jetson_photo_analysis",
    "model_version": (
        "sha256:8d7b6f875653706723581d3a391f9493e1e4d1a91b3b344ea2834a770a98d177"
    ),
    "producer": {
        "name": "photo_producer.py",
        "sha256": "0d5d07498f045dbc489f69e5bb8db5c2cd5da98e07ca0b9bf15a9dcdb38f99f0",
    },
    "preprocess": {
        "name": "skin_fullface_preprocess.py",
        "sha256": "8f4ad1b7614322b4663ffa769fdadee8b71b36649fd36960ed2ea005b6182029",
        "input_preprocessing": (
            "mediapipe_eye_alignment_natural_fullface_square_crop"
        ),
    },
    "models": {
        "acne": {
            "name": "acne_lds_fold0_fp16.engine",
            "sha256": "01ee414d58571afef26e841718d8c6b0d027197f49c7cbe99a13b468939b21e1",
        },
        "dry_oily": {
            "name": "skin_type_resnet50_sm87_trt103_fp16.engine",
            "sha256": "55359d1d3c2092307d3103814b99d40051f5efbaa8a2c123e7ce02518508b220",
        },
    },
    "oiliness": {
        "mapping_version": "oily-probability-proxy-1.0.0",
        "source": "photo.dry_oily.oily_probability",
    },
    "quality": {
        "policy_version": "photo-quality-input-1.0.0",
        "required_frames": 5,
        "threshold": 0.6,
        "allowed_reasons": [
            "blur",
            "underexposed",
            "overexposed",
            "face_too_small",
            "face_not_centered",
            "occluded",
            "unaligned",
            "insufficient_frames",
        ],
    },
    "acne": {
        "mapping_version": "acne-grade-demo-1.0.0",
        "probability_tolerance": 0.001,
        "grades": {
            0: {"name": "Grade 0", "description": "Mild", "score": 0.25},
            1: {"name": "Grade 1", "description": "Moderate", "score": 0.50},
            2: {"name": "Grade 2", "description": "Severe", "score": 0.75},
            3: {"name": "Grade 3", "description": "Very Severe", "score": 1.00},
        },
    },
}

PHOTO_QUALITY_POLICY = {
    "contract_version": "photo-quality-runtime-1.0.0",
    "policy_version": "photo-quality-input-1.0.0",
    "calibration_status": "uncalibrated_internal_demo",
    "required_frames": 5,
    "min_face_area_ratio": 0.08,
    "max_face_center_offset_ratio": 0.25,
    "min_laplacian_variance": 35.0,
    "min_mean_luminance": 45.0,
    "max_mean_luminance": 210.0,
    "dark_luminance_threshold": 20,
    "bright_luminance_threshold": 235,
    "max_dark_clip_fraction": 0.30,
    "max_bright_clip_fraction": 0.30,
    "pass_score": 1.0,
    "retake_score": 0.0,
    "reason_order": [
        "blur",
        "underexposed",
        "overexposed",
        "face_too_small",
        "face_not_centered",
        "occluded",
        "unaligned",
        "insufficient_frames",
    ],
}

SURVEY_POLICY = {
    "contract_version": "survey-contract-2.0.0",
    "wire_schema_version": "survey-response-2.0",
    "current_symptoms": {
        "none": {"recommendation_status": "ready"},
        "mild_irritation": {
            "recommendation_status": "ready",
            "warning": "mild_current_irritation",
        },
        "severe": {
            "recommendation_status": "blocked",
            "reason": "severe_current_symptoms",
        },
    },
    "reaction_history_scores": {
        "frequent": 1.0,
        "sometimes": 0.5,
        "rare": 0.0,
        "unknown": 0.5,
    },
    "avoid_groups": ["fragrance", "alcohol", "essential_oil", "acid"],
    "safety_flags": ["pregnant_or_nursing", "under_dermatological_care"],
    "routine_steps": {
        "toner": ["toner"],
        "serum": ["serum"],
        "moisturizer": ["moisturizer"],
        "all": [],
    },
    "budget_max": {
        "under_10000": 10000,
        "under_30000": 30000,
        "under_50000": 50000,
        "no_limit": None,
    },
    "habitual_context": {
        "post_cleanse_feel": [
            "whole_face_tight",
            "cheeks_tight",
            "comfortable",
            "unknown",
        ],
        "later_oiliness": [
            "almost_none",
            "t_zone",
            "whole_face",
            "comfortable_slight",
            "unknown",
        ],
        "exact_pairs": {
            "dry": ["whole_face_tight", "almost_none"],
            "normal": ["comfortable", "comfortable_slight"],
            "oily": ["comfortable", "whole_face"],
        },
    },
}

G5_POLICY = {
    "contract_version": "g5-recommender-policy-1.0.0",
    "top_n_total": 3,
    "all_routine_groups": ["toner", "serum", "moisturizer"],
    "selected_group_limit": 3,
    "max_per_brand": 1,
    "strict_budget": True,
    "allow_category_backfill": False,
    "tie_break": ["score_desc", "labeled_ratio_desc", "product_id_asc"],
    "explanation": {
        "allowed_review_statuses": ["source_checked"],
        "max_evidence_per_product": 3,
        "require_positive_contribution": True,
    },
}

OLLAMA_POLICY = {
    "contract_version": "ollama-explanation-policy-1.1.0",
    "endpoint": "http://127.0.0.1:11434/api/chat",
    "model": "gemma3:4b",
    "timeout_seconds": 20.0,
    "retries": 1,
    "temperature": 0,
    "num_ctx": 2048,
    "keep_alive": "5m",
    "max_evidence_per_product": 1,
    "template_ids": ["evidence_brief_with_limit_v1"],
}
