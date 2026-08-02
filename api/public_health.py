from datetime import datetime, timezone


def _safe_size(value):
    try:
        return len(value)
    except (TypeError, AttributeError):
        return None


def build_public_health(model, vectorizer, label_encoder):
    model_ready = model is not None and vectorizer is not None

    encoded_classes = getattr(label_encoder, "classes_", None)
    model_classes = getattr(model, "classes_", None)
    class_count = _safe_size(encoded_classes) or _safe_size(model_classes)

    vocabulary = getattr(vectorizer, "vocabulary_", None)
    feature_count = _safe_size(vocabulary)

    return {
        "status": "healthy" if model_ready else "degraded",
        "service": "classifai",
        "checkedAt": datetime.now(timezone.utc).isoformat(),
        "model": {
            "ready": model_ready,
            "estimator": type(model).__name__ if model is not None else None,
            "classCount": class_count,
            "featureCount": feature_count,
            "labelMappingReady": label_encoder is not None,
        },
        "evaluation": {
            "humanValidated": False,
            "note": "Production readiness only; model quality requires a human-labeled benchmark.",
        },
    }
