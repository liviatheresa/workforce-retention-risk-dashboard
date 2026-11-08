import pytest

from src.exceptions import ModelError
from src.models import build_models, load_model, save_model


def test_four_models_are_built():
    assert len(build_models()) == 4


def test_loading_missing_model_raises(tmp_path):
    with pytest.raises(ModelError, match="not found"):
        load_model(tmp_path / "nothing.joblib")


def test_save_and_load_round_trip(tmp_path, trained_model, sample_df):
    from src import config
    from src.cleaning import clean_data

    path = tmp_path / "model.joblib"
    save_model(trained_model, path)
    loaded = load_model(path)
    features = clean_data(sample_df)[config.FEATURE_COLUMNS]
    assert (
        loaded.predict_proba(features)[:, 1].round(6).tolist()
        == trained_model.predict_proba(features)[:, 1].round(6).tolist()
    )