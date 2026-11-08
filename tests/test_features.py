from src import config
from src.cleaning import clean_data
from src.features import build_preprocessor, split_data


def test_split_sizes(sample_df):
    X_train, X_test, y_train, y_test = split_data(clean_data(sample_df))
    assert len(X_train) == 16
    assert len(X_test) == 4
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)


def test_split_has_no_overlap(sample_df):
    X_train, X_test, _, _ = split_data(clean_data(sample_df))
    assert set(X_train.index).isdisjoint(set(X_test.index))


def test_split_keeps_both_classes_in_test(sample_df):
    _, _, _, y_test = split_data(clean_data(sample_df))
    assert set(y_test.unique()) == {0, 1}


def test_split_is_reproducible(sample_df):
    cleaned = clean_data(sample_df)
    first = split_data(cleaned)[1].index.tolist()
    second = split_data(cleaned)[1].index.tolist()
    assert first == second


def test_preprocessor_keeps_row_count(sample_df):
    cleaned = clean_data(sample_df)
    features = cleaned[config.FEATURE_COLUMNS]
    transformed = build_preprocessor().fit_transform(features)
    assert transformed.shape[0] == len(features)