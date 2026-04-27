import pandas as pd

LABEL_MAP = {'negative': 0, 'neutral': 1, 'positive': 2}
ID2LABEL  = {v: k for k, v in LABEL_MAP.items()}

def load_and_filter(
    path: str,
    view: str = 'holistic',
    min_sent_conf: float = 0.7,
    min_comment_len: int = 5,
    max_comment_len: int = 500,
    seed: int = 42
) -> pd.DataFrame:
    """
    Load the dataset and apply expert filtering for sentiment analysis.
    """
    df = pd.read_csv(path)

    # Shuffle raw data immediately to remove systematic alphabetical sorting bias
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    # Label standardisation
    if 'llm_sentiment' in df.columns:
        df['label'] = df['llm_sentiment'].str.lower().str.strip().map(LABEL_MAP)
    else:
        # Fallback to 'sentiment' if 'llm_sentiment' is missing
        df['label'] = df['sentiment'].str.lower().str.strip().map(LABEL_MAP)

    # Drop rows with ambiguous / noisy labels
    df = df[df['label'].notna()].copy()

    # Confidence filter (primary noise gate)
    # Check if confidence columns exist
    conf_cols = ['sentiment_conf', 'llm_confidence']
    for col in conf_cols:
        if col in df.columns:
            df = df[df[col] >= min_sent_conf].copy()

    # Comment length filters
    comment_col = 'comment' if 'comment' in df.columns else 'text'
    if comment_col in df.columns:
        df['comment_len'] = df[comment_col].astype(str).str.len()
        df = df[(df['comment_len'] >= min_comment_len) & (df['comment_len'] <= max_comment_len)].copy()

    # View filtering (code-switched, monolingual, or holistic)
    cs_col = 'is_codeswitched' if 'is_codeswitched' in df.columns else 'is_code_switched'
    if cs_col in df.columns:
        if view == 'cs_only':
            df = df[df[cs_col] == 1]
        elif view == 'monolingual':
            df = df[df[cs_col] == 0]

    df = df.reset_index(drop=True)
    print(f"Loaded and filtered data for '{view}' view. Shape: {df.shape}")
    if not df.empty:
        print(df['label'].value_counts(normalize=True).mul(100).round(2).astype(str) + '%')
    return df
