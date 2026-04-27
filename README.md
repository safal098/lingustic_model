# Nepali-English Code-Switched Sentiment Analysis

This repository contains tools and datasets for sentiment analysis of Nepali-English code-switched text. It was originally developed to process social media comments (e.g., YouTube) and classify them into positive, neutral, or negative sentiments.

## Project Structure

- `src/`: Core Python logic.
  - `text_cleaner.py`: A robust cleaning pipeline for multilingual text (handles HTML, URLs, emojis, and Unicode normalization).
- `merged_research_deduped.csv`: A sample dataset of 2,000+ comments with LLM-generated sentiment labels and confidence scores.
- `Complete_data_Cleaning (1).ipynb`: Original notebook for data cleaning.
- `Untitled18.ipynb`: Original notebook for training the XLM-RoBERta model.

## Features

- **Advanced Text Cleaning**: Specialized handling for code-switched text, preserving meaningful characters while removing noise.
- **Sentiment Classification**: XLM-RoBERta model fine-tuned for Nepali-English datasets.
- **Confidence Filtering**: Logic to filter out low-confidence labels from LLM-labeled data to improve training quality.

## Getting Started

### Prerequisites

- Python 3.8+
- pandas
- torch
- transformers
- scikit-learn

### Usage

#### Text Cleaning

You can use the `NLPTextCleaner` class in `src/text_cleaner.py` to clean your data:

```python
from src.text_cleaner import NLPTextCleaner
import pandas as pd

df = pd.read_csv('your_data.csv')
cleaner = NLPTextCleaner(dataframe=df, text_column='text')
cleaned_df = cleaner.process_dataframe()
```

## Dataset Details

The provided `merged_research_deduped.csv` includes:
- `comment`: The raw text.
- `llm_sentiment`: Sentiment label assigned by an LLM.
- `sentiment_conf`: Confidence score for the sentiment label.
- `is_code_switched`: Boolean indicating if the text contains multiple languages.
