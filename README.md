# Nepali-English Code-Switched Sentiment Analysis

This repository focuses on sentiment analysis for social media comments that mix Nepali and English (code-switched). It includes a data cleaning pipeline and a sentiment classification model using the XLM-RoBERta multilingual model.

## Files
- `Complete_data_Cleaning (1).ipynb`: A comprehensive text cleaning pipeline using the `NLPTextCleaner` class. It handles HTML removal, URL/email/mention removal, Unicode normalization, and character-level analysis (e.g., emoji detection).
- `Untitled18.ipynb`: A notebook for training and evaluating an XLM-RoBERta sentiment classifier. It includes data loading, stratified splitting, class weight computation for handling imbalanced data, and fine-tuning with a custom trainer.
- `merged_research_deduped.csv`: The primary dataset used for research, containing comments with their corresponding labels and metadata.

## Getting Started
1. Install the required dependencies (e.g., `pandas`, `transformers`, `torch`, `scikit-learn`, `evaluate`).
2. Run `Complete_data_Cleaning (1).ipynb` to preprocess your raw data.
3. Run `Untitled18.ipynb` to train the sentiment classification model on the cleaned data.
