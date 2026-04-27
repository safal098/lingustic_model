import re
from html import unescape
import unicodedata
import pandas as pd
from typing import Optional, List, Set
import string

class NLPTextCleaner:
    """
    Comprehensive text cleaning pipeline for NLP projects with character-level analysis.
    Handles HTML, special characters, normalization, and various text preprocessing tasks.

    Can process individual texts or entire DataFrames.
    """

    def __init__(self,
                 dataframe: Optional[pd.DataFrame] = None,
                 text_column: str = 'text',
                 remove_urls: bool = True,
                 remove_emails: bool = True,
                 remove_mentions: bool = True,
                 remove_hashtags: bool = False,
                 remove_numbers: bool = False,
                 remove_punctuation: bool = False,
                 normalize_unicode: bool = True,
                 lowercase: bool = True,
                 remove_extra_whitespace: bool = True,
                 min_word_length: int = 1,
                 allowed_chars: Optional[Set[str]] = None):
        """
        Initialize the text cleaner with configurable options.

        Args:
            dataframe: Optional DataFrame to process
            text_column: Column name containing text (if dataframe provided)
            remove_urls: Remove HTTP/HTTPS URLs
            remove_emails: Remove email addresses
            remove_mentions: Remove @mentions
            remove_hashtags: Remove #hashtags
            remove_numbers: Remove all numeric characters
            remove_punctuation: Remove all punctuation
            normalize_unicode: Normalize accented characters (ë → e)
            lowercase: Convert text to lowercase
            remove_extra_whitespace: Clean up multiple spaces/newlines
            min_word_length: Minimum word length to keep (1 = keep all)
            allowed_chars: Set of specific characters to allow (None = allow all)
        """
        # Store DataFrame and column info
        self.df = dataframe.copy() if dataframe is not None else None
        self.text_column = text_column

        # Store configuration
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_mentions = remove_mentions
        self.remove_hashtags = remove_hashtags
        self.remove_numbers = remove_numbers
        self.remove_punctuation = remove_punctuation
        self.normalize_unicode = normalize_unicode
        self.lowercase = lowercase
        self.remove_extra_whitespace = remove_extra_whitespace
        self.min_word_length = min_word_length
        self.allowed_chars = allowed_chars

        # Define character sets for analysis
        self.ascii_letters = set(string.ascii_letters)
        self.ascii_digits = set(string.digits)
        self.ascii_punctuation = set(string.punctuation)
        self.ascii_whitespace = set(string.whitespace)

    def detect_special_characters(self, text: str) -> dict:
        """
        Perform character-level tokenization and detect special characters.

        Returns:
            Dictionary with character analysis including counts and examples
        """
        if not isinstance(text, str):
            return {}

        char_analysis = {
            'total_chars': len(text),
            'letters': [],
            'digits': [],
            'punctuation': [],
            'whitespace': [],
            'special_chars': [],  # Non-ASCII or unusual characters
            'emojis': [],
            'control_chars': [],
            'unicode_chars': []
        }

        for char in text:
            # Basic ASCII categorization
            if char in self.ascii_letters:
                char_analysis['letters'].append(char)
            elif char in self.ascii_digits:
                char_analysis['digits'].append(char)
            elif char in self.ascii_punctuation:
                char_analysis['punctuation'].append(char)
            elif char in self.ascii_whitespace:
                char_analysis['whitespace'].append(char)
            else:
                # Detailed Unicode analysis
                category = unicodedata.category(char)

                # Control characters (Cc, Cf)
                if category.startswith('C'):
                    char_analysis['control_chars'].append((char, ord(char), category))
                # Emojis and symbols (So = Symbol, other)
                elif category in ['So', 'Sm', 'Sk', 'Sc']:
                    char_analysis['emojis'].append((char, ord(char), unicodedata.name(char, 'UNKNOWN')))
                # Other special/unicode characters
                else:
                    char_analysis['special_chars'].append((char, ord(char), category))

                char_analysis['unicode_chars'].append((char, ord(char)))

        # Add counts
        char_analysis['letter_count'] = len(char_analysis['letters'])
        char_analysis['digit_count'] = len(char_analysis['digits'])
        char_analysis['punctuation_count'] = len(char_analysis['punctuation'])
        char_analysis['special_char_count'] = len(char_analysis['special_chars'])
        char_analysis['emoji_count'] = len(char_analysis['emojis'])
        char_analysis['control_char_count'] = len(char_analysis['control_chars'])

        return char_analysis

    def remove_special_characters_by_category(self, text: str,
                                               keep_letters: bool = True,
                                               keep_digits: bool = True,
                                               keep_punctuation: bool = True,
                                               keep_whitespace: bool = True) -> str:
        """
        Remove characters based on Unicode categories with fine-grained control.
        """
        if not isinstance(text, str):
            return text

        cleaned_chars = []

        for char in text:
            # Check basic ASCII categories
            if keep_letters and char in self.ascii_letters:
                cleaned_chars.append(char)
            elif keep_digits and char in self.ascii_digits:
                cleaned_chars.append(char)
            elif keep_punctuation and char in self.ascii_punctuation:
                cleaned_chars.append(char)
            elif keep_whitespace and char in self.ascii_whitespace:
                cleaned_chars.append(char)
            elif not (char in self.ascii_letters or char in self.ascii_digits or
                     char in self.ascii_punctuation or char in self.ascii_whitespace):
                # Non-ASCII character - check if we should keep it
                category = unicodedata.category(char)

                # Keep letters from other languages if keep_letters is True
                if keep_letters and category.startswith('L'):
                    cleaned_chars.append(char)
                # Keep numbers from other scripts if keep_digits is True
                elif keep_digits and category.startswith('N'):
                    cleaned_chars.append(char)
                # Otherwise skip (removes emojis, control chars, special symbols)

        return ''.join(cleaned_chars)

    def clean_text(self, text: str) -> str:
        """
        Main cleaning function that applies all configured transformations.
        """
        if not isinstance(text, str):
            return ""

        # Step 1: Remove HTML/XML artifacts
        text = re.sub(r'<!--.*?-->|<[^>]*>|<!\[CDATA\[.*?\]\]>|<\?.*?\?>', '', text, flags=re.DOTALL)

        # Step 2: Decode HTML entities
        text = unescape(text)

        # Step 3: Remove URLs
        if self.remove_urls:
            text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
            text = re.sub(r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)

        # Step 4: Remove emails
        if self.remove_emails:
            text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '', text)

        # Step 5: Remove @mentions
        if self.remove_mentions:
            text = re.sub(r'@\w+', '', text)

        # Step 6: Remove #hashtags
        if self.remove_hashtags:
            text = re.sub(r'#\w+', '', text)

        # Step 7: Normalize Unicode (remove accents)
        if self.normalize_unicode:
            text = unicodedata.normalize('NFD', text)
            text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
            text = unicodedata.normalize('NFC', text)

        # Step 8: Remove numbers
        if self.remove_numbers:
            text = re.sub(r'\d+', '', text)

        # Step 9: Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))

        # Step 10: Character-level filtering (if allowed_chars specified)
        if self.allowed_chars is not None:
            text = ''.join(c for c in text if c in self.allowed_chars or c.isspace())

        # Step 11: Remove remaining special characters and control characters
        # Remove control characters and other problematic Unicode
        text = ''.join(c for c in text if unicodedata.category(c)[0] not in ['C', 'Z'] or c.isspace())

        # Step 12: Clean whitespace
        if self.remove_extra_whitespace:
            text = re.sub(r'\s+', ' ', text).strip()

        # Step 13: Filter by word length
        if self.min_word_length > 1:
            words = text.split()
            words = [w for w in words if len(w) >= self.min_word_length]
            text = ' '.join(words)

        # Step 14: Lowercase
        if self.lowercase:
            text = text.lower()

        return text

    def analyze_and_clean(self, text: str) -> dict:
        """
        Analyze text for special characters, then clean it.
        Returns both analysis and cleaned text.
        """
        analysis = self.detect_special_characters(text)
        cleaned = self.clean_text(text)

        return {
            'original': text,
            'cleaned': cleaned,
            'analysis': analysis,
            'removed_chars': len(text) - len(cleaned.replace(' ', ''))
        }

    def process_dataframe(
        self,
        new_column: str = 'clean_text',
        remove_empty: bool = True,
        add_analysis: bool = False,
        inplace: bool = False
    ) -> pd.DataFrame:
        """
        Process the DataFrame stored in the class instance.

        Args:
            new_column: Column name for cleaned text
            remove_empty: Remove rows with empty cleaned text
            add_analysis: Add character analysis columns
            inplace: Modify the internal DataFrame (True) or return new (False)

        Returns:
            Cleaned DataFrame
        """
        if self.df is None:
            raise ValueError("No DataFrame was provided during initialization")

        if self.text_column not in self.df.columns:
            raise ValueError(f"Column '{self.text_column}' not found in DataFrame")

        # Work on a copy unless inplace=True
        working_df = self.df if inplace else self.df.copy()

        # Apply cleaning
        working_df[new_column] = working_df[self.text_column].apply(self.clean_text)

        # Add analysis if requested
        if add_analysis:
            analyses = working_df[self.text_column].apply(self.detect_special_characters)
            working_df['char_count_original'] = analyses.apply(lambda x: x.get('total_chars', 0))
            working_df['char_count_cleaned'] = working_df[new_column].apply(len)
            working_df['special_char_count'] = analyses.apply(lambda x: x.get('special_char_count', 0))
            working_df['emoji_count'] = analyses.apply(lambda x: x.get('emoji_count', 0))
            working_df['control_char_count'] = analyses.apply(lambda x: x.get('control_char_count', 0))
            working_df['chars_removed'] = working_df['char_count_original'] - working_df['char_count_cleaned']

        # Remove empty rows
        if remove_empty:
            working_df = working_df[working_df[new_column].str.strip() != ""].copy()
            working_df = working_df[working_df[new_column].notna()].copy()
            working_df = working_df.reset_index(drop=True)

        # Update internal DataFrame if inplace
        if inplace:
            self.df = working_df

        return working_df

    def get_dataframe(self) -> pd.DataFrame:
        """
        Get the current DataFrame.
        """
        if self.df is None:
            raise ValueError("No DataFrame is stored in this instance")
        return self.df.copy()

    def set_dataframe(self, dataframe: pd.DataFrame, text_column: Optional[str] = None):
        """
        Set or update the DataFrame and optionally the text column.

        Args:
            dataframe: New DataFrame to process
            text_column: Optional new text column name
        """
        self.df = dataframe.copy()
        if text_column is not None:
            self.text_column = text_column

    def get_statistics(self) -> dict:
        """
        Get statistics about the stored DataFrame (before and after cleaning).
        Requires process_dataframe() to have been called.
        """
        if self.df is None:
            raise ValueError("No DataFrame is stored in this instance")

        stats = {
            'total_rows': len(self.df),
            'columns': list(self.df.columns)
        }

        # Add cleaning statistics if available
        if 'char_count_original' in self.df.columns:
            stats['avg_original_length'] = self.df['char_count_original'].mean()
            stats['avg_cleaned_length'] = self.df['char_count_cleaned'].mean()
            stats['total_chars_removed'] = self.df['chars_removed'].sum()
            stats['avg_chars_removed'] = self.df['chars_removed'].mean()

        if 'special_char_count' in self.df.columns:
            stats['total_special_chars'] = self.df['special_char_count'].sum()
            stats['total_emojis'] = self.df['emoji_count'].sum()
            stats['total_control_chars'] = self.df['control_char_count'].sum()

        return stats


def clean_dataframe(
    df: pd.DataFrame,
    text_column: str = 'text',
    new_column: str = 'clean_text',
    cleaner: Optional[NLPTextCleaner] = None,
    remove_empty: bool = True,
    add_analysis: bool = False
) -> pd.DataFrame:
    """
    Clean a DataFrame's text column with optional character analysis.

    Args:
        df: Input DataFrame
        text_column: Column name containing text to clean
        new_column: Column name for cleaned text
        cleaner: NLPTextCleaner instance (creates default if None)
        remove_empty: Remove rows with empty cleaned text
        add_analysis: Add character analysis columns

    Returns:
        Cleaned DataFrame
    """
    if cleaner is None:
        cleaner = NLPTextCleaner()

    df = df.copy()

    # Apply cleaning
    df[new_column] = df[text_column].apply(cleaner.clean_text)

    # Add analysis if requested
    if add_analysis:
        analyses = df[text_column].apply(cleaner.detect_special_characters)
        df['char_count_original'] = analyses.apply(lambda x: x.get('total_chars', 0))
        df['special_char_count'] = analyses.apply(lambda x: x.get('special_char_count', 0))
        df['emoji_count'] = analyses.apply(lambda x: x.get('emoji_count', 0))
        df['control_char_count'] = analyses.apply(lambda x: x.get('control_char_count', 0))

    # Remove empty rows
    if remove_empty:
        df = df[df[new_column].str.strip() != ""].copy()
        df = df[df[new_column].notna()].copy()
        df = df.reset_index(drop=True)

    return df
