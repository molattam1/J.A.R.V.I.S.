from transformers import pipeline

# Initialize the summarizer once outside the function
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")


def summarize_log(file_path, summary_ratio=0.25, min_tokens=30):
    """
    Summarize the content of a text file.

    Args:
        file_path (str): Path to the text file to summarize
        summary_ratio (float): Ratio of summary length to original text
        min_tokens (int): Minimum number of tokens in the summary

    Returns:
        str: Summarized text
    """
    try:
        # Read the text from the file
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()

        # Calculate max_length based on word count
        words = text.split()
        word_count = len(words)

        # Skip summarization if text is very short
        if word_count < 100:
            return text

        # Calculate max and min lengths with safeguards
        max_length = max(int(word_count * summary_ratio), min_tokens)
        min_length = max(int(max_length * 0.5), min_tokens // 2)

        # Generate summary
        summary = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True
        )

        # Return the summary text
        if summary and len(summary) > 0:
            return summary[0]['summary_text']
        else:
            return "Unable to generate summary."

    except Exception as e:
        print(f"Error summarizing log: {str(e)}")
        return f"Summarization failed: {str(e)}"