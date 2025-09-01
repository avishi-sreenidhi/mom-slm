import nltk
import re
import json
import pickle
from collections import Counter

# Download NLTK requirements (much faster than spaCy)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

class FastMeetingTokenizer:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self.vocab_size = 0
        
        # Essential tokens only
        self.PAD_TOKEN = '<PAD>'
        self.UNK_TOKEN = '<UNK>'
        self.BOS_TOKEN = '<BOS>'
        self.EOS_TOKEN = '<EOS>'
        self.SPEAKER_TOKEN = '<SPEAKER>'
    
    def preprocess_text(self, text):
        """Fast preprocessing without spaCy"""
        # Convert to lowercase
        text = text.lower()
        
        # Handle speaker labels
        text = re.sub(r'speaker (\d+):', '<SPEAKER>', text)
        
        # Handle money amounts
        text = re.sub(r'\$(\d+(?:,\d{3})*)', '<MONEY>', text)
        
        # Simple tokenization (much faster)
        tokens = text.split()
        
        # Basic cleaning
        cleaned_tokens = []
        for token in tokens:
            # Remove punctuation except useful ones
            token = re.sub(r'[^\w<>$-]', '', token)
            if token and len(token) > 1:
                cleaned_tokens.append(token)
        
        return cleaned_tokens
    
    def build_vocab(self, texts, min_freq=2):
        """Build vocabulary quickly"""
        print(f"Building vocabulary from {len(texts)} texts...")
        
        word_counts = Counter()
        
        # Process in batches for progress tracking
        batch_size = 1000
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
            
            for text in batch:
                tokens = self.preprocess_text(text)
                word_counts.update(tokens)
        
        print(f"Found {len(word_counts)} unique tokens")
        
        # Build vocabulary
        vocab = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN, self.SPEAKER_TOKEN]
        
        for word, count in word_counts.items():
            if count >= min_freq and word not in vocab:
                vocab.append(word)
        
        print(f"Final vocabulary size: {len(vocab)}")
        
        self.word2idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx2word = {idx: word for idx, word in enumerate(vocab)}
        self.vocab_size = len(vocab)
        
        return self.vocab_size
    
    def encode(self, text, add_special_tokens=True):
        """Encode text to indices"""
        tokens = self.preprocess_text(text)
        
        indices = []
        if add_special_tokens:
            indices.append(self.word2idx[self.BOS_TOKEN])
        
        for token in tokens:
            if token in self.word2idx:
                indices.append(self.word2idx[token])
            else:
                indices.append(self.word2idx[self.UNK_TOKEN])
        
        if add_special_tokens:
            indices.append(self.word2idx[self.EOS_TOKEN])
        
        return indices
    
    def decode(self, indices, remove_special_tokens=True):
        """Decode indices to text"""
        tokens = []
        for idx in indices:
            if idx in self.idx2word:
                token = self.idx2word[idx]
                if remove_special_tokens and token in [self.PAD_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]:
                    continue
                tokens.append(token)
        return ' '.join(tokens)
    
    def save(self, filepath):
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Tokenizer saved to {filepath}")
    
    @classmethod
    def load(cls, filepath):
        with open(filepath, 'rb') as f:
            tokenizer = pickle.load(f)
        print(f"Tokenizer loaded from {filepath}")
        return tokenizer

def build_fast_tokenizer():
    """Build tokenizer quickly"""
    with open('data/processed/train.json', 'r') as f:
        train_data = json.load(f)
    
    all_texts = []
    for example in train_data:
        all_texts.append(example['input'])
        all_texts.append(example['output'])
    
    tokenizer = FastMeetingTokenizer()
    tokenizer.build_vocab(all_texts, min_freq=2)
    tokenizer.save('data/processed/fast_meeting_tokenizer.pkl')
    
    return tokenizer

if __name__ == "__main__":
    tokenizer = build_fast_tokenizer()
    
    # Quick test
    test_text = "Speaker 1: The council recommends allocating $50,000 for the project."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    
    print(f"\nTest:")
    print(f"Original: {test_text}")
    print(f"Encoded: {encoded[:10]}...")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {tokenizer.vocab_size}")