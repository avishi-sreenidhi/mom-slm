import json
import torch
from torch.utils.data import Dataset, DataLoader
from .meeting_tokenizer import FastMeetingTokenizer
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

class MeetingDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load data
        with open(data_path, 'r') as f:
            self.data = json.load(f)
        
        print(f"Loaded {len(self.data)} examples from {data_path}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        example = self.data[idx]
        
        # Encode input and output
        input_ids = self.tokenizer.encode(example['input'], add_special_tokens=True)
        output_ids = self.tokenizer.encode(example['output'], add_special_tokens=True)
        
        # Pad or truncate
        input_ids = self.pad_sequence(input_ids, self.max_length)
        output_ids = self.pad_sequence(output_ids, self.max_length)
        
        return {
            'input_ids': torch.tensor(input_ids, dtype=torch.long),
            'output_ids': torch.tensor(output_ids, dtype=torch.long),
            'input_text': example['input'],
            'output_text': example['output']
        }
    
    def pad_sequence(self, sequence, max_length):
        """Pad or truncate sequence to max_length"""
        pad_id = self.tokenizer.word2idx[self.tokenizer.PAD_TOKEN]
        
        if len(sequence) > max_length:
            return sequence[:max_length]
        else:
            return sequence + [pad_id] * (max_length - len(sequence))

def create_dataloaders(tokenizer, batch_size=8, max_length=128):
    """Create train, val, test dataloaders"""
    
    train_dataset = MeetingDataset('data/processed/train.json', tokenizer, max_length)
    val_dataset = MeetingDataset('data/processed/val.json', tokenizer, max_length)
    test_dataset = MeetingDataset('data/processed/test.json', tokenizer, max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Load tokenizer
    tokenizer = FastMeetingTokenizer.load('data/processed/fast_meeting_tokenizer.pkl')
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(tokenizer, batch_size=4)
    
    # Test one batch
    batch = next(iter(train_loader))
    print("Batch keys:", batch.keys())
    print("Input shape:", batch['input_ids'].shape)
    print("Output shape:", batch['output_ids'].shape)
    
    # Show one example
    print(f"\nExample:")
    print(f"Input text: {batch['input_text'][0][:100]}...")
    print(f"Output text: {batch['output_text'][0][:100]}...")
    print(f"Input tokens: {batch['input_ids'][0][:10]}")