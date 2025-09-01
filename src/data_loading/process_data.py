from datasets import load_dataset
import pandas as pd
import json

def process_meetingbank():
    """Load and process MeetingBank dataset"""
    print("Loading MeetingBank dataset...")
    dataset = load_dataset("lytang/MeetingBank-transcript")
    
    # Extract only what we need and rename columns
    def process_split(split_data):
        processed = []
        for example in split_data:
            processed.append({
                'input': example['source'],      # Meeting transcript
                'output': example['reference'],  # Summary/agenda item
                'meeting_id': example['meeting_id']  # Keep for reference
            })
        return processed
    
    # Process all splits
    train_data = process_split(dataset['train'])
    val_data = process_split(dataset['validation'])
    test_data = process_split(dataset['test'])
    
    print(f"Processed data:")
    print(f"  Train: {len(train_data)} examples")
    print(f"  Validation: {len(val_data)} examples") 
    print(f"  Test: {len(test_data)} examples")
    
    # Save processed data
    with open('data/processed/train.json', 'w') as f:
        json.dump(train_data, f, indent=2)
    
    with open('data/processed/val.json', 'w') as f:
        json.dump(val_data, f, indent=2)
        
    with open('data/processed/test.json', 'w') as f:
        json.dump(test_data, f, indent=2)
    
    print("Saved processed data to data/processed/")
    
    return train_data, val_data, test_data

def show_samples(data, num_samples=2):
    """Show sample data"""
    print("\n=== Sample Examples ===")
    for i in range(min(num_samples, len(data))):
        print(f"\nExample {i+1}:")
        print(f"INPUT: {data[i]['input'][:200]}...")
        print(f"OUTPUT: {data[i]['output'][:200]}...")
        print("-" * 50)

if __name__ == "__main__":
    # Process the data
    train_data, val_data, test_data = process_meetingbank()
    
    # Show samples
    show_samples(train_data, 3)