from datasets import load_dataset
import json
import random

def load_meetingbank():
    """Load MeetingBank dataset"""
    print("Loading MeetingBank dataset...")
    dataset = load_dataset("lytang/MeetingBank-transcript")
    
    print(f"Dataset splits: {dataset.keys()}")
    print(f"Train examples: {len(dataset['train'])}")
    print(f"Validation examples: {len(dataset['validation'])}")
    print(f"Test examples: {len(dataset['test'])}")
    
    return dataset

def explore_sample(dataset, sample_idx=0):
    """Explore a sample from the dataset"""
    sample = dataset["train"][sample_idx]
    
    print(f"\n=== Sample {sample_idx} ===")
    print(f"Available keys: {sample.keys()}")
    
    # Print all the actual data to see what we have
    for key, value in sample.items():
        print(f"\n{key}:")
        if isinstance(value, str):
            if len(value) > 200:
                print(f"{value[:200]}...")
            else:
                print(value)
        else:
            print(value)

if __name__ == "__main__":
    # Load dataset
    dataset = load_meetingbank()
    
    # Explore first sample to understand structure
    explore_sample(dataset, 0)