import torch
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.models.meeting_tokenizer import FastMeetingTokenizer
from src.models.meeting_transformer import MeetingTransformer

def load_trained_model(checkpoint_path, tokenizer):
    """Load the trained model from checkpoint"""
    model = MeetingTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256
    )
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model

def generate_summary(model, tokenizer, input_text, max_length=50, device='cpu'):
    """Generate summary for input text"""
    model.eval()
    
    # Encode input
    input_ids = tokenizer.encode(input_text, add_special_tokens=True)
    input_ids = torch.tensor(input_ids).unsqueeze(0).to(device)
    
    # Start with BOS token
    output_ids = [tokenizer.word2idx[tokenizer.BOS_TOKEN]]
    
    with torch.no_grad():
        for _ in range(max_length):
            tgt = torch.tensor([output_ids]).to(device)
            tgt_mask = model.generate_square_subsequent_mask(tgt.size(1)).to(device)
            
            output = model(input_ids, tgt, tgt_mask=tgt_mask)
            next_token = output[0, -1, :].argmax().item()
            
            if next_token == tokenizer.word2idx[tokenizer.EOS_TOKEN]:
                break
                
            output_ids.append(next_token)
    
    generated_text = tokenizer.decode(output_ids, remove_special_tokens=True)
    return generated_text

if __name__ == "__main__":
    # Load tokenizer and model
    tokenizer = FastMeetingTokenizer.load('data/processed/fast_meeting_tokenizer.pkl')
    model = load_trained_model('checkpoints/meeting_model_epoch_10.pt', tokenizer)
    
    # Test examples
    test_examples = [
        "Speaker 1: We need to discuss the budget allocation for the marketing department. The proposal is to increase funding by $50,000 for digital campaigns.",
        
        "Speaker 2: I recommend we approve the new hiring policy. This will help us recruit better candidates. Speaker 3: I agree, let's move forward with implementation.",
        
        "Speaker 1: The quarterly review shows we're behind schedule. We need action items to get back on track by next month."
    ]
    
    print("=== Testing Trained Meeting Summarization Model ===\n")
    
    for i, input_text in enumerate(test_examples, 1):
        print(f"Example {i}:")
        print(f"INPUT: {input_text}")
        
        generated = generate_summary(model, tokenizer, input_text)
        print(f"GENERATED SUMMARY: {generated}")
        print("-" * 80)