import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_length=128):
        super().__init__()
        
        pe = torch.zeros(max_seq_length, d_model)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class MeetingTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_encoder_layers=3, 
                 num_decoder_layers=3, dim_feedforward=512, max_seq_length=128):
        super().__init__()
        
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_seq_length)
        
        # Transformer
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            batch_first=False
        )
        
        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        self.init_weights()
    
    def init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.output_projection.bias.data.zero_()
        self.output_projection.weight.data.uniform_(-initrange, initrange)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None, 
                memory_mask=None, src_padding_mask=None, 
                tgt_padding_mask=None, memory_key_padding_mask=None):
        
        # Convert to seq_len first format
        src = src.transpose(0, 1)
        tgt = tgt.transpose(0, 1)
        
        # Embeddings
        src = self.embedding(src) * math.sqrt(self.d_model)
        tgt = self.embedding(tgt) * math.sqrt(self.d_model)
        
        src = self.pos_encoder(src)
        tgt = self.pos_encoder(tgt)
        
        # Transformer
        output = self.transformer(
            src, tgt, src_mask, tgt_mask, memory_mask,
            src_padding_mask, tgt_padding_mask, memory_key_padding_mask
        )
        
        # Project to vocabulary
        output = self.output_projection(output)
        
        # Back to batch first
        output = output.transpose(0, 1)
        
        return output
    
    def generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

def create_padding_mask(seq, pad_idx):
    return (seq == pad_idx)

if __name__ == "__main__":
    from meeting_tokenizer import FastMeetingTokenizer
    
    # Load tokenizer
    tokenizer = FastMeetingTokenizer.load('data/processed/fast_meeting_tokenizer.pkl')
    
    # Create model - NOTE: Using smaller vocab to avoid memory issues
    model = MeetingTransformer(
        vocab_size=min(tokenizer.vocab_size, 10000),  # Limit vocab size
        d_model=256,
        nhead=8,
        num_encoder_layers=2,  # Smaller model
        num_decoder_layers=2
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    batch_size, seq_len = 4, 64  # Smaller sequences
    src = torch.randint(0, min(tokenizer.vocab_size, 10000), (batch_size, seq_len))
    tgt = torch.randint(0, min(tokenizer.vocab_size, 10000), (batch_size, seq_len))
    
    tgt_mask = model.generate_square_subsequent_mask(seq_len)
    output = model(src, tgt[:, :-1], tgt_mask=tgt_mask[:-1, :-1])
    
    print(f"Output shape: {output.shape}")