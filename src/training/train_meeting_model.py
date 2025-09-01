import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import sys
import os
import time
from tqdm import tqdm

# Add the project root to Python path
import sys
import os
project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(project_root)

from src.models.meeting_tokenizer import FastMeetingTokenizer
from src.models.meeting_dataset import create_dataloaders  
from src.models.meeting_transformer import MeetingTransformer, create_padding_mask

class MeetingTrainer:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        
        self.model.to(device)
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.word2idx[tokenizer.PAD_TOKEN])
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Lower LR for stability
        
        # Track losses
        self.train_losses = []
        self.val_losses = []
        
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            src = batch['input_ids'].to(self.device)
            tgt = batch['output_ids'].to(self.device)
            
            # Prepare sequences
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Create masks
            tgt_seq_len = tgt_input.size(1)
            tgt_mask = self.model.generate_square_subsequent_mask(tgt_seq_len).to(self.device)
            
            src_padding_mask = create_padding_mask(src, self.tokenizer.word2idx[self.tokenizer.PAD_TOKEN]).to(self.device)
            tgt_padding_mask = create_padding_mask(tgt_input, self.tokenizer.word2idx[self.tokenizer.PAD_TOKEN]).to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(src, tgt_input,
                              tgt_mask=tgt_mask,
                              src_padding_mask=src_padding_mask,
                              tgt_padding_mask=tgt_padding_mask)
            
            # Calculate loss
            loss = self.criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)  # Gradient clipping
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                src = batch['input_ids'].to(self.device)
                tgt = batch['output_ids'].to(self.device)
                
                tgt_input = tgt[:, :-1]
                tgt_output = tgt[:, 1:]
                
                tgt_seq_len = tgt_input.size(1)
                tgt_mask = self.model.generate_square_subsequent_mask(tgt_seq_len).to(self.device)
                
                src_padding_mask = create_padding_mask(src, self.tokenizer.word2idx[self.tokenizer.PAD_TOKEN]).to(self.device)
                tgt_padding_mask = create_padding_mask(tgt_input, self.tokenizer.word2idx[self.tokenizer.PAD_TOKEN]).to(self.device)
                
                output = self.model(src, tgt_input,
                                  tgt_mask=tgt_mask,
                                  src_padding_mask=src_padding_mask,
                                  tgt_padding_mask=tgt_padding_mask)
                
                loss = self.criterion(output.reshape(-1, output.size(-1)), tgt_output.reshape(-1))
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(self, train_loader, val_loader, num_epochs):
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            train_loss = self.train_epoch(train_loader)
            val_loss = self.validate(val_loader)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f"checkpoints/meeting_model_epoch_{epoch+1}.pt")
        
        print("Training completed!")
    
    def save_checkpoint(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }, filepath)
        print(f"Checkpoint saved to {filepath}")

if __name__ == "__main__":
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = FastMeetingTokenizer.load('data/processed/fast_meeting_tokenizer.pkl')
    
    # Create dataloaders (smaller batch size and sequence length for memory)
    train_loader, val_loader, test_loader = create_dataloaders(tokenizer, batch_size=4, max_length=64)
    
    # Create model (smaller vocab to avoid memory issues)
    model = MeetingTransformer(
        vocab_size=tokenizer.vocab_size,  # Use full vocab size
        d_model=128,                      # Reduce model size instead
        nhead=4,                          # Reduce attention heads
        num_encoder_layers=2,
        num_decoder_layers=2,
        dim_feedforward=256               # Smaller feedforward)
    )
    
    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create trainer
    trainer = MeetingTrainer(model, tokenizer, device)
    
    # Start training (fewer epochs for initial test)
    trainer.train(train_loader, val_loader, num_epochs=10)