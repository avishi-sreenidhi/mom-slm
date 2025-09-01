# Meeting Minutes Summarization SLM

A Small Language Model for automated meeting transcript summarization built from scratch using PyTorch.

## Overview
- **Model Size**: 12.3M parameters
- **Architecture**: Transformer encoder-decoder
- **Dataset**: MeetingBank (5,169 meeting transcripts)
- **Training Time**: ~17 minutes on CPU

## Quick Start
```bash
# Clone repository
git clone https://github.com/yourusername/meeting-minutes-slm.git
cd meeting-minutes-slm

# Install dependencies
pip install -r requirements.txt

# Download and process data
python src/data_loading/process_data.py

# Train model
python src/training/train_meeting_model.py

# Test model
python src/evaluation/test_meeting_model.py