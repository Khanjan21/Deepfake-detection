"""
Deepfake Detection - Model Architecture
ResNeXt-50 + LSTM based model for video classification
"""

import torch
import torch.nn as nn
import torchvision.models as models


class Model(nn.Module):
    """
    Combined ResNeXt-50 and LSTM model for deepfake detection
    
    Architecture:
    1. ResNeXt-50 for spatial feature extraction from frames
    2. Sequential layer to aggregate features
    3. LSTM for temporal modeling
    4. Fully connected layers for classification
    """
    
    def __init__(self, num_classes=2, latent_dim=2048, lstm_layers=1, 
                 hidden_dim=2048, bidirectional=False):
        super(Model, self).__init__()
        
        # ResNeXt-50 backbone for feature extraction
        model = models.resnext50_32x4d(pretrained=True)
        
        # Remove the final classification layer
        self.model = nn.Sequential(*list(model.children())[:-2])
        
        # Adaptive pooling to get fixed size output
        self.model_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # LSTM for temporal modeling
        self.lstm = nn.LSTM(
            latent_dim,
            hidden_dim,
            lstm_layers,
            bidirectional=bidirectional
        )
        
        # Dropout for regularization
        self.dp = nn.Dropout(0.4)
        
        # Calculate LSTM output dimension
        self.lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Fully connected layer for classification
        self.linear1 = nn.Linear(self.lstm_output_dim, num_classes)
        
        # Average pooling for final output
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, num_frames, channels, height, width)
        
        Returns:
            hidden: LSTM hidden states
            out: Classification output
        """
        batch_size, seq_length, c, h, w = x.shape
        
        # Process each frame through ResNeXt
        # Reshape to (batch_size * seq_length, c, h, w)
        x = x.view(batch_size * seq_length, c, h, w)
        
        # Extract features with ResNeXt
        cnn_features = self.model(x)  # Shape: (batch_size * seq_length, 2048, 4, 4)
        
        # Apply adaptive average pooling
        cnn_features = self.model_avg_pool(cnn_features)  # Shape: (batch_size * seq_length, 2048, 1, 1)
        
        # Reshape for LSTM input
        cnn_features = cnn_features.view(batch_size, seq_length, 2048)  # (batch_size, seq_length, 2048)
        
        # Transpose for LSTM (seq_length, batch_size, features)
        cnn_features = cnn_features.transpose(0, 1)
        
        # LSTM processing
        self.lstm.flatten_parameters()
        lstm_out, (hidden, _) = self.lstm(cnn_features)
        
        # Use the last hidden state
        if isinstance(hidden, tuple):
            hidden = hidden[0]
        
        # Get output from last LSTM layer
        out = hidden[-1]  # Shape: (batch_size, hidden_dim)
        
        # Apply dropout
        out = self.dp(out)
        
        # Classification
        out = self.linear1(out)  # Shape: (batch_size, num_classes)
        
        return hidden, out


def create_model(num_classes=2, pretrained=True):
    """
    Create and initialize the deepfake detection model
    
    Args:
        num_classes: Number of output classes (2 for fake/real)
        pretrained: Whether to use pretrained ResNeXt weights
    
    Returns:
        Initialized model
    """
    model = Model(num_classes=num_classes)
    
    if torch.cuda.is_available():
        model = model.cuda()
        print("Model moved to GPU")
    
    return model


def print_model_summary(model):
    """Print model architecture summary"""
    print("=" * 70)
    print("MODEL ARCHITECTURE SUMMARY")
    print("=" * 70)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print("=" * 70)
    print("\nModel Structure:")
    print(model)
    print("=" * 70)


if __name__ == "__main__":
    # Test model creation
    print("Creating deepfake detection model...")
    model = create_model(num_classes=2)
    print_model_summary(model)
    
    # Test forward pass with dummy data
    batch_size = 2
    num_frames = 20
    channels = 3
    height = 112
    width = 112
    
    dummy_input = torch.randn(batch_size, num_frames, channels, height, width)
    
    if torch.cuda.is_available():
        dummy_input = dummy_input.cuda()
    
    print("\nTesting forward pass...")
    print(f"Input shape: {dummy_input.shape}")
    
    with torch.no_grad():
        hidden, output = model(dummy_input)
        print(f"Output shape: {output.shape}")
        print(f"Hidden shape: {hidden.shape}")
    
    print("\nModel test successful!")
