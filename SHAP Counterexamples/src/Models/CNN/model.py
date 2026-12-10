import torch
from torch import nn

### 256 pixel Image CNN
class ShapeCNN(nn.Module):
    def __init__(self):
        super().__init__()

        ### Feature Extraction
        self.features = nn.Sequential(
            ### First Convolutional Layer (Batch,1,256,256) -> (Batch,16,128,128)
            nn.Conv2d(1,16,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            ### Second Convolutional Layer (Batch,16,128,128) -> (Batch,32,64,64)
            nn.Conv2d(16,32,kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            ### Pooling Layer (Batch,32,64,64) -> (Batch,32,4,4)
            nn.AdaptiveAvgPool2d((4,4))
        )

        ### Linear Layer Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(), # -> (batch, 512)
            nn.Linear(512,64),
            nn.ReLU(),
            nn.Linear(64,1)
        )
    
    def forward(self,x):
        extracted_features = self.features(x)
        output = self.classifier(extracted_features)
        return output