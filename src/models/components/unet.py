import torch
import torch.nn as nn
import torch.nn.functional as F

from .resnet import ResBlock2D


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super(DoubleConv, self).__init__()
        # note: bias=false for the batchnorm step!
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )
    def forward(self, inputs):
        x = self.conv(inputs)
        return x


class EncoderBlock(nn.Module):
    def __init__(self, in_c, out_c, resblock_depth, allow_leadtime, forecast_steps, mlp_hidden_dim):
        super().__init__()
        self.conv = DoubleConv(in_c, out_c)
        self.resblocks = nn.ModuleList([
            ResBlock2D(out_c, out_c, 
                       allow_leadtime=allow_leadtime,
                       forecast_steps=forecast_steps,
                       mlp_hidden_dim=mlp_hidden_dim)
            for _ in range(resblock_depth)
        ])
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, inputs, lead_time=None):
        x = self.conv(inputs)
        for resblock in self.resblocks:
            x = resblock(x, lead_time)
        p = self.pool(x)
        return x, p


class SENet(nn.Module):
    def __init__(self, in_channel, reduction_ratio=2):
        super(SENet, self).__init__()
        self.globalAvgPool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_features=in_channel, out_features=round(in_channel/reduction_ratio))
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_features=round(in_channel/reduction_ratio), out_features=in_channel)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_orig = x.clone()
        x = self.globalAvgPool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.sigmoid(x)
        x = x.view(x.size(0), x.size(1), 1, 1)
        return x * x_orig
    

class DecoderBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_c, out_c, kernel_size=2, stride=2, padding=0)
        self.senet = SENet(out_c*2, reduction_ratio=4)
        self.conv = DoubleConv(out_c*2, out_c)
        
    def forward(self, inputs, skip):
        x = self.up(inputs)
        # Fix padding mismatch
        diffY = skip.size()[2] - x.size()[2]
        diffX = skip.size()[3] - x.size()[3]

        x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2],mode='reflect')
        
        x = torch.cat([x, skip], axis=1)
        x = self.senet(x)
        x = self.conv(x)
        return x
    

class DownscalingUnet(nn.Module):
    def __init__(self,
                 in_ch=1, 
                 out_ch=1,
                 features=[64,128,256,512],
                 resblock_depth=2,
                 allow_leadtime=False, 
                 forecast_steps=None,
                 mlp_hidden_dim=256
                ):
        super().__init__()

        # Encoder
        self.e1 = EncoderBlock(in_ch, features[0], resblock_depth, allow_leadtime, forecast_steps, mlp_hidden_dim)
        self.e2 = EncoderBlock(features[0], features[1], resblock_depth, allow_leadtime, forecast_steps, mlp_hidden_dim)
        self.e3 = EncoderBlock(features[1], features[2], resblock_depth, allow_leadtime, forecast_steps, mlp_hidden_dim)
        self.e4 = EncoderBlock(features[2], features[3], resblock_depth, allow_leadtime, forecast_steps, mlp_hidden_dim)         
        
        # Bottleneck
        self.b = DoubleConv(features[3], features[3]*2) 
        self.bres = nn.ModuleList([
            ResBlock2D(features[3]*2, features[3]*2, allow_leadtime=allow_leadtime, forecast_steps=forecast_steps, mlp_hidden_dim=mlp_hidden_dim)  
            for _ in range(resblock_depth)
        ])
        
        # Decoder
        self.d1 = DecoderBlock(features[3]*2, features[3])
        self.d2 = DecoderBlock(features[3], features[2])
        self.d3 = DecoderBlock(features[2], features[1])
        self.d4 = DecoderBlock(features[1], features[0])         

        self.outputs = nn.Conv2d(features[0], out_ch, kernel_size=1, padding=0)
    
    def forward(self, x, lead_time):
        """ Encoder """
        # note: ss are for the skip connections!
        #       ps are results of an encoder block!
        s1, p1 = self.e1(x, lead_time)
        s2, p2 = self.e2(p1, lead_time)
        s3, p3 = self.e3(p2, lead_time)
        s4, p4 = self.e4(p3, lead_time)
        """ Bottleneck """
        b = self.b(p4)
        for resblock in self.bres:
            b = resblock(b, lead_time)
        """ Decoder """
        d1 = self.d1(b, s4)
        d2 = self.d2(d1, s3)
        d3 = self.d3(d2, s2)
        d4 = self.d4(d3, s1)
        """ Classifier """
        outputs = self.outputs(d4)
        return outputs
    
