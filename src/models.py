"""Models: (B) small CNN from scratch, (A) ResNet18 with a 2-output head, (C) KNN on frozen ResNet18 features."""
import torch
import torch.nn as nn
import torchvision


# ===== B: small CNN from scratch =====
def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256), conv_block(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pooling
        self.fc = nn.Linear(256, 2)          # (x, y)

    def forward(self, x):
        x = self.pool(self.features(x)).flatten(1)
        return self.fc(x)


# ===== A: ResNet18 =====
def resnet18_regressor(pretrained=True):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    model.fc = nn.Linear(512, 2)  # replace the 1000-class head by (x, y)
    return model


# ===== C: KNN on frozen ResNet18 features =====
def resnet18_features():
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Identity()  # output = the 512 features before the head
    return model.eval()


@torch.no_grad()
def extract_features(model, loader, device):
    model.to(device).eval()
    feats = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
    return feats / feats.norm(dim=1, keepdim=True)  # L2-normalise: dot product = cosine similarity


def knn_predict(train_feats, train_xy, query_feats, k, same_point=None):
    """Average position of the k most similar training photos.
    same_point: optional (n_query, n_train) bool mask of neighbours to ignore (the query's own standing point)."""
    sim = query_feats @ train_feats.T
    if same_point is not None:
        sim[same_point] = -float("inf")
    idx = sim.topk(k, dim=1).indices
    return train_xy[idx].mean(dim=1)
