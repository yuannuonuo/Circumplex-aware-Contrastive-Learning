"""CIRCLE: encoder, classification head, projection head, and the training objective of the paper."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from .values import NUM_CLASSES


class ValueClassifier(nn.Module):
    """Shared encoder with a classification head and a projection head.

    Only the configuration of the encoder is loaded; all weights come from the released checkpoint.
    """

    def __init__(self, encoder_name, num_classes=NUM_CLASSES, proj_dim=128, dropout=0.1):
        """Build the encoder from its configuration and add the two heads."""
        super().__init__()
        # Encoder, classification head (h -> 19 values)
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(encoder_name))
        h = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(h, num_classes)
        self.proj = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, proj_dim))  # used by the contrastive loss only

    def encode(self, input_ids, attention_mask):
        """Mean of the token states, without padding."""
        # Final-layer token states, averaged over the tokens that are not padding
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def forward(self, input_ids, attention_mask, return_proj=False):
        """Class logits; with return_proj also the L2-normalized projection z."""
        h = self.encode(input_ids, attention_mask)
        logits = self.classifier(self.dropout(h))
        return (logits, F.normalize(self.proj(h), dim=-1)) if return_proj else logits


def soft_label_ce(logits, targets, labels, class_weight):
    """Class-balanced cross-entropy with soft targets (circular soft labels)."""
    # Cross-entropy of each instance, multiplied by the weight of its true value
    loss = -(targets * F.log_softmax(logits, dim=-1)).sum(-1)
    return (loss * class_weight[labels]).mean()


def supcon_loss(z, labels, temperature=0.05):
    """Supervised contrastive loss. Contrastive responses have the label -1 and serve only as negatives."""
    # Similarity of all pairs divided by the temperature; subtracting the row maximum keeps exp() stable
    sim = z @ z.t() / temperature
    sim = sim - sim.max(dim=1, keepdim=True)[0].detach()
    # Every sample except the anchor itself
    others = ~torch.eye(len(z), dtype=torch.bool, device=z.device)
    # Log-probability of each pair, normalized over all other samples in the batch
    log_prob = sim - torch.log((torch.exp(sim) * others).sum(1, keepdim=True) + 1e-12)
    # Positives share the value of the anchor; contrastive responses are never positives
    positive = (labels[:, None] == labels[None, :]) & (labels[:, None] != -1) & others
    # Average over the positives of each anchor, then over the anchors that have a positive
    n = positive.sum(1)
    if not (n > 0).any():
        return z.new_tensor(0.0)
    return -((positive * log_prob).sum(1)[n > 0] / n[n > 0]).mean()


def circle_loss(logits, z, z_contrastive, labels, soft_labels, class_weight, lam=0.3, temperature=0.05):
    """L = L_soft^bal + lambda * L_SupCon, with the contrastive responses as additional negatives."""
    # Append the contrastive responses with the label -1, so that they enter only the denominator
    all_z = torch.cat([z, z_contrastive])
    all_labels = torch.cat([labels, labels.new_full((len(z_contrastive),), -1)])
    return soft_label_ce(logits, soft_labels[labels], labels, class_weight) + lam * supcon_loss(all_z, all_labels, temperature)
