"""Baselines on the NLPCC dataset whose architecture differs from CIRCLE (see README, section 8, for the original repositories).

As in model.py, only the encoder configuration is loaded; the weights come from the released checkpoints. The architecture of
adam_smith is AdamSmith in multilabel.py.
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class Su0315(nn.Module):
    """su0315: BERT, pooled first token, linear layer."""

    def __init__(self, num_classes=19):
        """Encoder and classification layer."""
        super().__init__()
        self.bert = AutoModel.from_config(AutoConfig.from_pretrained("bert-base-uncased"))
        self.linear = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, ids, mask):
        """Class logits. The original system passes no attention mask to BERT, so the padding is not masked."""
        return self.linear(self.bert(input_ids=ids, attention_mask=torch.ones_like(mask)).pooler_output)


class Cocchieri(nn.Module):
    """cocchieri: RoBERTa, pooled first token, linear layer."""

    def __init__(self, num_classes=19):
        """Encoder (l1) and classification layer (l3), named as in the original repository."""
        super().__init__()
        self.l1 = AutoModel.from_config(AutoConfig.from_pretrained("roberta-base"))
        self.l3 = nn.Linear(self.l1.config.hidden_size, num_classes)

    def forward(self, ids, mask):
        """Class logits."""
        return self.l3(self.l1(input_ids=ids, attention_mask=mask).pooler_output)
