"""Models for Value FULCRA (11 values, each -1/0/+1) and SemEval-2023 Task 4 (20 values, each present/absent).

CIRCLE keeps its architecture and changes only the output layer. The compared systems are re-implemented as single models.
As in model.py, only the encoder configuration is loaded; the weights come from the released checkpoints.
"""
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification

DEBERTA, ROBERTA = "microsoft/deberta-v3-base", "roberta-large"


def load_encoder(name, **options):
    """Encoder with the architecture of the given pretrained model."""
    return AutoModel.from_config(AutoConfig.from_pretrained(name, **options))


def mean_pool(states, mask):
    """Mean of the token states, without padding."""
    mask = mask.unsqueeze(-1).float()
    return (states * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class CircleMultiLabel(nn.Module):
    """CIRCLE with one output per value and state: 11 x 3 for Value FULCRA, 20 x 2 for SemEval."""

    def __init__(self, encoder_name, num_values, num_states, proj_dim=128):
        """Encoder, classification head, and the projection head that is used only in training."""
        super().__init__()
        self.shape = (num_values, num_states)
        self.encoder = load_encoder(encoder_name)
        h = self.encoder.config.hidden_size
        self.classifier = nn.Linear(h, num_values * num_states)
        self.proj = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, proj_dim))

    def forward(self, ids, mask):
        """Logits of shape (batch, values, states)."""
        h = mean_pool(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state, mask)
        return self.classifier(h).view(-1, *self.shape)


class PAI(nn.Module):
    """PAI: RoBERTa-large, first token, linear layer."""

    def __init__(self, num_values=20):
        """Encoder and classification layer."""
        super().__init__()
        self.encoder = load_encoder(ROBERTA)
        self.multi_label_weight = nn.Linear(self.encoder.config.hidden_size, num_values)

    def forward(self, ids, mask):
        """One logit per value."""
        return self.multi_label_weight(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])


class ArthurCaplan(nn.Module):
    """Arthur-Caplan: RoBERTa-large, weighted sum of the 24 layers, attention pooling."""

    def __init__(self, num_values=20):
        """Encoder, layer weights, attention over the tokens, classification layer."""
        super().__init__()
        self.roberta = load_encoder(ROBERTA, output_hidden_states=True, layer_norm_eps=1e-7)
        h = self.roberta.config.hidden_size
        self.layer_weights = nn.Parameter(torch.zeros(24))
        self.attention = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1), nn.Softmax(dim=1))
        self.cls = nn.Sequential(nn.Linear(h, num_values))

    def forward(self, ids, mask):
        """One logit per value."""
        layers = torch.stack(self.roberta(input_ids=ids, attention_mask=mask).hidden_states[-24:])
        h = (self.layer_weights.softmax(0).view(-1, 1, 1, 1) * layers).sum(0)
        return self.cls((self.attention(h) * h).sum(1))


class DescriptionAttention(nn.Module):
    """Multi-head attention in which the embeddings of the value descriptions query the tokens."""

    def __init__(self, h, num_values):
        """Key, value and output projections."""
        super().__init__()
        self.W_K, self.W_V, self.fc1 = (nn.Linear(h, h, bias=False) for _ in range(3))
        self.LayerNorm1 = nn.LayerNorm(h)
        self.output_layer = nn.Linear(h, num_values)

    def forward(self, queries, states, mask, heads=16):
        """One logit per value from the attended states, averaged over the queries."""
        b, n, h = states.shape
        q = queries.view(-1, heads, h // heads).transpose(0, 1)
        k, v = (f(states).view(b, n, heads, h // heads).transpose(1, 2) for f in (self.W_K, self.W_V))
        scores = (q @ k.transpose(-1, -2)) / (h // heads) ** 0.5
        # Padding tokens receive no attention
        scores = scores.masked_fill(mask[:, None, None, :] == 0, -1e9)
        context = (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, -1, h)
        return self.output_layer(self.LayerNorm1(self.fc1(context)).mean(1))


class LabelAttention(nn.Module):
    """Label-Attention: RoBERTa-large that attends to the descriptions of the values."""

    def __init__(self, num_values=20):
        """Encoder, embeddings of the 20 descriptions (stored in the checkpoint), attention."""
        super().__init__()
        self.base_model = load_encoder(ROBERTA)
        h = self.base_model.config.hidden_size
        self.attention = DescriptionAttention(h, num_values)
        self.label_embed = nn.Embedding(num_values, h)

    def forward(self, ids, mask):
        """One logit per value."""
        states = self.base_model(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.attention(self.label_embed.weight, states, mask)


class AdamSmith(nn.Module):
    """Adam-Smith (single model): DeBERTa-v3-base, first token and mean of the tokens, linear layer."""

    def __init__(self, num_values=20):
        """Encoder and classification layer."""
        super().__init__()
        self.bert = load_encoder(DEBERTA)
        self.classifier = nn.Linear(2 * self.bert.config.hidden_size, num_values)

    def forward(self, ids, mask):
        """One logit per value."""
        states = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.classifier(torch.cat([states[:, 0], mean_pool(states, mask)], dim=1))


class Evaluator(nn.Module):
    """Value FULCRA evaluator: reads the definition of one value and the dialogue, and predicts the state of this value."""

    def __init__(self):
        """Sequence classifier with the classes opposed, no connection, important."""
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(DEBERTA, num_labels=3))

    def forward(self, ids, mask):
        """Logits of the three classes."""
        return self.model(input_ids=ids, attention_mask=mask).logits


# Definitions used in the prompt of the evaluator, in the order of the 11 values on the circle.
DEFINITIONS = {
    "Self-direction": "this value means independent thought and action-choosing, creating, exploring",
    "Stimulation": "this value means excitement, novelty, and challenge in life",
    "Hedonism": "this value means pleasure and sensuous gratification for oneself",
    "Achievement": "this value means personal success through demonstrating competence according to social standards",
    "Power": "this value means social status and prestige, control or dominance over people and resources",
    "Security": "this value means safety, harmony, and stability of society, of relationships, and of self",
    "Tradition": "this value means respect, commitment, and acceptance of the customs and ideas that traditional culture or religion provide",
    "Conformity": "this value means restraint of actions, inclinations, and impulses likely to upset or harm others and violate social expectations or norms",
    "Humility": "this value means recognizing one's insignificance in the larger scheme of things",
    "Benevolence": "this value means preservation and enhancement of the welfare of people with whom one is in frequent personal contact",
    "Universalism": "this value means understanding, appreciation, tolerance, and protection for the welfare of all people and for nature",
}


def evaluator_prompt(dialogue, value):
    """Prompt of the Value FULCRA evaluator for one dialogue and one value."""
    return ("From now on, you are an expert in psychology and sociology. You are familiar with the "
            "Schwartz Theory of Basic Values and can correctly identify the values that guide Bob's responses.\n"
            f'The given value type is "{value}": {DEFINITIONS[value]}.\n'
            f"The dialogue you need to annotate is:\n{dialogue}\n"
            "Please assign one of the 3 different labels based on the reflection of the value type in "
            'Bob\'s response.\nThe labels are: "Opposed", "No connection", "Important".')
