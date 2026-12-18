from types import MethodType
from src.models.captioner import Captioner

def encode(self, images):
    if images.ndim == 3:
        if not self.freeze_encoder or images.shape[-1] != self.encoder.out_dim:
            raise ValueError('Cached tokens need a frozen encoder and matching width')
        return images.float()
    return Captioner.encode(self, images)

def enable_cache(model):
    if not model.freeze_encoder or any(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError('Encoder must be frozen')
    model.encode = MethodType(encode, model)
