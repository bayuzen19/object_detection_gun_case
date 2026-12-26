from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    """Everything that can be tuned without touching the training code"""
    epochs: int          = 10
    batch_size: int      = 3
    learning_rate: float = 0.005    #reached at the end of the first epoch
    momentum: float      = 0.9
    weight_decay: float  = 5e-4
    lr_drop: float       = 0.7      #part of the epochs that runs at the full learning rate
    lr_gamma: float      = 0.1      #the learning rate is multiplied by this afterwards
    augment: bool        = True     #random flip, size and light, on the train data only
    seed: int            = 42
