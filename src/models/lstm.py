"""Recurrent family: supervised LSTM."""
from .recurrent import fit_recurrent

def fit(bundle, cfg, out):
    return fit_recurrent(bundle, cfg, out, 'lstm')
