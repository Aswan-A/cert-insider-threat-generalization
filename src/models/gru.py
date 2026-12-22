"""Recurrent family: supervised GRU."""
from .recurrent import fit_recurrent

def fit(bundle, cfg, out):
    return fit_recurrent(bundle, cfg, out, 'gru')
