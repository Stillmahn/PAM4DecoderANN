from IMDD import IMDDModel, LCDParams, SSMFParams
import config

def generate_dataset(n_symbols, seed, noise_power_db=config.NOISE_POWER_DB,
                     channel="LCD", n_taps=None):
    """Generate received windows and transmitted symbols for LCD or SSMF."""
    params_class = {"LCD": LCDParams, "SSMF": SSMFParams}.get(channel.upper())
    if params_class is None:
        raise ValueError(f"Unknown channel {channel!r}. Use LCD or SSMF.")

    if n_taps is None:
        n_taps = config.N_TAPS
    params = params_class(
        N=n_symbols,
        n_taps=n_taps,
        noise_power_db=noise_power_db
    )
    #this is the optical link
    link = IMDDModel(params, seed=seed)
    #generate random symbol indices
    q = link.source()
    #make them into PAM4 amplitudes
    tx_symbols = params.alphabet[q]
    #send the amplitudes through the link (noisify them)
    rx_windows = link(q)
    #put them in chronological order
    rx_windows = rx_windows.flip(dims=(1,))
    return rx_windows, tx_symbols
